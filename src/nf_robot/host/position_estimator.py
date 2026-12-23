"""
Estimate the current position and velocity of the gantry and gripper continuously.

Uses a more simplified approach based on initial experimentation with a focus on speed
"""
import os
import json
import time
import numpy as np
import asyncio
import cv2
import logging
import scipy.optimize as optimize
from itertools import combinations
from math import pi, sqrt, sin, cos
from scipy.spatial.transform import Rotation

import nf_robot.common.definitions as model_constants
from nf_robot.common.kalman_filter import KalmanFilter
from nf_robot.host.tension_height import (TensionResidualLogger, SLACK_TENSION_N, vertical_force_anomaly_kg,
                                         slant_bar_nominal_yaw, slant_bar_twist)
from nf_robot.generated.nf import telemetry, common
from nf_robot.common.util import *
from nf_robot.common.pose_functions import compose_poses, gripper_imu_inv

logger = logging.getLogger(__name__)

# Pre-allocating common 3D vectors prevents NumPy from suffering allocation overhead 
# thousands of times per second inside the event loop.
_Z_AXIS = np.array([0., 0., 1.])
_X_AXIS = np.array([1., 0., 0.])
_DOWN_VECTOR = np.array([0., 0., -1.])
_ZERO_3 = np.zeros(3, dtype=float)
_ANCHOR_PAIRS = ((0,1), (1,2), (2,3), (3,0), (0,2), (1,3))

# Every set of lines that can hold up a hang point, and the filter sensor name for the point it
# implies. The two-line sets only produce a point under find_hang_point's include_two_line_solutions,
# but they are named unconditionally so the filter's sensor list does not depend on that flag.
_HANG_KEYS = tuple(combinations(range(4), 3)) + tuple(combinations(range(4), 2))
HANG_SENSOR_NAMES = {key: 'hang' + ''.join(map(str, key)) for key in _HANG_KEYS}

# Simulator only. Set to the UDP port simulator/mujoco_bridge.serve_truth broadcasts on (9899)
# and the estimator reports the simulator's true gantry position, velocity and line anchor
# points in place of its own: a way to tell motion errors caused by estimation apart from those
# that are not. The anchor points are replaced too, because the true position is in the
# simulator's frame, which a calibrated config only approximates.
SIM_TRUTH_ENV = 'STRINGMAN_SIM_TRUTH'

# Set to a file path and the estimator appends every input the filter takes, as JSON lines, so
# a run can be replayed offline against other filter settings. See KFRecorder.
KF_LOG_ENV = 'STRINGMAN_KF_LOG'

# For experiments: a JSON object overriding filter settings, e.g.
#   {"acceleration_std_dev": 0.1, "hang_biases": false}
# acceleration_std_dev, bias_std_dev and the *_noise_std_dev values replace the constants in
# Positioner2.__init__; hang_biases false pins every hang sensor's bias at zero.
KF_PARAMS_ENV = 'STRINGMAN_KF_PARAMS'


class KFRecorder:
    """Appends filter inputs to a JSON lines file, one event per line. Event kinds:
        p  model_time after a predict, then the estimate it produced
        v  a camera sighting: capture time, anchor number, position
        h  the last record of each line: [time, length, speed, tension] x4
        c  a commanded velocity update: the time it was applied at, the velocity
        r  a bias reset after new reference lengths: the position the biases were reset to
        hh a height hold tick: target height, estimated height, vertical correction sent,
           whether the cameras had seen the gantry recently
    Each event leads with the wall time it happened, so the file replays in order."""

    def __init__(self, path):
        self.f = open(path, 'a', buffering=1 << 16)
        self.last_flush = time.time()

    def log(self, kind, *values):
        now = time.time()
        self.f.write(json.dumps([kind, now, *values]) + '\n')
        if now - self.last_flush > 1.0:
            self.f.flush()
            self.last_flush = now


class _SimTruthProtocol(asyncio.DatagramProtocol):
    def __init__(self, positioner):
        self.positioner = positioner

    def datagram_received(self, data, addr):
        msg = json.loads(data)
        self.positioner.sim_truth = (np.array(msg['pos']), np.array(msg['vel']),
                                     np.array(msg['anchor_points']))

def find_intersection(positions, lengths):
    """Triangulation by least squares
    returns scipy result object with .success and .x
    """
    # this code may benefit from some noise
    noise = np.random.normal(0, 1e-6, positions.shape)
    positions = positions + noise
    
    # Initial guess for the intersection point (e.g., the mean of the positions)
    initial_guess = np.mean(positions, axis=0)
    initial_guess[2] -= 1

    def error_function(intersection, positions, lengths):
        distances = np.linalg.norm(positions - intersection, axis=1)
        return distances - lengths

    return optimize.least_squares(error_function, initial_guess, args=(positions, lengths))

def sphere_intersection(sphere1, sphere2):
    """
    Calculates the intersection circle of two spheres.

    Args:
        sphere1: Tuple or list containing (center, radius) of the first sphere.
        sphere2: Tuple or list containing (center, radius) of the second sphere.

    Returns:
        A tuple containing:
            - center (numpy array): Center of the intersection circle.
            - normal_vector (numpy array): Normal vector of the plane containing the circle.
            - radius (float): Radius of the intersection circle.
        Returns None if the spheres do not intersect in a circle.
    """
    c1, r1 = sphere1
    c2, r2 = sphere2

    d_vec = c2 - c1
    # Dot product followed by math.sqrt bypasses NumPy's multi-axis parsing overhead for tiny arrays
    d = sqrt(np.dot(d_vec, d_vec))
    
    # Check for intersection
    if d > r1 + r2 + 1e-9 or d < abs(r1 - r2) - 1e-9 or d == 0:
        return None # No intersection or one sphere inside the other (or same center)
        
    # Normal vector of the intersection plane
    normal_vector = d_vec / d
    # Distance from center of sphere 1 to the intersection plane
    a = (r1**2 - r2**2 + d**2) / (2 * d)
    
    # Center of the intersection circle is c1 + a * normal_vector
    # Radius of the intersection circle is sqrt(max(0, r1**2 - a**2))
    # Should not happen if intersection check passes, but for robustness we use max(0, ...)
    return c1 + a * normal_vector, normal_vector, sqrt(max(0, r1**2 - a**2))

def sphere_circle_intersection(sphere_center, sphere_radius, circle_center, circle_normal, circle_radius):
    """
    Finds the intersection points between a sphere and a circle in 3D.
    """
    # Project sphere's center onto the plane of the circle
    center_offset = sphere_center - circle_center
    distance_to_circle_plane = np.dot(center_offset, circle_normal)
    projected_sphere_center = sphere_center - distance_to_circle_plane * circle_normal

    # Effective radius of the sphere in the circle's plane
    projected_sphere_radius_squared = sphere_radius**2 - distance_to_circle_plane**2
    if projected_sphere_radius_squared < -1e-9:
        return [] # No intersection with the plane
        
    projected_sphere_radius = sqrt(max(0, projected_sphere_radius_squared))

    # Find an orthonormal basis for the plane of the circle
    if abs(circle_normal[2]) < 1 - 1e-9:
        u_direction = np.cross(circle_normal, _Z_AXIS)
    else:
        u_direction = np.cross(circle_normal, _X_AXIS)
        
    # Standard np.linalg.norm used cautiously here; np.dot is faster but np.linalg.norm is safer 
    # if cross product yields zeroes.
    u_direction /= np.linalg.norm(u_direction)
    v_direction = np.cross(circle_normal, u_direction)

    # Centers of the two circles in the 2D basis
    proj_offset = projected_sphere_center - circle_center
    x0 = np.dot(proj_offset, u_direction)
    y0 = np.dot(proj_offset, v_direction)

    # Solve for the intersection of the two 2D circles
    centers_distance = sqrt(x0**2 + y0**2)

    if centers_distance > circle_radius + projected_sphere_radius + 1e-9 or centers_distance < abs(circle_radius - projected_sphere_radius) - 1e-9:
        return [] # No intersection in the plane

    a_param = (circle_radius**2 - projected_sphere_radius**2 + centers_distance**2) / (2 * centers_distance)
    h_param = sqrt(max(0, circle_radius**2 - a_param**2))

    p2_base = circle_center + (a_param / centers_distance) * (x0 * u_direction + y0 * v_direction)

    tangent_vector = -y0 * u_direction + x0 * v_direction
    tangent_vector_norm = sqrt(np.dot(tangent_vector, tangent_vector))
    tangent_vector = tangent_vector / tangent_vector_norm if tangent_vector_norm > 1e-9 else _X_AXIS
    
    offset = h_param * tangent_vector
    return [p2_base + offset, p2_base - offset]

def lowest_point_on_circle(circle_center, circle_normal, circle_radius):
    """
    Finds the point on the circle with the lowest z-coordinate.
    """
    # invalid for circles in a horizontal plane. Checking magnitude of Z implies X and Y are zero for a unit vector.
    if abs(circle_normal[2]) > 1.0 - 1e-9:
        return None

    # The lowest point is in the direction opposite the z-component of the normal vector.
    # We create a vector pointing downwards and project the downward vector onto the plane of the circle.
    # We manually apply the projection using our pre-allocated constant to avoid the object instantiation.
    projected_vector = _DOWN_VECTOR + circle_normal[2] * circle_normal
    
    # Normalize the projected vector.
    proj_norm = sqrt(np.dot(projected_vector, projected_vector))
    
    # Calculate the lowest point
    return circle_center + circle_radius * (projected_vector / proj_norm)

def find_hang_point(positions, lengths, include_two_line_solutions=False):
    """
    Find every point at which a mass could hang from the given anchor positions without
    the distance to any anchor being longer than the given lengths of available line.

    If two spheres intersect, they form a circle.
    The lowest point on the circle may be a hang point if only two lines are taut
    if a circle intersects a sphere, it does so at two points, the lower of which may be a hang point.
    Any hang point below the floor is discarded
    Any hang point not inside all spheres is discarded

    For a four anchor system, there are six possible sphere-sphere crosses.
    For each circle formed this way, it could intersect with either of the two uninvolved spheres.

    Rather than reducing to a single point, every solution is returned keyed by the identity
    of the lines holding it up, so a filter can treat each one as its own sensor. A triple
    {i,j,k} is reached three ways (each of its pairs crossed with the remaining sphere), so
    the lowest valid point found for a key is the one kept.

    Args:
        include_two_line_solutions: also return the points held by exactly two taut lines,
            the lowest point on each sphere-sphere circle. Off by default: these are only
            physical when the other two lines really are slack, and a pair of them straddling
            the three-line solution pulls a filter to either side of it.

    Returns:
        dict mapping a sorted tuple of taut line indices to (point, slack_lines), where
        slack_lines is a length-4 bool array. Empty when no valid hang point exists.
    """
    if len(positions) != 4 or len(lengths) != 4:
        raise ValueError
        
    lengths = lengths + 1e-8
    # taut line identity -> candidate points implied by that set of lines
    candidates = {}
    
    for pair in _ANCHOR_PAIRS:
        # find the intersection of the two spheres in this pair
        circle = sphere_intersection((positions[pair[0]], lengths[pair[0]]), (positions[pair[1]], lengths[pair[1]]))
        if circle is None:
            continue
            
        if include_two_line_solutions:
            lp = lowest_point_on_circle(*circle)
            if lp is not None and lp[2] > 0:
                candidates.setdefault(tuple(sorted(pair)), []).append(lp)
            
        # intersect this circle with the two uninvoled spheres
        for i in range(4):
            if i not in pair:
                pts = sphere_circle_intersection(positions[i], lengths[i], *circle)
                if len(pts) == 2:
                    # Manually sort the pair to find the lower Z to prevent constructing a NumPy array for min()
                    # take the lower point
                    lower = pts[0] if pts[0][2] < pts[1][2] else pts[1]
                    if lower[2] > 0:
                        candidates.setdefault(tuple(sorted(pair + (i,))), []).append(lower)
                        
    ex_lengths = lengths + 1e-5
    solutions = {}
    
    # filter out candidates that are not inside all spheres, and keep the lowest survivor per key
    # Avoiding broadcasting across multiple axes reduces allocation tax. We can easily afford a 
    # Python loop for evaluating distance on these few candidate points.
    for key, points in candidates.items():
        best_candidate = None
        best_dists = None
        for c in points:
            dists = np.linalg.norm(positions - c, axis=1)
            if not np.all(dists <= ex_lengths):
                continue
            if best_candidate is None or c[2] < best_candidate[2]:
                best_candidate, best_dists = c, dists
                
        if best_candidate is not None:
            # line length must exceed distance to point by this much to be considered slack
            # this is the estimate of slackness implied by the line lengths.
            solutions[key] = (best_candidate, best_dists <= (ex_lengths - 0.04))
            
    return solutions

def eval_linear_pos(t, starting_time, starting_pos, velocity_vec):
    """
    Evaluate positions on a line at an array of times.

    t - numpy array of timestamps to evaluate line at
    starting_time - timestamp when the object is at starting_pos
    starting_pos - position where movement started
    velocity_vec - velocity of object in units(meters) per second
    """
    elapsed = (t - starting_time).reshape((-1,1))
    return starting_pos + velocity_vec * elapsed

def linear_move_cost_fn(model_params, starting_time, times, observed_positions):
    predicted_positions = eval_linear_pos(times, starting_time, model_params[0:3], model_params[3:6])
    distances = np.linalg.norm(observed_positions - predicted_positions, axis=1)
    return np.mean(distances**2)

class Positioner2:
    def __init__(self, datastore, observer):
        """
        continuous position estimation
        recalculates hang point only when the data affecting it changes and consideres it a measurement'
        considers also any visually obtained position a measurement
        uses all measurements to update a kalman filter with each measurement type having it's own covariance matrix learned from data
        
        main consists of three tasks in a task group
        * task to periodically predict forwards the kalman filter model
        * task to wait for updates that affect hang point and recalculate it, then update filter
        * task to wait for updates that affect visual estimates and update filter.

        Every position here (gant_pos, hang_pos, visual_pos) is the gantry origin: the cross
        where the four lines meet, not the gantry's apriltag. The hang point is that cross by
        construction. Camera sightings are moved from the tag to the cross by the anchor
        clients, through the pole geometry's gantry_april offset, before they get here.
        """
        self.run = False # false until main is called
        self.datastore = datastore
        self.ob = observer
        self.config = observer.config
        self.n_cables = len(self.config.anchors)
        self.work_area = None
        self.anchor_points = np.array([
            [-2,  3, 2],
            [ 2,  3, 2],
            [ -1,-2, 2],
            [ -2,-2, 2],
        ], dtype=float)
        
        # read pull points from config. each of the two anchors contributes two line endpoints:
        # the direct line's eyelet and the indirect line's eyelet.
        anchor_points = np.array([
            compose_poses([poseProtoToTuple(self.config.anchors[0].pose), model_constants.arp_anchor_right_eyelet])[1],
            tonp(self.config.anchors[0].indirect_line.eyelet_pos),
            compose_poses([poseProtoToTuple(self.config.anchors[1].pose), model_constants.arp_anchor_right_eyelet])[1],
            tonp(self.config.anchors[1].indirect_line.eyelet_pos),
        ])
        self.set_anchor_points(anchor_points)

        # see update_marker_yaw
        self.marker_yaw = None
        self._marker_yaw_nominal = None
        self._marker_yaw_nominal_key = None

        self.data_ts = time.time()

        # seed all positional estimates with the last known gantry position from config,
        # so the filter doesn't snap from the origin to the real position on the first update.
        last_gant_pos = tonp(self.config.last_gantry_pos)

        # the gantry position and velocity estimated from reported line length and speeds.
        self.hang_pos = last_gant_pos.copy()
        self.hang_vel = np.zeros(3, dtype=float)

        # gantry position and velocity as last determined by the kalman filter
        self.gant_pos = last_gant_pos.copy()
        self.gant_vel = np.zeros(3, dtype=float)

        # last visual estimate of gantry position
        self.visual_pos = last_gant_pos.copy()
        self.visual_vel = np.zeros(3, dtype=float)

        # the time at which all reported line speeds became zero.
        # If some nonzero speed was occuring on any line at the last update, this will be None
        self.stop_cutoff = time.time()

        # (pos, vel, anchor_points) from the simulator, when SIM_TRUTH_ENV is set
        self.sim_truth = None

        self.recorder = KFRecorder(os.environ[KF_LOG_ENV]) if os.environ.get(KF_LOG_ENV) else None

        # last estimate of the gripper pose
        self.grip_pose = (np.zeros(3), np.zeros(3))

        # last information on whether the gripper is thought to be holding something
        self.holding = False
        self.finger_pressure_rising = asyncio.Event()
        self.finger_pressure_falling = asyncio.Event()

        # event coupled to gripper tipping from vertical
        self.tip_over = asyncio.Event()

        # hang point based prediction of slack lines (currently unused)
        self.slack_lines = [False, False, False, False]

        # whether to also feed the filter the points held by exactly two taut lines. Off because
        # those are only physical when the other two lines really are slack; see find_hang_point.
        self.include_two_line_hangs = False
        self.last_visual_cutoff = time.time()

        # Expected standard deviation in gantry acceleration, m/s^2. At 0.001 the filter believed
        # the gantry almost never changes speed and trailed it by ~11 cm through every move in
        # simulation; anything from 0.03 to 1 removed that lag.
        acceleration_std_dev=0.1
        # how fast each sensor's position bias may drift, m/sqrt(s). the biases can be 10 to 50 cm in my
        # experience but change much slower than the gantry moves. 0.0012 is the drift the filter had
        # when this was added per filter call instead of per second, at the ~140 calls/s it makes.
        bias_std_dev=0.0012
        # noise in visual observations of gantry position from a single camera 
        visual_noise_std_dev=0.01 # experimentally confirmed.
        # noise in hang position as a sensor. This is odd, it will be tightly near some position but make large jumps in z occationally.
        hang_noise_std_dev=0.005
        # the velocity that was commanded of the robot is also considered a sensor. the actual movement may differ from it somewhat.
        commanded_vel_std_dev=0.02

        overrides = json.loads(os.environ.get(KF_PARAMS_ENV) or '{}')
        if overrides:
            logger.warning(f'{KF_PARAMS_ENV} overrides filter settings: {overrides}')
        acceleration_std_dev = overrides.get('acceleration_std_dev', acceleration_std_dev)
        bias_std_dev = overrides.get('bias_std_dev', bias_std_dev)
        visual_noise_std_dev = overrides.get('visual_noise_std_dev', visual_noise_std_dev)
        hang_noise_std_dev = overrides.get('hang_noise_std_dev', hang_noise_std_dev)
        commanded_vel_std_dev = overrides.get('commanded_vel_std_dev', commanded_vel_std_dev)

        self.visual_noise_covariance = np.diag([visual_noise_std_dev**2] * 3)
        self.hang_noise_covariance = np.diag([hang_noise_std_dev**2] * 3)
        self.vel_noise_covariance = np.diag([commanded_vel_std_dev**2] * 3)

        # Initialize the Kalman filter
        self.sensor_names = ['v0', 'v1' ,'v2' ,'v3'] + list(HANG_SENSOR_NAMES.values())
        self.kf = KalmanFilter(self.sensor_names, acceleration_std_dev, bias_std_dev)
        self.kf.state_estimate[:3] = last_gant_pos
        if not overrides.get('hang_biases', True):
            for i, name in enumerate(self.sensor_names):
                if name in HANG_SENSOR_NAMES.values():
                    j = 6 + 3 * i
                    self.kf.state_covariance[j:j+3, j:j+3] = np.eye(3) * 1e-12

        # recorded amount of time take to perform various update steps
        self.predict_time_taken = 0
        self.visual_time_taken = 0
        self.hang_time_taken = 0
        # wall time the last camera sighting of the gantry reached the filter, 0 before the first
        self.last_visual_time = 0.0

        # last commanded gantry velocity.
        self.commanded_vel = np.zeros(3)
        self.commanded_vel_ts = time.time()

        # Caching this rotation matrix upfront saves 60 string-parsing and evaluation
        # operations every second in estimate_gripper
        self._imu_mount_rot = Rotation.from_euler('xyz', [-90, 0, 0], degrees=True)

        # last tension of each line in newtons
        self.tension = np.zeros(4)

        # experimental: records each line's measured tension against what the force balance
        # predicts at the fused position. purely observational, nothing reads it back.
        # self.tension_residual = TensionResidualLogger()

    def set_anchor_points(self, points):
        """refers to the grommet points. shape (4,3)"""
        assert points.shape == (4, 3), f"points = {points}"
        self.anchor_points = points

        # create and save a 2D contour to be used for containment checking.
        # it must be a valid clockwise polygon so points are sorted by angle relative to centroid
        anchor_2d = self.anchor_points[:, 0:2]
        centroid = np.mean(anchor_2d, axis=0)
        angles = np.arctan2(anchor_2d[:, 1] - centroid[1], anchor_2d[:, 0] - centroid[0])
        # shape (N, 1, 2) float32 is the contour form expected by cv2.pointPolygonTest
        self.work_area = anchor_2d[np.argsort(angles)].astype(np.float32).reshape(-1, 1, 2)
        # the gantry cannot be raised above the lowest anchor. cached for state clamping.
        self.ceiling_z = float(np.min(self.anchor_points[:, 2]))

    def point_inside_work_area_2d(self, point, margin=0.0):
        """True if the horizontal point (x, y) lies within the anchor polygon, and at least
        margin meters in from its edge."""
        if self.work_area is None:
            return True
        # with measureDist, pointPolygonTest returns the signed distance to the nearest
        # edge: positive inside, zero on the edge, negative outside.
        return cv2.pointPolygonTest(self.work_area, (float(point[0]), float(point[1])), True) >= margin

    def point_inside_work_area(self, point):
        """True if the point lies within the anchor polygon horizontally and within
        the vertical bounds: z between the floor (0) and the lowest anchor's height."""
        if point[2] < 0 or point[2] > self.ceiling_z:
            return False
        return self.point_inside_work_area_2d(point[:2])

    def _nearest_point_in_work_area(self, point):
        """Closest point on the anchor polygon boundary to a 2D point that lies outside it."""
        poly = self.work_area.reshape(-1, 2)
        p = np.asarray(point, dtype=float)
        best = p
        best_d2 = np.inf
        n = len(poly)
        for i in range(n):
            a = poly[i]
            ab = poly[(i + 1) % n] - a
            denom = np.dot(ab, ab)
            # parameter of the projection onto this edge, clamped to the segment
            t = 0.0 if denom < 1e-12 else np.clip(np.dot(p - a, ab) / denom, 0.0, 1.0)
            proj = a + t * ab
            d2 = np.dot(p - proj, p - proj)
            if d2 < best_d2:
                best_d2 = d2
                best = proj
        return best

    def clamp_state_to_work_area(self):
        """Project the Kalman filter's position state back into the reachable work area,
        cancelling any velocity component that points further out of bounds.

        The commanded-velocity boundary check in the observer only gates the velocity
        *input*. Position and velocity are filter *states* with their own momentum, and
        a persistent offset can also be absorbed into the per-sensor biases, so the
        estimate can drift outside the reachable volume (e.g. above the ceiling) and be
        held there even while the hang point reports a valid in-bounds position. Clamping
        the state makes leaving the reachable volume physically impossible."""
        if self.work_area is None:
            return

        pos = self.kf.state_estimate[:3]  # views into the state vector; edits write through
        vel = self.kf.state_estimate[3:6]

        # vertical bounds: floor (0) below, lowest anchor above
        if pos[2] > self.ceiling_z:
            pos[2] = self.ceiling_z
            if vel[2] > 0:
                vel[2] = 0.0
        elif pos[2] < 0:
            pos[2] = 0.0
            if vel[2] < 0:
                vel[2] = 0.0

        # horizontal bounds: anchor polygon
        if not self.point_inside_work_area_2d(pos[:2]):
            nearest = self._nearest_point_in_work_area(pos[:2])
            outward = pos[:2] - nearest
            dist = sqrt(np.dot(outward, outward))
            if dist > 1e-9:
                outward /= dist
                v_out = np.dot(vel[:2], outward)
                if v_out > 0:  # only remove the component still pushing outward
                    vel[:2] -= v_out * outward
            pos[:2] = nearest

    async def check_and_recal(self):
        """
        Automatically send line reference length based on visual observation under certain conditions.

        Conditions:
        * no move command has been sent in the last n seconds
        * the visually estimated gantry velocity is near zero
        """
        if self.stop_cutoff is None:
            return # currently moving
            
        if time.time() - self.stop_cutoff < 2:
            return # hasn't been long enough since we stopped
            
        position = self.visual_move_line_params[0:3]
        velocity = self.visual_move_line_params[3:6]
        if sqrt(np.dot(velocity, velocity)) > 0.005: 
            return # looks like it's moving visually, probably just video latency.

        lengths = np.linalg.norm(self.anchor_points - position, axis=1)
        logger.info(f'Auto line calibration lengths={lengths}')
        await self.ob.sendReferenceLengths(lengths)

    async def predict_forwards(self):
        while self.run:
            start_time = time.time()
            await asyncio.sleep(1/60)
            
            # advance the prediction to the current time.
            self.kf.predict_present()
            # keep the estimate physically inside the reachable work area
            self.clamp_state_to_work_area()
            if self.recorder:
                self.recorder.log('p', self.kf.model_time, self.kf.state_estimate[:6].tolist())
            self.gant_pos = self.kf.state_estimate[:3].copy()
            self.gant_vel = self.kf.state_estimate[3:6].copy()
            if self.sim_truth is not None:
                self.apply_sim_truth()
            self.predict_time_taken = time.time()-start_time
            self.estimate_gripper()
            self.detect_grip()
            self.send_positions()
            await self.ob.flush_tele_buffer()

    def apply_sim_truth(self):
        """Overwrite the estimate with the simulator's true state. The filter itself carries on
        untouched, so this hides its output rather than steering it."""
        pos, vel, anchor_points = self.sim_truth
        if np.max(np.abs(anchor_points - self.anchor_points)) > 1e-4:
            self.set_anchor_points(anchor_points)
        self.gant_pos = pos.copy()
        self.gant_vel = vel.copy()

    async def listen_sim_truth(self, port):
        loop = asyncio.get_running_loop()
        transport, _ = await loop.create_datagram_endpoint(
            lambda: _SimTruthProtocol(self), local_addr=('127.0.0.1', port))
        logger.warning(f'{SIM_TRUTH_ENV} set: reporting the simulator\'s true gantry state on port {port}, not the estimate')
        try:
            await asyncio.Future()
        finally:
            transport.close()

    async def update_visual(self):
        while self.run:
            start_time = time.time()
            # wait at least this long
            await asyncio.sleep(1/30)
            # and wait for new visual data if necessary
            await self.datastore.gantry_pos_event.wait()
            self.datastore.gantry_pos_event.clear()
            
            # grab any new data
            data = self.datastore.gantry_pos.deepCopy(cutoff=self.last_visual_cutoff)
            if len(data) == 0:
                continue
                
            self.last_visual_cutoff = np.max(data[:,0])
            self.last_visual_time = time.time()

            # update filter with every datapoint
            for measurement in data:
                timestamp = measurement[0]
                anchor_num = int(measurement[1])
                this_visual_pos = measurement[2:]
                if self.recorder:
                    self.recorder.log('v', float(timestamp), anchor_num, this_visual_pos.tolist())
                self.kf.update(this_visual_pos, timestamp, self.visual_noise_covariance, 'position', self.sensor_names[anchor_num])

                # average this visual position into self.visual_pos. this is purely for the UI
                self.visual_pos = self.visual_pos * 0.9 + this_visual_pos * 0.1

            self.visual_time_taken = time.time()-start_time

    async def update_hang(self):
        while self.run:
            start_time = time.time()
            # wait at least this long
            await asyncio.sleep(1/30)
            # and wait for new data affecting hang point if necessary
            await self.datastore.anchor_line_record_event.wait()
            self.datastore.anchor_line_record_event.clear()

            # Look at the last report for each anchor line.
            records = [alr.getLast() for alr in self.datastore.anchor_line_record]
            if self.recorder:
                self.recorder.log('h', [list(map(float, r)) for r in records])
            
            # time, length, speed, tension
            lengths = np.array([r[1] for r in records])
            self.tension = np.array([r[3] for r in records])
            speeds_sum = sum(r[2] for r in records)
            
            # average timestamp of the four lines contributing to this hang point.
            data_ts = sum(r[0] for r in records) / 4.0

            # if any line is measured to be slack,
            # make its length effectively infinite so it won't play a part in the hang position
            lengths[self.tension < SLACK_TENSION_N] = 100

            # calculate every hang point the line lengths admit
            solutions = find_hang_point(self.anchor_points, lengths,
                                        include_two_line_solutions=self.include_two_line_hangs)
            if solutions:
                # Every possible hang solution gets its own bias and sensor name in the filter
                # only the best one gets an update.
                best_key = min(solutions, key=lambda k: solutions[k][0][2])
                self.hang_pos, self.slack_lines = solutions[best_key]
                self.kf.update(self.hang_pos, data_ts, self.hang_noise_covariance, 'position',
                               HANG_SENSOR_NAMES[best_key])
                self.data_ts = data_ts

            self.kf.enforce_bias_constraint()

            # optional hang velocity (unreviewed)
            if speeds_sum == 0:
                self.hang_vel = _ZERO_3.copy()
                self.kf.update(self.hang_vel, data_ts, self.vel_noise_covariance, 'velocity')

            self.hang_time_taken = time.time()-start_time

    async def log_tension_residual(self):
        """Periodically predict every line's tension at the fused position and log how far
        the measured tension is from it."""
        while self.run:
            await asyncio.sleep(1/10)
            # no tension reported yet, or everything slack with the gantry resting on something
            if not np.any(self.tension):
                continue
            self.tension_residual.observe(
                time.time(), self.anchor_points, self.tension, self.gant_pos, self.gant_vel,
                holding=self.holding)

    def record_commanded_vel(self, vel):
        self.commanded_vel = vel
        self.commanded_vel_ts = time.time()
        self.ob.send_ui(last_commanded_vel=telemetry.CommandedVelocity(velocity=fromnp(vel)))

    async def update_commanded_vel(self):
        """provide an observation to the filter based on the commanded velocity"""
        while self.run:
            t = time.time()
            if self.recorder:
                self.recorder.log('c', t, self.commanded_vel.tolist())
            self.kf.update(self.commanded_vel, t, self.vel_noise_covariance, 'velocity')
            await asyncio.sleep(1/30)

    def estimate_gripper(self):
        """Estimate attributes of the gripper that depend on its IMU reading"""
        if self.ob.gripper_client is not None:
            rotvec = self.ob.gripper_client.get_gripper_rvec()
            self.grip_pose = compose_poses([
                (rotvec, self.gant_pos),
                (_ZERO_3, -self.ob.pole),
            ])

    def detect_grip(self):
        """
        Watch for the rising and falling edge in grip pressure and set corresponding asyncio events
        may set self.finger_pressure_rising or self.finger_pressure_falling
        """
        THRESHOLD = 0.2
        HYSTERESIS = 0.04
        
        # in arp gripper, this is filtered_force which ranged from 0 to 1.
        pressure = self.datastore.finger.getLast()[2] 

        # Detect Rising Edge
        # Only trigger if we aren't currently holding to ensure we capture the
        # transition event rather than the continuous state of being compressed.
        if not self.holding and pressure >= THRESHOLD:
            self.holding = True
            self.finger_pressure_rising.set()

        # Detect Falling Edge
        elif self.holding and pressure <= (THRESHOLD - HYSTERESIS):
            self.holding = False
            self.finger_pressure_falling.set()

    def update_marker_yaw(self):
        """Set self.marker_yaw: how far the slanted marker's hang bar, and the gripper under it,
        has turned at the estimated position from its heading in the middle of the room, in
        radians counterclockwise (tension_height.slant_bar_twist). None on a marker whose lines
        meet at a point, which does not turn.

        From the geometry alone rather than the measured tensions, which are too noisy to
        steer the wrist by and carry whatever preload the spools happen to hold.
        """
        bar_radius = self.ob.pole_geometry.bar_radius
        if bar_radius is None:
            self.marker_yaw = None
            return
        key = (self.anchor_points.tobytes(), bar_radius)
        if key != self._marker_yaw_nominal_key:
            self._marker_yaw_nominal = slant_bar_nominal_yaw(self.anchor_points, bar_radius)
            self._marker_yaw_nominal_key = key
        self.marker_yaw = slant_bar_twist(self.anchor_points, self.gant_pos, bar_radius,
                                          self._marker_yaw_nominal)

    def send_positions(self):
        # no tension reported yet, or everything slack with the gantry resting on something
        anomaly = None
        if np.any(self.tension):
            anomaly = vertical_force_anomaly_kg(self.anchor_points, self.tension, self.gant_pos)
        self.update_marker_yaw()
        # send position factors to UI for visualization
        self.ob.send_ui(pos_estimate=telemetry.PositionEstimate(
            data_ts=float(self.data_ts),
            gantry_position=fromnp(self.gant_pos),
            gantry_velocity=fromnp(self.gant_vel),
            gripper_pose=common.Pose(rotation=fromnp(self.grip_pose[0]), position=fromnp(self.grip_pose[1])),
            slack=list(map(bool, self.slack_lines)),
            tension=list(self.tension),
            vertical_force_anomaly_kg=anomaly,
            marker_yaw=self.marker_yaw,
        ))
        spin = 0
        if self.ob.gripper_client is not None:
            spin = self.ob.gripper_client.get_spin()
        self.ob.send_ui(pos_factors_debug=telemetry.PositionFactors(
            visual_pos=fromnp(self.visual_pos),
            visual_vel=fromnp(self.visual_vel),
            hanging_pos=fromnp(self.hang_pos),
            hanging_vel=fromnp(self.hang_vel),
            spin=spin,
        ))

    def notify_update(self, update):
        if 'holding' in update:
            self.holding = update['holding']

    async def main(self):
        logger.info('Starting position estimator')
        self.run = True
        try:
            async with asyncio.TaskGroup() as tg:
                predict_task = tg.create_task(self.predict_forwards())
                visual_task = tg.create_task(self.update_visual())
                hang_task = tg.create_task(self.update_hang())
                comv_task = tg.create_task(self.update_commanded_vel())
                if os.environ.get(SIM_TRUTH_ENV):
                    tg.create_task(self.listen_sim_truth(int(os.environ[SIM_TRUTH_ENV])))
                # tension_task = tg.create_task(self.log_tension_residual())

        except asyncio.exceptions.CancelledError:
            pass
        # finally:
        #     self.tension_residual.close()

        np.save('gant_pos.npy', self.gant_pos)
