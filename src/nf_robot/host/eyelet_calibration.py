import numpy as np
from scipy import optimize
import logging
import time

from nf_robot.common.pose_functions import *

logger = logging.getLogger(__name__)
import nf_robot.common.definitions as model_constants
from nf_robot.common.cv_common import *
from nf_robot.host.tension_height import vertical_force_anomaly_kg

# Each weight scales one residual: the gap between two measurements of the same thing, which
# the fit drives to zero. The comment names what should equal what.

W_ORIGIN = 1.0 # where a camera projects the origin card == the room origin (0,0,0)
W_CONSISTENCY = 5.0 # where one camera projects a card == where the other camera projects it.
W_PLANAR = 1.2 # the height of each pull point (2 anchors, 2 eyelets) == the mean of those four
W_DIAMOND_DIST = 0.8 # change in eyelet-to-gantry distance between two diamond corners == the
                     # length that line paid out over the same move as measured by the motor encoder
W_DIAMOND_PLANAR = 0.4 # sideways offset of an observed gantry position from the vertical plane
                       # through both eyelets == zero
W_EYELET_REG = 0.2 # where an eyelet ends up == the initial guess it started from
W_SHAPE_MATCH = 0.2 # distance between the two anchors == distance between the two eyelets
W_ANCHOR_TILT = 2.0 # each anchor's own z axis == the room's z axis (leaves only rotation about z)
W_GRIPPER_DIST = 0.6 # change in pull-point-to-gantry distance between two gripper hovers == the
                     # change that line's measured length reports (as W_DIAMOND_DIST, close range).
                     # Scaled down at use, so this is the weight of one independent delta, not one pair.
W_ROOM_YAW = 5.0 # yaw of the anchor layout == yaw of the reference layout (see room_yaw_offset)
W_TENSION_ANOMALY = 0.0 # weight the measured line tensions hold up at each gripper hover, in kg ==
                        # the nominal hanging weight. Per kg, so at 0.2 a 0.05 kg anomaly costs about
                        # what a 1 cm length residual does. Temporarily 0 (off) while the anchor
                        # geometry fix is evaluated on its own; 0.2 is the value to restore.

# Terms that say the room is physically possible rather than that it matches a measurement:
# the anchors stand plumb, the four pull points share a height, the anchor pair and the eyelet
# pair span the same distance, and the eyelets stay near where they started.
STRUCTURAL_COST_TERMS = ('anchor_tilt', 'anchor_planarity', 'shape_match', 'eyelet_reg')

# How much of that plausibility a warm-started pass may spend to fit its data. A pass given a
# constraint the state vector cannot express drives its data term down by deforming the room
# instead, which reads as a lower total cost and a worse machine, so the total is no guard.
STRUCTURAL_COST_GROWTH_LIMIT = 1.5

# Below this the deformation is small in absolute terms whatever the ratio says, and a warm
# start that begins near zero would otherwise trip the limit on rounding.
STRUCTURAL_COST_FLOOR = 0.05

# Proposed new terms:
# W_GRIPPER_CARD = 1.0 # where gripper camera projects a card == where anchor cameras project it (assuming it is on the floor)
# W_TENSION_CAMERA_HEIGHT = 1.0 # gantry height implied by tension == gantry height observed by anchor cameras at each marker stop
# W_LASER_CAMERA_HEIGHT = 1.0 # gantry height implied by the laser rangefinder == gantry height observed by cameras at each marker stop
                              # note that getting a height implied by the laser means knowing whether a card is on the floor or not.
# W_TENSION_LASER_HEIGHT = 1.0 # gantry height implied by tension == gantry height by laser rangefinder at each marker stop


# half height, half width, and bottom-point floor clearance of the diamond, in meters.
# floor clearance is how far above the floor the gripper fingertips sit at the diamond's
# bottom (starting) point. Overridable at runtime with --diamond_size.
DIAMOND_SIZE = (0.1, 1.0, 0.2)

# =============================================================================
# DIAMOND STRATEGY DATA STRUCTURE
# =============================================================================
# diamond_observations = {
#     'bottom': [ [poses_cam0], [poses_cam1] ], # Lists of varying lengths
#     'right':  [ [poses_cam0], [poses_cam1] ],
#     'top':    [ [poses_cam0], [poses_cam1] ],
#     'left':   [ [poses_cam0], [poses_cam1] ]
# }
# 
# Motions (15cm = 0.15m changes):
# bottom -> right: Eyelet 0 (Line 1) shortens by 15cm
# right  -> top:   Eyelet 1 (Line 3) shortens by 15cm
# top    -> left:  Eyelet 0 (Line 1) lengthens by 15cm (back to 'bottom' length)
# left   -> bottom: Eyelet 1 (Line 3) lengthens by 15cm (back to 'bottom' length)
# =============================================================================

def room_yaw_offset(anchor_poses, yaw_reference):
    """Angle about z between a reference pair of anchor poses and the current one.

    Every other residual here is exactly invariant to rotating the whole solution about z
    (they are all distances, z heights, or card positions measured relative to each other),
    so the room's absolute yaw is a gauge freedom. The only thing that currently pins it is
    eyelet_reg pulling the eyelets toward their initial 5m guess, and that guess's minimum
    moves once the diamond terms enter, which spins the room between passes.

    Taken as the argument of sum(conj(ref) * cur) over the two anchor xy positions, so
    rotating the whole solution by d shifts this by exactly d. Penalizing it therefore
    selects the gauge without constraining any other degree of freedom.
    """
    cur = np.asarray(anchor_poses)[:, 1, :2]
    ref = np.asarray(yaw_reference)[:, 1, :2]
    sin_term = np.sum(ref[:, 0] * cur[:, 1] - ref[:, 1] * cur[:, 0])
    cos_term = np.sum(ref[:, 0] * cur[:, 0] + ref[:, 1] * cur[:, 1])
    return np.arctan2(sin_term, cos_term)


def camera_tilt_nodes(cam_tilts):
    """Per-camera pose nodes turning the modeled 22 degree camera mount to each measured tilt."""
    return [
        (np.array([(22 - t) / 180.0 * np.pi, 0, 0], dtype=float), np.zeros(3, dtype=float))
        for t in cam_tilts[:2]
    ]


def project_sightings(anchor_poses, raw_obs, cam_tilts, gantry_marker_inv=gantry_april_inv):
    """Every sighting in raw_obs projected into the room at these anchor poses, as
    {marker name: (n, 3) array of positions}. Markers with no sightings are left out."""
    tilt_nodes = camera_tilt_nodes(cam_tilts)
    projected = {}
    for marker_name, sightings in raw_obs.items():
        positions = []
        for anchor_idx, marker_pose_cams in enumerate(sightings):
            for marker_pose_cam in marker_pose_cams:
                if marker_pose_cam is None:
                    continue
                pose_list = [
                    anchor_poses[anchor_idx],
                    model_constants.arp_anchor_camera,
                    tilt_nodes[anchor_idx],
                    marker_pose_cam,
                ]
                if marker_name == 'gantry':
                    pose_list.append(gantry_marker_inv)
                positions.append(compose_poses(pose_list)[1])
        if positions:
            projected[marker_name] = np.array(positions)
    return projected


def origin_consistency_rms(anchor_poses, raw_obs, cam_tilts, gantry_marker_inv=gantry_april_inv):
    """The origin_consistency residual unweighted, as an rms distance in meters per sighting:
    origin sightings from the room origin, every other marker's from its own centroid.

    anchor_poses must be in the solver frame (origin card at z=0), not the floor frame
    optimize_arp_anchors returns."""
    squared = []
    for marker_name, positions in project_sightings(
            anchor_poses, raw_obs, cam_tilts, gantry_marker_inv).items():
        if marker_name == 'origin':
            squared.extend(np.sum(positions ** 2, axis=1))
        elif len(positions) > 1:
            squared.extend(np.sum((positions - positions.mean(axis=0)) ** 2, axis=1))
    return float(np.sqrt(np.mean(squared))) if squared else 0.0


def multi_card_residuals(x, raw_obs, diamond_observations, initial_eyelets=None, debug=False, fixed_anchor_poses=None, line_deltas=None, cam_tilts=(22, 22), gripper_obs=None, diamond_size=DIAMOND_SIZE, yaw_reference=None, gantry_marker_inv=gantry_april_inv):
    """
    Computes the vector of residuals (differences) for least_squares.

    If fixed_anchor_poses is None:
        x contains 18 elements: 2 anchors (12) + 2 eyelets (6)
    If fixed_anchor_poses is provided:
        x contains 6 elements: 2 eyelets (6)

    gripper_obs, when provided, is a dict keyed by calibration card name (as returned by
    Observer.collect_gripper_card_observations). Each value is a list of per-height samples; each
    sample has 'gantry_minus_card' (the room vector from the card to the gantry, measured
    close-range by the gripper camera) and 'line_lengths' (the four line lengths at that hover),
    and optionally 'tensions' (the four line tensions there, which add the tension anomaly term).
    These add multilateration constraints on the four pull points: the gantry position for a sample
    is its card's room position plus the measured offset, and the CHANGE in each line length between
    any two samples must equal the change in that pull point's distance to the gantry. Sampling each
    card at several heights spreads the gantry samples vertically, which is what lets the deltas
    triangulate the far eyelets. Using deltas (rather than absolute lengths) makes the constraint
    immune to any bias in the absolute line-length reference.
    """
    # Unpack state vector based on whether anchors are frozen
    if fixed_anchor_poses is not None:
        anchor_poses = fixed_anchor_poses
        eyelet_positions = x.reshape((2, 3))
    else:
        anchor_poses = x[:12].reshape((2, 2, 3))
        eyelet_positions = x[12:].reshape((2, 3))
    
    residuals = []
    
    # Debug trackers
    cost_origin = 0.0
    cost_planar = 0.0
    cost_diamond_planar = 0.0
    cost_diamond_dist = 0.0
    cost_eyelet_reg = 0.0
    cost_shape_match = 0.0
    cost_anchor_tilt = 0.0
    cost_gripper = 0.0
    cost_tension_anomaly = 0.0
    cost_room_yaw = 0.0

    # room position of each calibration card at the current parameters, so the gripper-camera
    # constraints below can anchor their measured gantry offsets to the same cards the anchor
    # cameras see (keeps the two views consistent as the geometry moves).
    card_centroids = {}

    tilt_nodes = camera_tilt_nodes(cam_tilts)

    # ---------------------------------------------------------
    # Camera-based Residuals (Origin & Consistency)
    # ---------------------------------------------------------
    for marker_name, projected_positions in project_sightings(
            anchor_poses, raw_obs, cam_tilts, gantry_marker_inv).items():
        card_centroids[marker_name] = np.mean(projected_positions, axis=0)

        if marker_name == 'origin':
            # constraint 1: Origin must be at [0,0,0]
            current_residuals = (projected_positions - np.zeros(3)) * W_ORIGIN
            residuals.extend(current_residuals.flatten())
            cost_origin += np.sum(current_residuals**2)
            
        elif len(projected_positions) > 1:
            # constraint 2: Consistency between cameras
            centroid = np.mean(projected_positions, axis=0)
            current_residuals = (projected_positions - centroid) * W_CONSISTENCY
            residuals.extend(current_residuals.flatten())
            cost_origin += np.sum(current_residuals**2)

    # ---------------------------------------------------------
    # Anchor and Eyelet Z-Plane Constraint
    # ---------------------------------------------------------
    # Independent of the sightings, so it sits outside the marker loop: inside it, the term
    # would repeat per visible card and its strength would vary with how many were seen.
    # Extract Z coordinates from the 2 anchors and 2 eyelets
    anchor_zs = anchor_poses[:, 1, 2]
    eyelet_zs = eyelet_positions[:, 2]
    all_zs = np.concatenate([anchor_zs, eyelet_zs])

    # Calculate the average Z plane
    avg_z = np.mean(all_zs)

    # Penalize deviation from the average plane
    z_residuals = (all_zs - avg_z) * W_PLANAR
    residuals.extend(z_residuals)
    cost_planar += np.sum(z_residuals**2)

    # ---------------------------------------------------------
    # Diamond Kinematic & Distance Residuals
    # ---------------------------------------------------------
    if diamond_observations is not None:
        all_points_per_state = {}
        centroids = {}
        
        # Extract and group all gantry positions by state
        for state, data_arr in diamond_observations.items():
            points = []
            for c, camera_poses in enumerate(data_arr):
                for pose_cam in camera_poses:
                    if pose_cam is None or np.all(pose_cam == 0):
                        continue
                    pose_list = [
                        anchor_poses[c],
                        model_constants.arp_anchor_camera,
                        tilt_nodes[c],
                        pose_cam,
                        gantry_marker_inv
                    ]
                    pose_in_room = compose_poses(pose_list)
                    points.append(pose_in_room[1])
                    
            all_points_per_state[state] = points
            if points:
                centroids[state] = np.mean(points, axis=0)

        # 3a. Planarity constraint: Both eyelets and all gantry positions share a vertical plane
        # A vertical plane contains the Z axis and the vector between the eyelets
        vec_eyelets = eyelet_positions[1] - eyelet_positions[0]
        # Normal = vec_eyelets CROSS [0,0,1]
        N_plane = np.array([vec_eyelets[1], -vec_eyelets[0], 0.0])
        norm_N = np.linalg.norm(N_plane)
        if norm_N > 1e-6:
            N_plane /= norm_N
        else:
            N_plane = np.array([1.0, 0.0, 0.0]) # Fallback if perfectly stacked
            
        # Penalize the perpendicular distance of EVERY gantry point to this plane
        for state, points in all_points_per_state.items():
            for p in points:
                dist_to_plane = np.dot(p - eyelet_positions[0], N_plane)
                res = dist_to_plane * W_DIAMOND_PLANAR
                residuals.append(res)
                cost_diamond_planar += res**2
                
        # 3b. Distance constraints based on the diamond pattern
        required_states = ['bottom', 'right', 'top', 'left']
        if all(s in centroids for s in required_states):
            c_bot = centroids['bottom']
            c_rig = centroids['right']
            c_top = centroids['top']
            c_lef = centroids['left']

            # Distances to Eyelet 0 (Line 1)
            D0_bot = np.linalg.norm(c_bot - eyelet_positions[0])
            D0_rig = np.linalg.norm(c_rig - eyelet_positions[0])
            D0_top = np.linalg.norm(c_top - eyelet_positions[0])
            D0_lef = np.linalg.norm(c_lef - eyelet_positions[0])

            # Distances to Eyelet 1 (Line 3)
            D1_bot = np.linalg.norm(c_bot - eyelet_positions[1])
            D1_rig = np.linalg.norm(c_rig - eyelet_positions[1])
            D1_top = np.linalg.norm(c_top - eyelet_positions[1])
            D1_lef = np.linalg.norm(c_lef - eyelet_positions[1])

            if line_deltas is not None:
                # Use measured line length changes instead of commanded values
                L1_bot_to_rig = line_deltas['bot_to_rig'][0]
                L3_bot_to_rig = line_deltas['bot_to_rig'][1]
                L1_rig_to_top = line_deltas['rig_to_top'][0]
                L3_rig_to_top = line_deltas['rig_to_top'][1]
                L1_top_to_lef = line_deltas['top_to_lef'][0]
                L3_top_to_lef = line_deltas['top_to_lef'][1]
                # lef_to_bot must close the loop
                L1_lef_to_bot = -(L1_bot_to_rig + L1_rig_to_top + L1_top_to_lef)
                L3_lef_to_bot = -(L3_bot_to_rig + L3_rig_to_top + L3_top_to_lef)
            else:
                half_h, half_w, _ = diamond_size
                # Commanded changes for Eyelet 0 (Line 1)
                L1_bot_to_rig = -(half_w + half_h)
                L1_rig_to_top = (half_w - half_h)
                L1_top_to_lef = (half_w + half_h)
                L1_lef_to_bot = -(half_w - half_h)
                # Commanded changes for Eyelet 1 (Line 3)
                L3_bot_to_rig = (half_w - half_h)
                L3_rig_to_top = -(half_w + half_h)
                L3_top_to_lef = -(half_w - half_h)
                L3_lef_to_bot = (half_w + half_h)
            
            # One residual per (eyelet, diamond edge). Each compares two accounts of the same
            # move, which must agree:
            #   D0_rig - D0_bot   how much the eyelet-to-gantry distance changed, computed from
            #                     the eyelet and anchor poses being solved for and the gantry
            #                     centroids the anchor cameras saw at those two corners
            #   L1_bot_to_rig     how much that line's length changed over the same move, from
            #                     the spool encoders (or the commanded diamond geometry when no
            #                     line_deltas were recorded)
            # Both are signed, positive for lengthening. Only changes appear, never absolute
            # lengths, so a constant offset in the line-length reference cancels out.
            d_res = [
                # Eyelet 0 (Line 1) Constraints
                (D0_rig - D0_bot - L1_bot_to_rig) * W_DIAMOND_DIST,
                (D0_top - D0_rig - L1_rig_to_top) * W_DIAMOND_DIST,
                (D0_lef - D0_top - L1_top_to_lef) * W_DIAMOND_DIST,
                (D0_bot - D0_lef - L1_lef_to_bot) * W_DIAMOND_DIST,
                
                # Eyelet 1 (Line 3) Constraints
                (D1_rig - D1_bot - L3_bot_to_rig) * W_DIAMOND_DIST,
                (D1_top - D1_rig - L3_rig_to_top) * W_DIAMOND_DIST,
                (D1_lef - D1_top - L3_top_to_lef) * W_DIAMOND_DIST,
                (D1_bot - D1_lef - L3_lef_to_bot) * W_DIAMOND_DIST
            ]
            residuals.extend(d_res)
            cost_diamond_dist += sum(r**2 for r in d_res)

    # ---------------------------------------------------------
    # Gripper-over-card line-length-delta constraints
    # ---------------------------------------------------------
    if gripper_obs:
        # The four pull points (where the lines leave the machine), in the same line order the
        # firmware reports lengths: 0 = anchor0 direct eyelet, 1 = anchor0 external eyelet,
        # 2 = anchor1 direct eyelet, 3 = anchor1 external eyelet.
        pull_points = [
            compose_poses([anchor_poses[0], model_constants.arp_anchor_right_eyelet])[1],
            eyelet_positions[0],
            compose_poses([anchor_poses[1], model_constants.arp_anchor_right_eyelet])[1],
            eyelet_positions[1],
        ]

        # Gantry room position for each hover = its card's room position + measured offset. Every
        # card contributes several samples (one per surveyed height), and all samples across all
        # cards are paired below, so the vertical spread within a card constrains the eyelets too.
        gantry_samples = []  # (name, gantry_room_position, line_lengths)
        for name, samples in gripper_obs.items():
            if name not in card_centroids:
                continue
            for obs in samples:
                gantry_room = card_centroids[name] + np.asarray(obs['gantry_minus_card'])
                gantry_samples.append((name, gantry_room, np.asarray(obs['line_lengths'])))

        # All-pairs is redundant: N hovers carry N-1 independent length deltas per line but make
        # N(N-1)/2 pairs, so an unnormalized term's vote grows with the square of the survey size
        # and drowns out the eight diamond residuals. This scaling makes it count as N-1.
        n_samples = len(gantry_samples)
        n_pairs = n_samples * (n_samples - 1) // 2
        w_gripper = W_GRIPPER_DIST * np.sqrt((n_samples - 1) / n_pairs) if n_pairs else W_GRIPPER_DIST

        # For every pair of hovers and every line, the modeled change in distance from the pull
        # point to the gantry must match the measured change in line length.
        for a in range(len(gantry_samples)):
            for b in range(a + 1, len(gantry_samples)):
                name_a, g_a, L_a = gantry_samples[a]
                name_b, g_b, L_b = gantry_samples[b]
                for k in range(4):
                    modeled = np.linalg.norm(g_b - pull_points[k]) - np.linalg.norm(g_a - pull_points[k])
                    measured = L_b[k] - L_a[k]
                    res = (modeled - measured) * w_gripper
                    residuals.append(res)
                    cost_gripper += res ** 2
                    if debug:
                        # per-pair-per-line breakdown pinpoints an inconsistent card or line
                        logger.info(
                            f'  gripper resid {name_a}->{name_b} line{k}: '
                            f'modeled_delta={modeled*100:+.2f}cm measured_delta={measured*100:+.2f}cm '
                            f'residual={(modeled-measured)*100:+.2f}cm'
                        )

        # At every hover the assembly hangs free with no payload, so the vertical pull of the
        # measured tensions along the modeled line directions must hold up exactly the nominal
        # weight. The line angles depend on how high the pull points sit above the gantry, which
        # the length deltas above constrain only weakly, so this gives the fit a second handle on
        # height. Surveys recorded before tensions were kept carry none and add nothing here.
        pull_array = np.array(pull_points)
        for name, samples in gripper_obs.items():
            if name not in card_centroids:
                continue
            for obs in samples:
                if obs.get('tensions') is None:
                    continue
                gantry_room = card_centroids[name] + np.asarray(obs['gantry_minus_card'])
                anomaly = vertical_force_anomaly_kg(pull_array, np.asarray(obs['tensions']), gantry_room)
                res = anomaly * W_TENSION_ANOMALY
                residuals.append(res)
                cost_tension_anomaly += res ** 2
                if debug:
                    logger.info(f'  tension anomaly {name} at z={gantry_room[2]:.3f}: {anomaly:+.3f} kg')

    # ---------------------------------------------------------
    # Regularization (Anchor eyelets to initial guesses)
    # ---------------------------------------------------------
    if initial_eyelets is not None:
        reg_residuals = (eyelet_positions - initial_eyelets).flatten() * W_EYELET_REG
        residuals.extend(reg_residuals)
        cost_eyelet_reg += np.sum(reg_residuals**2)

    # ---------------------------------------------------------
    # Distance Match Constraint (Anchors vs Eyelets)
    # ---------------------------------------------------------
    dist_anchors = np.linalg.norm(anchor_poses[0, 1] - anchor_poses[1, 1])
    dist_eyelets = np.linalg.norm(eyelet_positions[0] - eyelet_positions[1])
    shape_res = (dist_anchors - dist_eyelets) * W_SHAPE_MATCH
    residuals.append(shape_res)
    cost_shape_match += shape_res**2

    # ---------------------------------------------------------
    # Anchor Tilt Constraint (Only Z-rotation allowed)
    # ---------------------------------------------------------
    if fixed_anchor_poses is None:
        global_z = np.array([0.0, 0.0, 1.0])
        for i in range(2):
            R_curr, _ = cv2.Rodrigues(anchor_poses[i, 0])
            z_curr = R_curr[:, 2]
            tilt_res = (z_curr - global_z) * W_ANCHOR_TILT
            residuals.extend(tilt_res)
            cost_anchor_tilt += np.sum(tilt_res**2)

    # ---------------------------------------------------------
    # Room Yaw Gauge
    # ---------------------------------------------------------
    # Skipped when the anchors are frozen: they define the room frame, so a fixed_anchor_poses
    # solve has no parameter left that could rotate the room and needs no gauge term.
    if yaw_reference is not None and fixed_anchor_poses is None:
        yaw_res = room_yaw_offset(anchor_poses, yaw_reference) * W_ROOM_YAW
        residuals.append(yaw_res)
        cost_room_yaw += yaw_res**2

    # Always compute the named cost breakdown (not just under debug) so callers can use it
    # as a fitness score for this parameter vector, e.g. to detect a regression between
    # calibration attempts. Kept as raw sum-of-squares per category, matching what debug
    # printing has always reported.
    costs = {
        'origin_consistency': cost_origin,
        'diamond_planarity': cost_diamond_planar,
        'diamond_distances': cost_diamond_dist,
        'gripper_cards': cost_gripper,
        'tension_anomaly': cost_tension_anomaly,
        'shape_match': cost_shape_match,
        'eyelet_reg': cost_eyelet_reg,
        'room_yaw': cost_room_yaw,
    }
    if fixed_anchor_poses is None:
        costs['anchor_planarity'] = cost_planar
        costs['anchor_tilt'] = cost_anchor_tilt

    if debug:
        lines = [
            "--- Residual Costs ---",
            f"Origin/Consistency: {cost_origin:.6f}",
        ]
        if fixed_anchor_poses is None:
            lines.append(f"Anchor Z-Planarity: {cost_planar:.6f}")
            lines.append(f"Anchor Tilt Fixed:  {cost_anchor_tilt:.6f}")
        lines += [
            f"Diamond Planarity:  {cost_diamond_planar:.6f}",
            f"Diamond Distances:  {cost_diamond_dist:.6f}",
            f"Gripper Cards:      {cost_gripper:.6f}",
            f"Tension Anomaly:    {cost_tension_anomaly:.6f}",
            f"Shape Match (A~E):  {cost_shape_match:.6f}",
            f"Eyelet Reg (drift): {cost_eyelet_reg:.6f}",
            f"Room Yaw Gauge:     {cost_room_yaw:.6f}",
            "----------------------",
        ]
        logger.info("\n".join(lines))

    return np.array(residuals), costs

def floor_align_origin(anchor_poses, eyelet_positions, raw_obs, cam_tilts=(22, 22)):
    """
    Re-levels the provisional origin (fixed at the origin card by the optimizer)
    down to floor height.

    The optimizer pins the origin card to [0, 0, 0], so when the origin card is
    placed on a raised surface such as a bed, the entire solved room frame sits
    at bed height. This function keeps the horizontal placement (the point
    directly under the origin card stays at x=y=0) but slides z=0 down to the
    floor. The floor height is estimated as the average z of the lowest observed
    calibration card.

    Every calibration card is a candidate, including the origin card itself. The
    user's only rules are: the origin card is level and visible to both cameras,
    and at least one of the four cards is on the floor. When the origin card is
    itself the lowest card (the classic "all cards on the floor" setup) the
    lowest average z is ~0 and this shift is a no-op, exactly reproducing the
    previous behavior. No special-casing is needed.

    The correction is a pure translation along z, so it does not disturb any of
    the relative geometry the optimizer solved for (inter-anchor distances,
    diamond kinematics, planarity, etc.).

    Args:
        anchor_poses: (2, 2, 3) array of solved anchor poses (rvec, tvec).
        eyelet_positions: (2, 3) array of solved eyelet positions.
        raw_obs: the raw observation dict passed to the optimizer.
        cam_tilts: per-camera tilt in degrees, matching the optimizer.

    Returns:
        tuple: (aligned_anchor_poses, aligned_eyelet_positions, floor_z)
        floor_z is the height (in the provisional frame) that was mapped to 0.
    """
    # Rebuild the camera tilt nodes exactly as multi_card_residuals does so that
    # the projection into room coordinates is consistent with the optimizer.
    tilt_nodes = []
    for i in range(2):
        extratilt = 22 - cam_tilts[i]
        tilt_nodes.append((np.array([extratilt / 180.0 * np.pi, 0, 0], dtype=float), np.zeros(3, dtype=float)))

    # For every calibration card, gather the z of every sighting projected into
    # the room, then average per card, over whichever CAL_MARKERS were seen.
    per_card_avg_z = {}
    for marker_name in CAL_MARKERS:
        sightings = raw_obs.get(marker_name)
        if sightings is None:
            continue
        card_zs = []
        for anchor_idx, marker_pose_cams in enumerate(sightings):
            for marker_pose_cam in marker_pose_cams:
                if marker_pose_cam is None or np.all(marker_pose_cam == 0):
                    continue
                pose_in_room = compose_poses([
                    anchor_poses[anchor_idx],
                    model_constants.arp_anchor_camera,
                    tilt_nodes[anchor_idx],
                    marker_pose_cam,
                ])
                card_zs.append(pose_in_room[1][2])
        if card_zs:
            per_card_avg_z[marker_name] = float(np.mean(card_zs))

    if not per_card_avg_z:
        # The origin card is required to be visible to both cameras, so this
        # should be unreachable; guard defensively rather than divide by zero.
        logger.warning("floor_align_origin: no calibration cards observed; leaving origin unshifted.")
        return anchor_poses, eyelet_positions, 0.0

    # The lowest card is taken to be resting on the floor.
    lowest_marker = min(per_card_avg_z, key=per_card_avg_z.get)
    floor_z = per_card_avg_z[lowest_marker]
    logger.info(
        f"floor_align_origin: card average heights (m): "
        f"{ {k: round(v, 4) for k, v in per_card_avg_z.items()} }. "
        f"Lowest is '{lowest_marker}' at z={floor_z:.4f}; shifting origin down to it."
    )

    # Apply the pure-z translation: subtract floor_z from every z coordinate.
    aligned_anchor_poses = np.array(anchor_poses, dtype=float)
    aligned_anchor_poses[:, 1, 2] -= floor_z  # tvec is index 1; z is index 2
    aligned_eyelet_positions = np.array(eyelet_positions, dtype=float)
    aligned_eyelet_positions[:, 2] -= floor_z

    return aligned_anchor_poses, aligned_eyelet_positions, floor_z


class _OptTimeout(Exception):
    """Raised from the residual function to stop least_squares once the time budget is spent."""
    pass


def refinement_is_plausible(fit_info):
    """Whether a warm-started pass improved its fit without deforming the room to do it.

    Sometimes the measurements contain an error the optimizer has no parameter for, such as
    a pull point in the wrong place. The optimizer then fits the measurements anyway by
    tilting the anchors, moving the pull points to different heights, and moving the eyelets
    away from their starting guess. The total cost goes down, but the resulting room
    geometry is wrong, so a lower total cost doesn't mean the pass helped.

    This function compares the sum of the structural cost terms (STRUCTURAL_COST_TERMS)
    before and after the pass. The pass is accepted if that sum is below
    STRUCTURAL_COST_FLOOR, or grew by no more than STRUCTURAL_COST_GROWTH_LIMIT times.
    Returns (ok, reason), where reason lists each term's cost before and after.

    Only use this after a warm start, where the starting geometry came from a previous
    calibration. After a cold start the starting geometry is a rough guess, so its
    structural costs mean nothing as a baseline.
    """
    before = fit_info.get('input_costs')
    if not before:
        return True, 'no starting costs recorded'
    after = fit_info.get('costs', {})
    was = sum(float(before.get(term, 0.0)) for term in STRUCTURAL_COST_TERMS)
    now = sum(float(after.get(term, 0.0)) for term in STRUCTURAL_COST_TERMS)
    detail = ', '.join(
        f'{term} {float(before.get(term, 0.0)):.4f}->{float(after.get(term, 0.0)):.4f}'
        for term in STRUCTURAL_COST_TERMS
    )
    if now <= STRUCTURAL_COST_FLOOR or now <= was * STRUCTURAL_COST_GROWTH_LIMIT:
        return True, f'structural cost {was:.4f} -> {now:.4f} ({detail})'
    return False, (f'structural cost {was:.4f} -> {now:.4f}, past the '
                   f'{STRUCTURAL_COST_GROWTH_LIMIT:g}x limit ({detail})')


# A sighting whose normal lands this far from the rest of its camera's is a solvePnP branch
# flip rather than a tipped card: IPPE_SQUARE has two solutions for a planar tag and takes the
# wrong one often enough at range. The position it reports stays usable, which is why nothing
# downstream notices - only the orientation this estimate reads is wrong.
CAM_TILT_FLIP_REJECT_DEG = 5.0

# Too few sightings left after that to believe the answer over the configured one.
CAM_TILT_MIN_SIGHTINGS = 4

# The adapters are physical parts. An estimate outside this says the tag orientations cannot
# be trusted, not that a camera is aimed there.
CAM_TILT_RANGE_DEG = (10.0, 60.0)


def estimate_cam_tilts(raw_obs, fallback):
    """Each anchor camera's downward pitch in degrees, measured from the cards it can see.

    Every calibration card lies flat, so its own normal is the room vertical. The modeled
    mount carries that normal from the camera frame into the anchor frame, where a plumb
    anchor has to see it along z. The only unknown left in the chain is the tilt, and it turns
    about the camera's x axis, so the y and z components of one sighting's normal fix it
    outright - no anchor pose, no room frame, no optimizer. That is what lets this run on the
    observation snapshot before the first pass, which is the pass that needs the tilts.

    A camera without enough usable sightings keeps its configured value, so a room where one
    anchor sees almost nothing degrades to today's behavior rather than to a guess.

    Reading tag orientation rather than tag position, this is the one place branch flips
    matter, so outliers are dropped against the median before it is taken again.
    """
    camera_rotation, _ = cv2.Rodrigues(
        np.asarray(model_constants.arp_anchor_camera[0], dtype=float).reshape(3))
    # room vertical, expressed in the camera frame the tilt node turns
    up = camera_rotation.T @ np.array([0.0, 0.0, 1.0])
    up_angle = np.arctan2(up[2], up[1])

    tilts = []
    for anchor_idx, configured in enumerate(fallback):
        estimates = []
        for marker_name in CAL_MARKERS:
            sightings = raw_obs.get(marker_name)
            if sightings is None or anchor_idx >= len(sightings):
                continue
            for pose_cam in sightings[anchor_idx]:
                if pose_cam is None or np.all(pose_cam == 0):
                    continue
                marker_rotation, _ = cv2.Rodrigues(np.asarray(pose_cam[0], dtype=float).reshape(3))
                normal = marker_rotation[:, 2]
                # the card faces up and the camera looks down on it, so its normal points back
                # towards the camera; the detector's sign convention does not always agree
                if normal[2] > 0:
                    normal = -normal
                extra_tilt = up_angle - np.arctan2(normal[2], normal[1])
                extra_tilt = (extra_tilt + np.pi) % (2 * np.pi) - np.pi
                estimates.append(ARP_CAMERA_MODEL_TILT_DEG - np.degrees(extra_tilt))

        kept = []
        if estimates:
            median = float(np.median(estimates))
            kept = [t for t in estimates if abs(t - median) <= CAM_TILT_FLIP_REJECT_DEG]

        if len(kept) < CAM_TILT_MIN_SIGHTINGS:
            logger.warning(
                f'estimate_cam_tilts: anchor {anchor_idx} had {len(kept)} usable card sightings '
                f'of {len(estimates)}; keeping the configured {configured} deg')
            tilts.append(float(configured))
            continue

        estimate = float(np.median(kept))
        if not CAM_TILT_RANGE_DEG[0] <= estimate <= CAM_TILT_RANGE_DEG[1]:
            logger.warning(
                f'estimate_cam_tilts: anchor {anchor_idx} measured {estimate:.1f} deg, outside '
                f'{CAM_TILT_RANGE_DEG}; keeping the configured {configured} deg')
            tilts.append(float(configured))
            continue

        logger.info(
            f'estimate_cam_tilts: anchor {anchor_idx} camera looks {estimate:.1f} deg below '
            f'horizontal (configured {configured}), from {len(kept)} of {len(estimates)} card '
            f'sightings, spread {np.std(kept):.2f} deg')
        tilts.append(estimate)

    return tuple(tilts)


def rectangular_room_eyelet_guess(anchor_poses):
    """Starting guess for the two external eyelets, from the anchor positions alone.

    The anchors sit at opposite corners of the room and each external eyelet sits at one of
    the other two, so the four pull points are the corners of a rectangle whose diagonal the
    anchors already give. A diagonal alone leaves the other two corners sliding around a
    circle, and the anchors' own yaw cannot narrow it: they face along the diagonal, not
    along a wall, so their local x sits perpendicular to it and carries no wall direction.
    This takes the square, putting the other two corners on the perpendicular bisector.
    Eyelet 0 belongs to anchor 0, in the order the state vector keeps them.

    Each eyelet takes its own anchor's height rather than an offset through the anchor's
    local frame: an anchor fitted a few degrees off plumb tips a 3 m local offset by most of
    a meter in z, and this guess doubles as the eyelet_reg target that holds the answer near.
    """
    positions = np.asarray(anchor_poses, dtype=float)[:, 1, :]
    center = (positions[0] + positions[1]) / 2.0
    half = (positions[1] - positions[0]) / 2.0
    perp = np.array([-half[1], half[0], 0.0])
    return np.array([
        [center[0] - perp[0], center[1] - perp[1], positions[0][2]],
        [center[0] + perp[0], center[1] + perp[1], positions[1][2]],
    ])


def optimize_arp_anchors(raw_obs, diamond_observations=None, initial_eyelet_guesses=None, fixed_anchor_poses=None, line_deltas=None, cam_tilts=(22, 22), gripper_obs=None, time_budget_s=12.0, diamond_size=DIAMOND_SIZE, yaw_reference=None, initial_anchor_guesses=None, gantry_marker_inv=gantry_april_inv):
    """
    Finds optimal anchor poses AND external eyelet positions.
    
    Args:
        raw_obs: dict keyed by marker names.
        diamond_observations: dict with keys 'bottom', 'right', 'top', 'left' containing camera obs.
                              Pass None or {} for the first pass (finding anchors only).
        initial_eyelet_guesses: (2, 3) numpy array for initial [x,y,z] positions of the eyelets.
                       Doubles as the eyelet_reg target, so it must be in the same frame the
                       optimizer solves in (origin card at z=0), not the returned floor frame.
        fixed_anchor_poses: (2, 2, 3) numpy array. If provided, anchor poses are frozen and only eyelets are optimized.
        initial_anchor_guesses: (2, 2, 3) numpy array. Starting point for the anchors when they are
                       NOT frozen, so a later pass can warm start from an earlier one instead of
                       re-deriving from a single origin sighting. Same frame caveat as above.
        yaw_reference: (2, 2, 3) anchor poses from an earlier pass. Holds the room's yaw at that
                       pass's orientation, which is otherwise a gauge freedom that drifts between
                       passes. Ignored when fixed_anchor_poses freezes the room frame anyway.
                       Only the xy direction is used, so the floor shift does not matter here.

    Returns:
        tuple: (optimized_anchor_poses, optimized_eyelet_positions, floor_z, fit_info)
        fit_info: {'total_cost': float, 'costs': {category: float, ...}, 'converged': bool, 'nfev': int|None,
            'origin_consistency_rms_m': float}. origin_consistency_rms_m is how far, in meters,
            a typical card sighting lands from where the fit says that card is.
            total_cost is the same weighted sum-of-squares the optimizer minimized (lower is
            better), computed identically every call, so it's directly comparable across
            calibration attempts to catch a regression.
    """
    if diamond_observations is None:
        diamond_observations = {}

    tilt_nodes = []
    for i in range(2):
        extratilt = 22 - cam_tilts[i]
        tilt_nodes.append((np.array([extratilt / 180.0 * np.pi, 0, 0], dtype=float), np.zeros(3, dtype=float)))

    if fixed_anchor_poses is not None:
        # Use the provided fixed anchors
        anchor_poses_to_use = fixed_anchor_poses
        logger.info('Using provided fixed_anchor_poses. Anchors will NOT be modified.')
    elif initial_anchor_guesses is not None:
        # Warm start: refine an earlier pass's anchors rather than restarting from the cold
        # single-sighting guess below, which would throw away everything that pass established.
        anchor_poses_to_use = np.array(initial_anchor_guesses, dtype=float)
        logger.info('Warm starting anchors from provided initial_anchor_guesses.')
    else:
        initial_guesses = []
        origin_sightings = raw_obs['origin']

        # Initialize anchors from origin marker
        for i in range(2):
            origin_marker_pose = origin_sightings[i][0]
            guess = invert_pose(compose_poses([
                model_constants.arp_anchor_camera,
                tilt_nodes[i],
                origin_marker_pose,
            ]))
            initial_guesses.append(guess)

        anchor_poses_to_use = np.array(initial_guesses)
        logger.debug(f'initial_anchor_guesses = {initial_guesses}')
    
    # Initialize eyelet guesses if none provided
    if initial_eyelet_guesses is None:
        initial_eyelet_guesses = rectangular_room_eyelet_guess(anchor_poses_to_use)
        
    # Configure the state vector and args depending on whether we are freezing anchors
    if fixed_anchor_poses is not None:
        x0 = initial_eyelet_guesses.flatten()
        opt_args = (raw_obs, diamond_observations, initial_eyelet_guesses, False, fixed_anchor_poses, line_deltas, cam_tilts, gripper_obs, diamond_size, yaw_reference, gantry_marker_inv)
    else:
        initial_anchor_flat = anchor_poses_to_use.flatten()
        initial_eyelet_flat = initial_eyelet_guesses.flatten()
        x0 = np.concatenate([initial_anchor_flat, initial_eyelet_flat])
        opt_args = (raw_obs, diamond_observations, initial_eyelet_guesses, False, None, line_deltas, cam_tilts, gripper_obs, diamond_size, yaw_reference, gantry_marker_inv)

    logger.info('Running least squares optimization...')
    # Bound the wall-clock time: least_squares can occasionally thrash for many iterations on a
    # poorly conditioned problem. Track the best point seen and raise out of the residual once the
    # budget is spent, then fall back to that best point so the call always returns promptly.
    deadline = time.time() + time_budget_s
    best = {'x': np.array(x0, dtype=float), 'cost': np.inf}

    def residuals_with_deadline(x, *resid_args):
        r, _ = multi_card_residuals(x, *resid_args)
        cost = float(np.dot(r, r))
        if cost < best['cost']:
            best['cost'] = cost
            best['x'] = np.array(x, dtype=float)
        if time.time() > deadline:
            raise _OptTimeout()
        return r

    converged = False
    nfev = None
    try:
        result = optimize.least_squares(
            residuals_with_deadline,
            x0,
            args=opt_args,
            method='lm',
            verbose=1,
            max_nfev=500,
        )
        result_x = result.x
        converged = bool(result.success)
        nfev = result.nfev
        if not result.success:
            logger.warning(f"Optimization did not converge (status {result.status}: {result.message}); using best point found.")
    except _OptTimeout:
        logger.warning(f"Optimization exceeded {time_budget_s:.0f}s budget; using best point found (cost={best['cost']:.4f}).")
        result_x = best['x']

    # Run one final time with debug=True to print the cost distribution, and keep the named
    # cost breakdown as this pass's fitness score (lower is better; same formula every call,
    # so it's directly comparable across calibration attempts).
    logger.info("Final Optimization Costs:")
    _, costs = multi_card_residuals(result_x, raw_obs, diamond_observations, initial_eyelet_guesses, debug=True, fixed_anchor_poses=fixed_anchor_poses, line_deltas=line_deltas, cam_tilts=cam_tilts, gripper_obs=gripper_obs, diamond_size=diamond_size, yaw_reference=yaw_reference, gantry_marker_inv=gantry_marker_inv)
    # The same residual set scored at the point this pass started from. Only the pair says
    # whether a pass improved the fit or traded one term away for another.
    _, input_costs = multi_card_residuals(x0, *opt_args)
    fit_info = {
        'total_cost': float(sum(costs.values())),
        'costs': costs,
        'input_costs': input_costs,
        'converged': converged,
        'nfev': nfev,
    }

    # Reshape back to distinct structures based on the freeze flag
    if fixed_anchor_poses is not None:
        optimized_anchors = fixed_anchor_poses
        optimized_eyelets = result_x.reshape((2, 3))
    else:
        optimized_anchors = result_x[:12].reshape((2, 2, 3))
        optimized_eyelets = result_x[12:].reshape((2, 3))

    # in the solver frame, where the origin residual is measured from the room origin
    fit_info['origin_consistency_rms_m'] = origin_consistency_rms(
        optimized_anchors, raw_obs, cam_tilts, gantry_marker_inv)

    # The optimizer solves in a "provisional" frame with the origin card pinned
    # to [0, 0, 0]. Re-level that frame so z=0 sits on the floor rather than on
    # (a possibly elevated) origin card. This is a pure z translation and leaves
    # the solved geometry intact.
    optimized_anchors, optimized_eyelets, floor_z = floor_align_origin(
        optimized_anchors, optimized_eyelets, raw_obs, cam_tilts=cam_tilts
    )
    logger.debug(f'Floor Z = {floor_z}') # negative meaning that the actual floor is below the origin card.

    return optimized_anchors, optimized_eyelets, floor_z, fit_info


def analyze_diamond_data(diamond_observations, anchor_poses, cam_tilts=(22, 22), gantry_marker_inv=gantry_april_inv):
    """
    Analyzes the raw diamond observations to determine their inherent planarity 
    and geometric consistency before passing them to the optimizer.
    """
    
    # anchor_poses = np.array([
    #     [[-0.08173866, -0.08760878, -2.27461725],
    #      [ 3.4444503,  -2.26444289,  2.22807711]],
    #     [[-0.04984111,  0.02871572,  0.82210996],
    #      [-2.26615642,  2.69190574,  2.22807715]]
    # ])

    tilt_nodes = []
    for i in range(2):
        extratilt = 22 - cam_tilts[i]
        tilt_nodes.append((np.array([0, 0, extratilt / 180.0 * np.pi], dtype=float), np.zeros(3, dtype=float)))

    logger.info("=== RAW DIAMOND DATA ANALYSIS ===")

    all_points = {0: [], 1: [], 'combined': []}
    centroids = {0: {}, 1: {}, 'combined': {}}

    # 1. Convert all camera observations to physical room coordinates, separated by camera
    for state, data_arr in diamond_observations.items():
        pts = {0: [], 1: []}
        for c, camera_poses in enumerate(data_arr):
            for pose_cam in camera_poses:
                if pose_cam is None or np.all(pose_cam == 0):
                    continue
                pose_list = [
                    anchor_poses[c],
                    model_constants.arp_anchor_camera,
                    tilt_nodes[c],
                    pose_cam,
                    gantry_marker_inv
                ]
                pose_in_room = compose_poses(pose_list)
                pts[c].append(pose_in_room[1]) # We just care about physical translation
        
        all_points[0].extend(pts[0])
        all_points[1].extend(pts[1])
        all_points['combined'].extend(pts[0] + pts[1])
        
        lines = [f"\nState '{state}':"]
        for c in [0, 1]:
            if pts[c]:
                centroids[c][state] = np.mean(pts[c], axis=0)
                lines.append(f"  Cam {c}: {len(pts[c]):02d} obs. Centroid: {np.round(centroids[c][state], 3)}")
        logger.info("\n".join(lines))
        if pts[0] or pts[1]:
            centroids['combined'][state] = np.mean(pts[0] + pts[1], axis=0)

    if not all_points['combined']:
        logger.warning("No valid points found. Aborting analysis.")
        return

    def analyze_planarity(points_list, label):
        points_arr = np.array(points_list)
        if len(points_arr) < 3:
            return
        
        overall_mean = np.mean(points_arr, axis=0)
        centered_points = points_arr - overall_mean
        
        U, S, Vt = np.linalg.svd(centered_points)
        normal_vector = Vt[2]
        
        # Ensure normal points 'up' (+Z) for easier reading
        if normal_vector[2] < 0:
            normal_vector = -normal_vector

        distances_to_plane = np.dot(centered_points, normal_vector)
        logger.info(
            f"\n=== PLANARITY STATS: {label} ===\n"
            f"Best-fit Plane Normal:     {np.round(normal_vector, 4)}\n"
            f"Mean Absolute Deviation:   {np.mean(np.abs(distances_to_plane))*100:.2f} cm\n"
            f"Max Deviation from Plane:  {np.max(np.abs(distances_to_plane))*100:.2f} cm\n"
            f"RMS Deviation from Plane:  {np.sqrt(np.mean(distances_to_plane**2))*100:.2f} cm\n"
            f"Plane Tilt from Vertical:  {np.degrees(np.arcsin(abs(normal_vector[2]))):.2f} degrees"
        )

    def analyze_kinematics(cents, label):
        req_states = ['bottom', 'right', 'top', 'left']
        if all(s in cents for s in req_states):
            c_bot, c_rig = cents['bottom'], cents['right']
            c_top, c_lef = cents['top'], cents['left']
            logger.info(
                f"\n=== KINEMATIC DIAMOND DISTANCES: {label} ===\n"
                f"Travel Bottom -> Right:  {np.linalg.norm(c_rig - c_bot)*100:.2f} cm\n"
                f"Travel Right  -> Top:    {np.linalg.norm(c_top - c_rig)*100:.2f} cm\n"
                f"Travel Top    -> Left:   {np.linalg.norm(c_lef - c_top)*100:.2f} cm\n"
                f"Travel Left   -> Bottom: {np.linalg.norm(c_bot - c_lef)*100:.2f} cm\n"
                f"\nDiagonal Bottom -> Top:  {np.linalg.norm(c_top - c_bot)*100:.2f} cm\n"
                f"Diagonal Right  -> Left: {np.linalg.norm(c_lef - c_rig)*100:.2f} cm"
            )

    # Run analysis for each subset
    for key, label in [(0, "CAMERA 0"), (1, "CAMERA 1"), ('combined', "COMBINED CAMERAS")]:
        if all_points[key]:
            analyze_planarity(all_points[key], label)
            analyze_kinematics(centroids[key], label)
