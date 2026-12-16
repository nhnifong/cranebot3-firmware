import numpy as np
from pathlib import Path
from nf_robot.generated.nf import common, config as nf_config

DEFAULT_CONFIG_PATH = Path(__file__).parent / 'configuration.json'

# Anchors
# Defaults based on a square room setup, pointing towards center.
# Anchors across from eachother
anchor_defs = [
    # (num, position_xyz, rotation_rvec_xyz)
    (0, (2.0, 2.0, 2.0),  (0.0, 0.0, -np.pi/4)),    # Anchor -45 deg
    (2, (-2.0, 2.0, 2.0), (0.0, 0.0, -np.pi/4)),  # Eyelet -135 deg
    (1, (-2.0, -2.0, 2.0),(0.0, 0.0, 3*np.pi/4)),     # Anchor 45 deg
    (3, (2.0, -2.0, 2.0), (0.0, 0.0, 3*np.pi/4)),   # Eyelet 135 deg
]

def default_arp_anchors():
    anch_list = []
    for i in (0,1):
        anchor = nf_config.Anchor()
        anchor.num = i
        # leaving service_name None is a indicator that this anchor config is a placeholder
        # and no such service has been disovered yet and assigned this anchor number
        pos = anchor_defs[i*2][1]
        rot = anchor_defs[i*2][2]
        eye = anchor_defs[i*2+1][1]
        anchor.pose = common.Pose(
            rotation=common.Vec3(x=rot[0], y=rot[1], z=rot[2]),
            position=common.Vec3(x=pos[0], y=pos[1], z=pos[2]),
        )
        anchor.indirect_line = nf_config.IndirectLine(
            eyelet_pos=common.Vec3(x=eye[0], y=eye[1], z=eye[2]),
            cam_tilt=30,
        )
        anch_list.append(anchor)  
    return anch_list

def create_default_config() -> nf_config.StringmanPilotConfig:
    """
    Creates a protobuf configuration object populated with reasonable defaults.
    """
    config = nf_config.StringmanPilotConfig()
    # No robot_id here: an anonymous robot has no id, and binding it to a control plane
    # instance stores the id that instance mints alongside its key in
    # config.relay_credentials (see TelemetryManager.cloud_robot_id). The deprecated
    # config.robot_id field is left unset.
    config.calibrated_status = common.CalibratedStatus.UNCALIBRATED
    config.connect_cloud_telemetry = False

    config.anchors = default_arp_anchors()

    # Camera Calibration Standard
    config.camera_cal = nf_config.CameraCalibration()
    config.camera_cal.resolution = nf_config.Resolution(
        width=1920, 
        height=1080
    )

    # Default Intrinsic Matrix.
    # calcluated for the standard FOV Raspberry Pi Camera module 3
    # with autofocus set to fixed lens position 0.1
    # Derived by anchoring a known room height against solvePnP output
    # a chessboard calibration has been tried, but results were too far off center due to
    # the difficulty of positioning a large enough chessboard in the room.
    intrinsic_np = np.array([
        [1424.,    0., 960.],
        [   0., 1424., 540.],
        [   0.,    0.,   1.]
    ])
    config.camera_cal.intrinsic_matrix = intrinsic_np.flatten().tolist()

    # Default Distortion Coefficients
    distortion_np = np.array([ 0.0115842, 0.18723804, -0.00126164, 0.00058383, -0.38807272])
    config.camera_cal.distortion_coeff = distortion_np.flatten().tolist()

    # Camera Calibration Wide
    # Chessboard calibration of the Camera Module 3 Wide in the gripper_control stream: sensor
    # mode 2304x1296 scaled to 684x384, the whole 16:9 field of view. The 2.75mm lens over
    # ~9.4um effective pixels predicts f ~292px, which this agrees with.
    config.camera_cal_wide = nf_config.CameraCalibration()
    config.camera_cal_wide.resolution = nf_config.Resolution(width=684, height=384)
    intrinsic_np = np.array([
        [301.6880,   0.,       342.0],
        [  0.,       302.8422, 192.0],
        [  0.,         0.,         1.]
    ])
    config.camera_cal_wide.intrinsic_matrix = intrinsic_np.flatten().tolist()
    distortion_np = np.array([-0.00655450, 0.05416844, -0.00211128, 0.00140262, -0.05193820])
    config.camera_cal_wide.distortion_coeff = distortion_np.flatten().tolist()

    # Gripper
    config.gripper = nf_config.Gripper()
    config.gripper.frame_room_spin = (50.0 / 180.0) * np.pi
    # Newly minted configs will assume the 270mm carbon pole
    config.gripper.pole_type = common.PoleType.CARBON270
    
    # Preferred Cameras
    config.preferred_cameras = [0, 1]

    # Empty until record_park runs, but present: the load path backfills this on older
    # configs, and a config created here rather than loaded has to arrive in the same state.
    config.park_data = nf_config.ParkData()
    
    # Miscelleneous anchor vars
    config.max_accel = 0.3
    config.rec_mod = 1
    config.running_ws_delay = 0.03

    # Swing cancellation
    config.swing_latency = 0.18 # seconds

    # Gantry motion smoothing, see INPUT_SHAPERS, GANTRY_ACCEL_LIMIT_MPS2 and ACCEL_SINK_GAIN_S in observer.py
    config.input_shaper = 'zvd'
    config.gantry_accel_limit = 0.9 # m/s^2
    config.accel_sink_gain = 0.07 # seconds

    # tension safety in newtons
    # ~18 is low enough that it gives up near the ceiling with no payload
    # ~28 is enough to lift 2kg in an average room but you have to pull really hard at the ceiling empty to trigger it.
    # ~50 breaks the powerline, don't go that high.
    config.max_safe_tension = 28 # newtons. 

    # last known gantry position, lerobot history and route source/destination
    config.last_gantry_pos = common.Vec3(x=0, y=0, z=0)
    config.last_lerobot_policy = ""
    config.last_lerobot_dataset_repo_id = ""
    config.last_lerobot_prompt = ""
    config.last_route_source = common.RoutePoint.ALL_TARGETS
    config.last_route_destination = common.RoutePoint.HAMPER

    # pick and place tunables
    config.pick_and_place = nf_config.PickAndPlaceConstants(
        gantry_height_over_target=common.Vec3(x=0, y=0, z=0.9),
        gantry_height_over_dropoff=common.Vec3(x=0, y=0, z=1.1),
        relaxed_open=-7, # Open enough to drop and that fingers cannot be seen in frame
        delay_after_drop=0.6, # long enough that the payload is not visible anymore in the hand
        loop_delay=0.4,
        end_loop_timeout=10,
    )

    return config

def save_config(config: nf_config.StringmanPilotConfig, path: Path=DEFAULT_CONFIG_PATH):
    """
    Writes the proto to a JSON file.
    """
    if path is None:
        return
    with open(path, 'w') as f:
        f.write(config.to_json(indent=2))

def load_config(path: Path=DEFAULT_CONFIG_PATH) -> nf_config.StringmanPilotConfig:
    """
    Loads the proto from a JSON file.
    """
    try:
        if path is None:
            raise FileNotFoundError # observer unit test path
        with open(path, 'r') as f:
            print(f'Loaded config from {path}')
            # Unknown fields are ignored rather than fatal: a config written by a newer
            # version, or carrying one this version has since dropped, still describes a
            # perfectly good robot and refusing to load it strands the machine.
            c = nf_config.StringmanPilotConfig().from_json(f.read(), ignore_unknown_fields=True)
            if c.camera_cal is None:
                c.camera_cal = create_default_config().camera_cal
            # Saved wide calibrations in the field are wrong for the current gripper stream, so
            # the default always replaces whatever was saved rather than only filling it in.
            c.camera_cal_wide = create_default_config().camera_cal_wide
            if c.park_data is None:
                c.park_data = nf_config.ParkData()

            # Set camera tilt on configs that existed before the field was added
            if c.anchor_type == common.AnchorType.ARPEGGIO:
                for anchor in c.anchors:
                    if anchor.indirect_line.cam_tilt is None:
                        anchor.indirect_line.cam_tilt = 30.0

            if c.max_safe_tension == 0:
                c.max_safe_tension = 16

            # Backfill fields added after this config was first saved.
            default = create_default_config()
            if c.gripper is None:
                c.gripper = default.gripper
                # nothing was recorded about this gripper at all, so it predates pole_type
                c.gripper.pole_type = common.PoleType.UNSPECIFIED
            # A config written before pole_type existed belongs to a robot built with the
            # ABS pole, so it keeps the swing length it was calibrated against. Only a
            # freshly created config gets the carbon pole.
            if c.gripper.pole_type == common.PoleType.UNSPECIFIED:
                c.gripper.pole_type = common.PoleType.ABS500
            if c.last_gantry_pos is None:
                c.last_gantry_pos = default.last_gantry_pos
            if c.last_route_source == common.RoutePoint.NA:
                c.last_route_source = default.last_route_source
            if c.last_route_destination == common.RoutePoint.NA:
                c.last_route_destination = default.last_route_destination
            if c.pick_and_place is None:
                c.pick_and_place = default.pick_and_place
            if c.input_shaper is None:
                c.input_shaper = default.input_shaper
            if c.gantry_accel_limit is None:
                c.gantry_accel_limit = default.gantry_accel_limit
            if c.accel_sink_gain is None:
                c.accel_sink_gain = default.accel_sink_gain

            # Migrate the deprecated has_been_calibrated bool to calibrated_status.
            # Older configs won't have calibrated_status set, so it will still be at its
            # zero-value (UNSET) after loading.
            if c.calibrated_status == common.CalibratedStatus.UNSET:
                c.calibrated_status = (
                    common.CalibratedStatus.FULLY_CALIBRATED if c.has_been_calibrated
                    else common.CalibratedStatus.UNCALIBRATED
                )

            return c

            
    except FileNotFoundError:
        print(f"No config found at {path}, creating default.")
        config = create_default_config()
        save_config(config, path)
        return config

def config_has_any_address(config: nf_config.StringmanPilotConfig):
    """Return true if this config has the address of at least one component"""
    return any([c.address is not None for c in [config.gripper, *config.anchors]])

if __name__ == "__main__":
    cfg = load_config(DEFAULT_CONFIG_PATH)
    print(f"Loaded config for robot: {cfg.robot_id}")
    print(f"Gripper Spin: {cfg.gripper.frame_room_spin}")