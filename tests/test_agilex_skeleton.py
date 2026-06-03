import numpy as np


def test_agilex_observation_adapter_repackages_dual_arm_and_three_cameras():
    from capx.envs.simulators.agilex_real import AgilexObsAdapter

    rgb = np.zeros((4, 5, 3), dtype=np.uint8)
    depth = np.ones((4, 5), dtype=np.float32)
    intrinsics = np.eye(3, dtype=np.float64)
    pose = np.array([0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    pose_mat = np.eye(4, dtype=np.float64)

    msg = {
        b"left": {b"joint_pos": np.arange(6), b"gripper": 0.25},
        b"right": {b"joint_pos": np.arange(6, 12), b"gripper": 0.75},
        b"camera_main": {
            b"images": {b"rgb": rgb},
            b"depth": depth,
            b"intrinsics": intrinsics,
            b"pose": pose,
            b"pose_mat": pose_mat,
        },
        b"camera_left_wrist": {
            b"images": {b"rgb": rgb + 1},
            b"depth": depth + 1,
            b"intrinsics": intrinsics,
            b"pose": pose,
            b"pose_mat": pose_mat,
        },
        b"camera_right_wrist": {
            b"images": {b"rgb": rgb + 2},
            b"depth": depth + 2,
            b"intrinsics": intrinsics,
            b"pose": pose,
            b"pose_mat": pose_mat,
        },
    }

    obs = AgilexObsAdapter().convert(msg)

    assert obs["robot_joint_pos"]["left"].shape == (7,)
    assert obs["robot_joint_pos"]["right"].shape == (7,)
    assert obs["robot0_robotview"]["images"]["rgb"].shape == (4, 5, 3)
    assert obs["robot0_robotview"]["images"]["depth"].shape == (4, 5, 1)
    assert obs["robot0_left_wristview"]["images"]["rgb"][0, 0, 0] == 1
    assert obs["robot0_right_wristview"]["images"]["depth"].shape == (4, 5, 1)


def test_agilex_api_and_low_level_are_registered():
    import capx.envs.simulators  # noqa: F401
    import capx.integrations  # noqa: F401
    from capx.envs.base import list_envs
    from capx.integrations.base_api import list_apis

    assert "agilex_real_low_level" in list_envs()
    assert "AgilexControlApi" in list_apis()


def test_agilex_control_api_exposes_dual_arm_functions():
    from capx.envs.simulators.agilex_real import AgilexRealLowLevel
    from capx.integrations.agilex.control import AgilexControlApi

    env = AgilexRealLowLevel(start_server=False, wait_for_observation=False)
    api = AgilexControlApi(env, initialize_perception=False, initialize_motion=False)

    names = set(api.functions())

    assert {
        "get_observation",
        "get_camera_observation",
        "move_to_joints_arm0",
        "move_to_joints_arm1",
        "move_to_joints_both",
        "open_gripper_arm0",
        "close_gripper_arm0",
        "open_gripper_arm1",
        "close_gripper_arm1",
        "solve_ik_arm0",
        "solve_ik_arm1",
        "goto_pose_arm0",
        "goto_pose_arm1",
    }.issubset(names)


def test_agilex_low_level_records_expected_dual_arm_command():
    from capx.envs.simulators.agilex_real import AgilexRealLowLevel

    env = AgilexRealLowLevel(start_server=False, wait_for_observation=False)
    env.move_both_to_joints_blocking(
        left_joints=np.arange(6, dtype=np.float64),
        right_joints=np.arange(6, 12, dtype=np.float64),
        left_gripper=0.1,
        right_gripper=0.9,
        max_steps=0,
    )

    assert env.latest_action["left"]["joint_pos"] == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    assert env.latest_action["right"]["joint_pos"] == [6.0, 7.0, 8.0, 9.0, 10.0, 11.0]
    assert env.latest_action["left"]["gripper"] == 0.1
    assert env.latest_action["right"]["gripper"] == 0.9
