"""Control API scaffold for Agilex dual-arm robots."""

from __future__ import annotations

from typing import Any

import numpy as np

from capx.envs.base import BaseEnv
from capx.integrations.base_api import ApiBase


class AgilexControlApi(ApiBase):
    """LLM-facing control helpers for an Agilex dual-arm robot.

    The robot is assumed to have two 6-DoF arms. Public API names use arm0 for
    the left arm and arm1 for the right arm to match existing bimanual CaP-X
    naming conventions.
    """

    def __init__(
        self,
        env: BaseEnv,
        *,
        initialize_perception: bool = False,
        initialize_motion: bool = False,
        debug: bool = False,
    ) -> None:
        super().__init__(env)
        self.debug = debug
        self.initialize_perception = initialize_perception
        self.initialize_motion = initialize_motion
        self._ik_solvers: dict[str, Any] = {}
        self._perception_models: dict[str, Any] = {}

        if initialize_motion:
            self._initialize_motion_stack()
        if initialize_perception:
            self._initialize_perception_stack()

    def functions(self) -> dict[str, Any]:
        return {
            "get_observation": self.get_observation,
            "get_camera_observation": self.get_camera_observation,
            "move_to_joints_arm0": self.move_to_joints_arm0,
            "move_to_joints_arm1": self.move_to_joints_arm1,
            "move_to_joints_both": self.move_to_joints_both,
            "open_gripper_arm0": self.open_gripper_arm0,
            "close_gripper_arm0": self.close_gripper_arm0,
            "open_gripper_arm1": self.open_gripper_arm1,
            "close_gripper_arm1": self.close_gripper_arm1,
            "solve_ik_arm0": self.solve_ik_arm0,
            "solve_ik_arm1": self.solve_ik_arm1,
            "goto_pose_arm0": self.goto_pose_arm0,
            "goto_pose_arm1": self.goto_pose_arm1,
            "get_object_pose": self.get_object_pose,
            "sample_grasp_pose": self.sample_grasp_pose,
        }

    def get_observation(self) -> dict[str, Any]:
        """Get the latest robot and camera observation.

        Returns:
            observation:
                Dictionary with:
                - ``robot_joint_pos["left"]``: shape (7,), six joints plus gripper.
                - ``robot_joint_pos["right"]``: shape (7,), six joints plus gripper.
                - ``robot0_robotview``: main camera RGB/depth/intrinsics/extrinsics.
                - ``robot0_left_wristview``: left wrist camera.
                - ``robot0_right_wristview``: right wrist camera.
        """
        self._log_step("get_observation", "Capturing Agilex observation ...")
        obs = self._env.get_observation()
        main_rgb = obs.get("robot0_robotview", {}).get("images", {}).get("rgb")
        self._log_step_update(images=main_rgb)
        return obs

    def get_camera_observation(self, camera: str = "main") -> dict[str, Any]:
        """Get one camera observation.

        Args:
            camera: One of ``"main"``, ``"left_wrist"``, ``"right_wrist"``.

        Returns:
            Camera dictionary with ``images``, ``intrinsics``, ``pose``, and
            ``pose_mat`` when provided by the real robot client.
        """
        key = self._camera_key(camera)
        return self._env.get_observation().get(key, {})

    def move_to_joints_arm0(
        self, joints: np.ndarray, gripper: float | None = None
    ) -> None:
        """Move the left arm to six joint positions.

        Args:
            joints: Shape (6,), joint targets in radians.
            gripper: Optional gripper fraction, 0.0 closed and 1.0 open.
        """
        self._env.move_to_joints_blocking("left", joints, gripper=gripper)

    def move_to_joints_arm1(
        self, joints: np.ndarray, gripper: float | None = None
    ) -> None:
        """Move the right arm to six joint positions.

        Args:
            joints: Shape (6,), joint targets in radians.
            gripper: Optional gripper fraction, 0.0 closed and 1.0 open.
        """
        self._env.move_to_joints_blocking("right", joints, gripper=gripper)

    def move_to_joints_both(
        self,
        left_joints: np.ndarray,
        right_joints: np.ndarray,
        left_gripper: float | None = None,
        right_gripper: float | None = None,
    ) -> None:
        """Move both arms to six-joint targets.

        Args:
            left_joints: Shape (6,), left arm joint targets in radians.
            right_joints: Shape (6,), right arm joint targets in radians.
            left_gripper: Optional left gripper fraction.
            right_gripper: Optional right gripper fraction.
        """
        self._env.move_both_to_joints_blocking(
            left_joints,
            right_joints,
            left_gripper=left_gripper,
            right_gripper=right_gripper,
        )

    def open_gripper_arm0(self) -> None:
        """Open the left gripper."""
        self._env._set_gripper("left", 1.0)
        self._env._step_once()

    def close_gripper_arm0(self) -> None:
        """Close the left gripper."""
        self._env._set_gripper("left", 0.0)
        self._env._step_once()

    def open_gripper_arm1(self) -> None:
        """Open the right gripper."""
        self._env._set_gripper("right", 1.0)
        self._env._step_once()

    def close_gripper_arm1(self) -> None:
        """Close the right gripper."""
        self._env._set_gripper("right", 0.0)
        self._env._step_once()

    def solve_ik_arm0(self, position: np.ndarray, quaternion_wxyz: np.ndarray) -> np.ndarray:
        """Solve IK for the left 6-DoF arm.

        Args:
            position: Shape (3,), target XYZ in the robot world frame, meters.
            quaternion_wxyz: Shape (4,), target orientation as WXYZ quaternion.

        Returns:
            Shape (6,), joint targets in radians.
        """
        raise NotImplementedError(
            "Fill in Agilex left-arm IK here. Connect Pyroki, your Agilex SDK IK, "
            "or another 6-DoF IK solver and return six joint targets."
        )

    def solve_ik_arm1(self, position: np.ndarray, quaternion_wxyz: np.ndarray) -> np.ndarray:
        """Solve IK for the right 6-DoF arm.

        Args:
            position: Shape (3,), target XYZ in the robot world frame, meters.
            quaternion_wxyz: Shape (4,), target orientation as WXYZ quaternion.

        Returns:
            Shape (6,), joint targets in radians.
        """
        raise NotImplementedError(
            "Fill in Agilex right-arm IK here. Connect Pyroki, your Agilex SDK IK, "
            "or another 6-DoF IK solver and return six joint targets."
        )

    def goto_pose_arm0(
        self, position: np.ndarray, quaternion_wxyz: np.ndarray, gripper: float | None = None
    ) -> None:
        """Move the left end effector to a Cartesian pose via IK."""
        joints = self.solve_ik_arm0(position, quaternion_wxyz)
        self.move_to_joints_arm0(joints, gripper=gripper)

    def goto_pose_arm1(
        self, position: np.ndarray, quaternion_wxyz: np.ndarray, gripper: float | None = None
    ) -> None:
        """Move the right end effector to a Cartesian pose via IK."""
        joints = self.solve_ik_arm1(position, quaternion_wxyz)
        self.move_to_joints_arm1(joints, gripper=gripper)

    def get_object_pose(
        self, object_name: str, camera: str = "main"
    ) -> tuple[np.ndarray, np.ndarray]:
        """Estimate an object pose from one camera.

        Args:
            object_name: Natural language target, for example ``"red cup"``.
            camera: One of ``"main"``, ``"left_wrist"``, ``"right_wrist"``.

        Returns:
            ``(position, quaternion_wxyz)`` in the robot world frame.
        """
        raise NotImplementedError(
            "Fill in Agilex perception here. Reuse SAM3/OWL-ViT/SAM2 plus depth "
            "projection once your camera intrinsics and extrinsics are calibrated."
        )

    def sample_grasp_pose(
        self, object_name: str, camera: str = "main"
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample a grasp pose for an object from RGB-D observations."""
        raise NotImplementedError(
            "Fill in Agilex grasp planning here. Reuse Contact-GraspNet or your "
            "preferred grasp planner with the selected RGB-D camera."
        )

    def _initialize_motion_stack(self) -> None:
        raise NotImplementedError(
            "Fill in Agilex motion initialization here: robot description, IK "
            "solver, joint limits, and arm link names."
        )

    def _initialize_perception_stack(self) -> None:
        raise NotImplementedError(
            "Fill in Agilex perception initialization here: SAM3/SAM2/OWL-ViT, "
            "Contact-GraspNet, or your own services."
        )

    def _camera_key(self, camera: str) -> str:
        camera_keys = {
            "main": "robot0_robotview",
            "left_wrist": "robot0_left_wristview",
            "right_wrist": "robot0_right_wristview",
        }
        if camera not in camera_keys:
            raise ValueError("camera must be one of: main, left_wrist, right_wrist")
        return camera_keys[camera]
