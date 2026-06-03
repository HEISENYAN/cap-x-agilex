"""Real Agilex dual-arm low-level environment scaffold.

This module follows the same low-level environment shape used by the real
Franka adapter, but leaves the hardware-specific transport details explicit.
Agilex is modeled as two 6-DoF arms plus one gripper scalar per arm, with one
main camera and two wrist cameras.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Mapping
from typing import Any

import numpy as np

from capx.envs.base import BaseEnv
from capx.utils.camera_utils import obs_get_rgb
from capx.utils.msgpack_server_client_utils import MsgpackNumpyServer
from capx.utils.video_utils import resize_with_pad

ARM_NAMES = ("left", "right")
CAMERA_TO_OBS_KEY = {
    "main": "robot0_robotview",
    "left_wrist": "robot0_left_wristview",
    "right_wrist": "robot0_right_wristview",
}
CAMERA_TO_MSG_KEY = {
    "main": "camera_main",
    "left_wrist": "camera_left_wrist",
    "right_wrist": "camera_right_wrist",
}


def _lookup(mapping: Mapping[Any, Any] | None, *keys: str) -> Any:
    if mapping is None:
        return None
    for key in keys:
        if key in mapping:
            return mapping[key]
        key_b = key.encode()
        if key_b in mapping:
            return mapping[key_b]
    return None


def _as_depth_image(depth: Any) -> np.ndarray | None:
    if depth is None:
        return None
    arr = np.asarray(depth, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    return arr


def _camera_obs_from_msg(cam: Mapping[Any, Any] | None) -> dict[str, Any]:
    obs: dict[str, Any] = {"images": {}}
    if cam is None:
        return obs

    images = _lookup(cam, "images") or {}
    rgb = _lookup(images, "rgb", "left_rgb", "color")
    if rgb is not None:
        obs["images"]["rgb"] = np.asarray(rgb, dtype=np.uint8)

    depth = _as_depth_image(_lookup(cam, "depth", "depth_data", "depth_linear"))
    if depth is not None:
        obs["images"]["depth"] = depth

    intrinsics = _lookup(cam, "intrinsics")
    if isinstance(intrinsics, Mapping):
        nested = _lookup(intrinsics, "left", "main", "camera")
        if isinstance(nested, Mapping):
            intrinsics = _lookup(nested, "intrinsics_matrix", "matrix")
    if intrinsics is not None:
        obs["intrinsics"] = np.asarray(intrinsics, dtype=np.float64)

    pose = _lookup(cam, "pose")
    if pose is not None:
        obs["pose"] = np.asarray(pose, dtype=np.float64)

    pose_mat = _lookup(cam, "pose_mat", "extrinsics", "extrinsics_matrix")
    if pose_mat is not None:
        obs["pose_mat"] = np.asarray(pose_mat, dtype=np.float64)

    return obs


class AgilexObsAdapter:
    """Convert Agilex client messages into the CaP-X observation schema.

    Expected client message shape:
        {
            "left": {"joint_pos": (6,), "gripper": float},
            "right": {"joint_pos": (6,), "gripper": float},
            "camera_main": {...},
            "camera_left_wrist": {...},
            "camera_right_wrist": {...},
        }

    Byte keys from msgpack are accepted as well.
    """

    def convert(self, msg: Mapping[Any, Any]) -> dict[str, Any]:
        obs: dict[str, Any] = {"robot_joint_pos": {}}

        for arm in ARM_NAMES:
            arm_msg = _lookup(msg, arm) or {}
            joint_values = _lookup(arm_msg, "joint_pos", "joints")
            if joint_values is None:
                joints = np.zeros(6, dtype=np.float32)
            else:
                joints = np.asarray(joint_values, dtype=np.float32)
            joints = joints.reshape(6)
            gripper_value = _lookup(arm_msg, "gripper", "gripper_pos")
            gripper = float(0.0 if gripper_value is None else gripper_value)
            obs["robot_joint_pos"][arm] = np.concatenate(
                [joints, np.array([gripper], dtype=np.float32)]
            )

        for camera_name, obs_key in CAMERA_TO_OBS_KEY.items():
            cam_msg = _lookup(msg, CAMERA_TO_MSG_KEY[camera_name], camera_name)
            obs[obs_key] = _camera_obs_from_msg(cam_msg)

        return obs


def start_msgpack_server_in_background(server: MsgpackNumpyServer):
    loop = asyncio.new_event_loop()

    def run_loop() -> None:
        asyncio.set_event_loop(loop)
        loop.run_until_complete(server.start())

    thread = threading.Thread(target=run_loop, daemon=True)
    thread.start()
    return loop, thread


class AgilexRealLowLevel(BaseEnv):
    """Low-level scaffold for a real Agilex dual-arm robot.

    The class stores and publishes normalized action dictionaries. If
    ``start_server=True``, actions are exposed through ``MsgpackNumpyServer`` in
    the same style as the existing real Franka adapter. Replace or extend
    ``_publish_action`` if your Agilex SDK uses another transport.
    """

    def __init__(
        self,
        seed: int | None = None,
        privileged: bool = False,
        enable_render: bool = False,
        viser_debug: bool = False,
        host: str = "0.0.0.0",
        port: int = 9010,
        start_server: bool = True,
        wait_for_observation: bool = True,
    ) -> None:
        super().__init__()
        self.privileged = privileged
        self.enable_render = enable_render
        self.viser_debug = viser_debug
        self.wait_for_observation = wait_for_observation
        self.adapter = AgilexObsAdapter()
        self.low_level_server: MsgpackNumpyServer | None = None
        self._server_loop = None
        self._server_thread = None
        if start_server:
            self.low_level_server = MsgpackNumpyServer(host=host, port=port)
            self._server_loop, self._server_thread = start_msgpack_server_in_background(
                self.low_level_server
            )

        self.obs: dict[str, Any] = {}
        self._current_joints = {
            "left": np.zeros(6, dtype=np.float64),
            "right": np.zeros(6, dtype=np.float64),
        }
        self._gripper_fraction = {"left": 1.0, "right": 1.0}
        self._action_publish_period = 0.02
        self.latest_action: dict[str, Any] = self._build_action()
        self._record_frames = False
        self._frame_buffer: list[np.ndarray] = []

    def _update_from_network(self) -> None:
        if self.low_level_server is None:
            return
        msg = self.low_level_server.latest_observation
        if msg is None:
            return
        new_obs = self.adapter.convert(msg)
        for key, value in new_obs.items():
            if key in CAMERA_TO_OBS_KEY.values():
                if value.get("images", {}).get("rgb") is not None:
                    self.obs[key] = value
                elif key not in self.obs:
                    self.obs[key] = value
            else:
                self.obs[key] = value

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if self.wait_for_observation:
            while "robot0_robotview" not in self.obs:
                self._update_from_network()
                print("Waiting for observation from Agilex real environment...")
                time.sleep(1.0)
        else:
            self._update_from_network()
        return self.obs, {}

    def step(self, action: Any) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        if isinstance(action, Mapping):
            self.latest_action = dict(action)
            self._publish_action(self.latest_action)
        self._update_from_network()
        return self.obs, self.compute_reward(), self.task_completed(), False, {}

    def get_observation(self) -> dict[str, Any]:
        self._update_from_network()
        return self.obs

    def move_to_joints_blocking(
        self,
        arm: str,
        joints: np.ndarray,
        *,
        gripper: float | None = None,
        tolerance: float = 0.05,
        max_steps: int = 350,
    ) -> None:
        arm = self._normalize_arm(arm)
        self._current_joints[arm] = np.asarray(joints, dtype=np.float64).reshape(6)
        if gripper is not None:
            self._gripper_fraction[arm] = float(np.clip(gripper, 0.0, 1.0))
        command = self._build_action()
        self._publish_action(command)
        self._wait_for_joint_convergence(arm, tolerance=tolerance, max_steps=max_steps)

    def move_both_to_joints_blocking(
        self,
        left_joints: np.ndarray,
        right_joints: np.ndarray,
        *,
        left_gripper: float | None = None,
        right_gripper: float | None = None,
        tolerance: float = 0.05,
        max_steps: int = 350,
    ) -> None:
        self._current_joints["left"] = np.asarray(left_joints, dtype=np.float64).reshape(6)
        self._current_joints["right"] = np.asarray(right_joints, dtype=np.float64).reshape(6)
        if left_gripper is not None:
            self._gripper_fraction["left"] = float(np.clip(left_gripper, 0.0, 1.0))
        if right_gripper is not None:
            self._gripper_fraction["right"] = float(np.clip(right_gripper, 0.0, 1.0))
        command = self._build_action()
        self._publish_action(command)
        self._wait_for_joint_convergence("left", tolerance=tolerance, max_steps=max_steps)
        self._wait_for_joint_convergence("right", tolerance=tolerance, max_steps=max_steps)

    def _set_gripper(self, arm: str, fraction: float) -> None:
        arm = self._normalize_arm(arm)
        self._gripper_fraction[arm] = float(np.clip(fraction, 0.0, 1.0))

    def _step_once(self) -> None:
        self._publish_action(self._build_action())
        if self._record_frames:
            self._record_frame()

    def _publish_action(self, command: dict[str, Any]) -> None:
        """Publish one normalized command.

        Replace this method if your Agilex controller should be called through a
        Python SDK instead of the msgpack bridge.
        """
        self.latest_action = command
        if self.low_level_server is not None:
            self.low_level_server.latest_action = command

    def _build_action(self) -> dict[str, Any]:
        return {
            "timestamp": time.time(),
            "left": {
                "joint_pos": self._current_joints["left"].astype(np.float32).tolist(),
                "gripper": float(self._gripper_fraction["left"]),
            },
            "right": {
                "joint_pos": self._current_joints["right"].astype(np.float32).tolist(),
                "gripper": float(self._gripper_fraction["right"]),
            },
        }

    def _wait_for_joint_convergence(
        self, arm: str, *, tolerance: float, max_steps: int
    ) -> None:
        last_publish = 0.0
        for _ in range(max_steps):
            self._update_from_network()
            observed = self.obs.get("robot_joint_pos", {}).get(arm)
            if observed is not None:
                current = np.asarray(observed[:6], dtype=np.float64)
                if np.linalg.norm(current - self._current_joints[arm]) < tolerance:
                    break
            now = time.time()
            if now - last_publish >= self._action_publish_period:
                self._publish_action(self._build_action())
                last_publish = now
            time.sleep(0.01)

    def _normalize_arm(self, arm: str) -> str:
        aliases = {"arm0": "left", "left": "left", "arm1": "right", "right": "right"}
        if arm not in aliases:
            raise ValueError("arm must be one of: arm0, left, arm1, right")
        return aliases[arm]

    def compute_reward(self) -> float:
        return 0.0

    def task_completed(self) -> bool:
        return False

    def enable_video_capture(self, enabled: bool = True, *, clear: bool = True) -> None:
        self._record_frames = enabled
        if clear:
            self._frame_buffer.clear()
        if enabled:
            self._record_frame()

    def get_video_frames(self, *, clear: bool = False) -> list[np.ndarray]:
        frames = [frame.copy() for frame in self._frame_buffer]
        if clear:
            self._frame_buffer.clear()
        return frames

    def _record_frame(self) -> None:
        rgbs = obs_get_rgb(self.obs)
        if not rgbs:
            return
        self._frame_buffer.append(resize_with_pad(list(rgbs.values())[0], 480, 640))

    def render(self, mode: str = "rgb_array") -> np.ndarray:
        rgb = self.obs.get("robot0_robotview", {}).get("images", {}).get("rgb")
        if rgb is not None:
            return rgb
        return np.zeros((480, 640, 3), dtype=np.uint8)

    def render_wrist(self, arm: str = "left") -> np.ndarray | None:
        arm = self._normalize_arm(arm)
        key = "robot0_left_wristview" if arm == "left" else "robot0_right_wristview"
        return self.obs.get(key, {}).get("images", {}).get("rgb")


__all__ = ["AgilexObsAdapter", "AgilexRealLowLevel"]
