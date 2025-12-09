#!/usr/bin/env python3
"""
Dual-Panda bottle-cap twisting environment in PyBullet with visualization.

Conceptually based on:
  "Twisting Lids Off with Two Hands", Lin et al., CoRL 2024.
"""

import time
from dataclasses import dataclass

import numpy as np
import gymnasium as gym
from gymnasium import spaces
import pybullet as p
import pybullet_data
import sys
from pathlib import Path

from .env_config import EnvConfig

# Add a parent directory to a path
sys.path.append(str(Path(__file__).resolve().parent.parent))

# ---------------------------- Utility structures ---------------------------- #

# @dataclass
# class EnvConfig:
#     use_gui: bool = True
#     control_dt: float = 1.0 / 50.0        # policy control frequency ~50 Hz
#     sim_substeps: int = 4                 # physics substeps per control step
#     max_steps: int = 1000                  # per episode
#     action_scale: float = 0.005            # radians added to each joint / step
#     ema_alpha: float = 0.05               # EMA smoothing on joint deltas

#     # Reward weights
#     w_twist: float = 50.0                  # reward per rad of lid rotation
#     w_contact: float = 1.0                # contact reward scale
#     w_work: float = 0.01                  # penalize large actions
#     w_pose: float = 0.5                   # pose alignment term

#     # Contact reward distance scaling
#     contact_alpha: float = 50.0

#     # Episode termination thresholds
#     min_bottle_height: float = 0.0        # if bottle drops below, episode ends
#     target_twist: float = np.pi/2     # 1 full rotation = "success" target
class DualPandaLidTwistEnv(gym.Env):
    """
    Two Franka Panda arms grasp a bottle and twist its lid.

    Action:
      - 14D vector: relative joint position deltas (7 per arm, no grippers).

    Observation:
      - 7 Panda left joint angles
      - 7 Panda right joint angles
      - 3D position of bottle base CoM
      - 3D position of bottle lid CoM
      -> 20D vector
    """

    metadata = {"render_modes": ["human"], "render_fps": 50}

    def __init__(self, cfg: EnvConfig = EnvConfig()):
        super().__init__()
        self.cfg = cfg

        # Connect to PyBullet
        if cfg.use_gui:
            self.client_id = p.connect(p.GUI)
        else:
            self.client_id = p.connect(p.DIRECT)

        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.resetSimulation()
        p.setGravity(0, 0, -9.81)

        # Physics timing
        self.sim_dt = cfg.control_dt / cfg.sim_substeps
        p.setTimeStep(self.sim_dt)

        # Visualization state
        self.debug_items = {
            "bottle_axis": -1,
            "left_line": -1,
            "right_line": -1,
            "info_text": -1,
        }

        self.project_root = Path(__file__).resolve().parent.parent

        # Load world, robots, bottle
        self._load_world()

        self.left_panda = None
        self.right_panda = None
        self.bottle_id = None
        self.lid_joint_index = 0

        # Internal state
        self.left_arm_joints = list(range(7))
        self.right_arm_joints = list(range(7))

        self.left_ee_link = 11   # Panda end-effector link index in PyBullet
        self.right_ee_link = 11

        self._load_robots()
        self._create_bottle()

        self.observation_dict = {
            "q_left_pos" : 7,
            "q_right_pos" : 7,
            "bottle_pos" : 3,
            "cap_pos" : 3,
        }
        self.obs_dim = sum(self.observation_dict.values())
        self.action_dict = {
            "q_left_delta" : 7,
            "q_right_delta" : 7,
        }
        self.action_dim = sum(self.action_dict.values())

        # Define Gymnasium spaces
        # Observation: 20D (7 left joints + 7 right joints + 3 bottle pos + 3 lid pos)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(20,), dtype=np.float32
        )
        # Action: 14D (7 per arm, normalized to [-1, 1])
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(14,), dtype=np.float32
        )

        self.left_q_target = np.zeros(7)
        self.right_q_target = np.zeros(7)
        self.action = np.zeros(14)
        self.prev_lid_angle = 0.0
        self.total_twist = 0.0
        self.step_count = 0

        if self.cfg.use_gui:
            self._setup_camera()

    # --------------------------------------------------------------------- #
    #                          World / robot setup                          #
    # --------------------------------------------------------------------- #

    def _load_world(self):
        # Plane
        p.loadURDF("plane.urdf", basePosition=[0.0,0.0,-0.18])

        # Simple table
        table_collision = p.createCollisionShape(
            p.GEOM_BOX, halfExtents=[0.4, 0.4, 0.02]
        )
        table_visual = p.createVisualShape(
            p.GEOM_BOX, halfExtents=[0.4, 0.4, 0.02], rgbaColor=[0.8, 0.8, 0.8, 1.0]
        )
        p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=table_collision,
            baseVisualShapeIndex=table_visual,
            basePosition=[0.4, 0.7, -0.18],
        )

    def _setup_camera(self):
        """Set a nice default camera view for the GUI."""
        distance = 1.4
        yaw = -90.0        # rotate around vertical axis
        pitch = -20.0    # look slightly down
        target = [0.0, 0.4, 0.3]
        p.resetDebugVisualizerCamera(distance, yaw, pitch, target)

    def _load_robots(self):
        # Left Panda base pose
        left_base_pos = [0.4,1.0,-0.18]
        left_base_orn = p.getQuaternionFromEuler([0, 0, np.pi])

        # Right Panda base pose (mirrored)
        right_base_pos = [0.4,0.4,-0.18]
        right_base_orn = p.getQuaternionFromEuler([0, 0, np.pi])

        flags = p.URDF_USE_SELF_COLLISION
        # robot_urdf = str(self.project_root / "data/franka/franka_description/panda_dae.urdf")
        robot_urdf = "franka_panda/panda.urdf"
        self.left_panda = p.loadURDF(
            robot_urdf,
            basePosition=left_base_pos,
            baseOrientation=left_base_orn,
            useFixedBase=True,
            flags=flags,
        )
        self.right_panda = p.loadURDF(
            robot_urdf,
            basePosition=right_base_pos,
            baseOrientation=right_base_orn,
            useFixedBase=True,
            flags=flags,
        )

        # Disable default motors for arm joints (we will control them explicitly)
        for robot_id in (self.left_panda, self.right_panda):
            num_joints = p.getNumJoints(robot_id)
            for j in range(num_joints):
                p.setJointMotorControl2(
                    robot_id,
                    j,
                    controlMode=p.VELOCITY_CONTROL,
                    force=0.0,
                )

        # Reset arms to nominal home positions
        # self.left_q_init = np.array([0.60289719,0.67936046,-0.1319583,-0.45828048,-0.32635582,1.88336131,-0.27480477])
        self.left_q_init = np.array([-0.14807202,1.11023977,1.26493256,-0.45418623,0.45165767,1.64430071,2.64186887])
        for j, q in zip(self.left_arm_joints, self.left_q_init):
            p.resetJointState(self.left_panda, j, q, targetVelocity=0.0)

        # self.right_q_init = np.array([-0.19267499,0.57584377,-0.05696683,-0.46125184,0.04773829,1.57544157,-1.0361696])
        self.right_q_init = np.array([-0.17980114,0.83202938,0.18487139,-0.42880334,-1.69325485,1.63503076,-1.10154063])
        for j, q in zip(self.right_arm_joints, self.right_q_init):
            p.resetJointState(self.right_panda, j, q, targetVelocity=0.0)

        # Neutral configuration
        neutral_q = np.array(
            [0.0, -0.3, 0.0, -2.0, 0.0, 2.0, 0.8], dtype=np.float32
        )
        self.left_q_target = self.left_q_init.copy()
        self.right_q_target = self.right_q_init.copy()
        self._apply_arm_targets()
        self.action = np.zeros(14)

        # Close grippers slightly
        self._set_gripper(self.left_panda, width=0.05)
        self._set_gripper(self.right_panda, width=0.05)

    def _set_gripper(self, robot_id, width: float):
        """
        Symmetric control of Panda gripper fingers.

        'width' ~= distance between fingers. Each finger joint moves by width/2.
        Panda finger joints are indices 9 and 10 in the PyBullet URDF.
        """
        finger_pos = width / 2.0
        max_force = 20.0
        for j in [9, 10]:
            p.setJointMotorControl2(
                robot_id,
                j,
                controlMode=p.POSITION_CONTROL,
                targetPosition=finger_pos,
                force=max_force,
            )

    def _create_bottle(self):
        """
        Load bottle with cap from URDF file.
        """
        # Position bottle on table
        # bottle_base_pos = [-0.3, 0.48, 0.5]
        # bottle_base_orn = p.getQuaternionFromEuler([-np.pi/2, np.pi/2, 0])
        bottle_base_pos = [-0.30,0.70,0.38]
        bottle_base_orn = p.getQuaternionFromEuler([0, 0, 0])

        # Load bottle URDF
        bottle_urdf_path = str(self.project_root / "data/bottle/bottle_with_cap.urdf")
        self.bottle_id = p.loadURDF(
            bottle_urdf_path,
            basePosition=bottle_base_pos,
            baseOrientation=bottle_base_orn,
            useFixedBase=False,
        )

        # Find the lid joint index by name
        num_joints = p.getNumJoints(self.bottle_id)
        self.lid_joint_index = -1

        for j in range(num_joints):
            joint_info = p.getJointInfo(self.bottle_id, j)
            joint_name = joint_info[1].decode('utf-8')
            if 'lid' in joint_name.lower() or 'cap' in joint_name.lower():
                self.lid_joint_index = j
                break

        # If no lid joint found by name, assume first revolute joint
        if self.lid_joint_index == -1:
            for j in range(num_joints):
                joint_info = p.getJointInfo(self.bottle_id, j)
                joint_type = joint_info[2]
                if joint_type == p.JOINT_REVOLUTE:
                    self.lid_joint_index = j
                    break

        if self.lid_joint_index == -1:
            raise RuntimeError(f"No lid joint found in bottle URDF. Number of joints: {num_joints}")

        # Joint damping / friction to emulate "brake"
        p.changeDynamics(
            self.bottle_id, 
            self.lid_joint_index,
            linearDamping=0.04, 
            angularDamping=0.04
        )
        p.setJointMotorControl2(
            self.bottle_id,
            self.lid_joint_index,
            controlMode=p.VELOCITY_CONTROL,
            targetVelocity=0.0,
            force=0.1,  # resist twist a bit
        )

        self.prev_lid_angle = self._get_lid_angle()
        self.total_twist = 0.0

    # --------------------------------------------------------------------- #
    #                            Core API methods                           #
    # --------------------------------------------------------------------- #

    def reset(self, seed=None, options=None):
        """Reset simulation, robots, and bottle."""
        super().reset(seed=seed)
        p.resetSimulation()
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(self.sim_dt)

        if self.cfg.use_gui:
            # Optional: turn off PyBullet GUI clutter
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)

        self._load_world()
        self._load_robots()
        self._create_bottle()

        self.step_count = 0
        self.debug_items = {
            "bottle_axis": -1,
            "left_line": -1,
            "right_line": -1,
            "info_text": -1,
        }
        if self.cfg.use_gui:
            self._setup_camera()

        obs = self._get_observation()
        return obs, {}

    def step(self, action: np.ndarray):
        """
        Apply one control step.

        Args:
            action: np.ndarray shape (14,), joint deltas for both arms.

        Returns:
            obs, reward, done, info
        """
        cfg = self.cfg
        action = np.asarray(action, dtype=np.float32)
        assert action.shape == (14,)
        self.action = cfg.ema_alpha * self.action + (1.0 - cfg.ema_alpha) * action

        # Split action
        left_delta = self.action[:7]
        right_delta = self.action[7:]

        # Scale
        left_delta *= cfg.action_scale
        right_delta *= cfg.action_scale

        # EMA smoothing
        self.left_q_target = self.left_q_target + left_delta
        self.right_q_target = self.right_q_target + right_delta

        # Apply joint targets to both robots
        self._apply_arm_targets()

        # Step physics
        for _ in range(cfg.sim_substeps):
            p.stepSimulation()
            if cfg.use_gui:
                time.sleep(self.sim_dt)

        # Compute reward
        lid_angle = self._get_lid_angle()
        twist_delta = lid_angle - self.prev_lid_angle
        self.prev_lid_angle = lid_angle
        self.total_twist += twist_delta

        twist_reward = cfg.w_twist * twist_delta
        contact_reward = cfg.w_contact * self._compute_contact_reward()
        pose_reward = cfg.w_pose * self._compute_pose_reward()
        # work_penalty = cfg.w_work * np.sum(action ** 2)

        # reward = twist_reward + contact_reward + pose_reward - work_penalty
        reward = twist_reward + contact_reward + pose_reward

        # Observation & termination
        obs = self._get_observation()
        self.step_count += 1

        terminated = False
        truncated = False
        info = {
            "twist_delta": float(twist_delta),
            "lid_angle": float(lid_angle),
            "total_twist": float(self.total_twist),
            "termination": "N/A"
        }

        # Termination conditions
        base_pos, _ = p.getBasePositionAndOrientation(self.bottle_id)
        if base_pos[2] < self.cfg.min_bottle_height:
            terminated = True
            info["termination"] = "dropped"
        elif abs(self.total_twist) > self.cfg.target_twist:
            terminated = True
            info["termination"] = "twist_reached"
        elif self.step_count >= self.cfg.max_steps:
            truncated = True
            info["termination"] = "time_limit"

        # ---------------------- VISUALIZATION UPDATE ---------------------- #
        if self.cfg.use_gui:
            self._update_debug_visuals(info)
        # ------------------------------------------------------------------ #

        return obs, reward, terminated, truncated, info

    def close(self):
        p.disconnect(self.client_id)

    # --------------------------------------------------------------------- #
    #                       Observation & reward helpers                    #
    # --------------------------------------------------------------------- #

    def _get_lid_angle(self):
        joint_state = p.getJointState(self.bottle_id, self.lid_joint_index)
        return joint_state[0]  # position

    def _get_observation(self):
        # Arm joint angles
        q_left = np.array(
            [p.getJointState(self.left_panda, j)[0] for j in self.left_arm_joints],
            dtype=np.float32,
        )
        q_right = np.array(
            [p.getJointState(self.right_panda, j)[0] for j in self.right_arm_joints],
            dtype=np.float32,
        )

        base_pos, _ = p.getBasePositionAndOrientation(self.bottle_id)
        lid_state = p.getLinkState(self.bottle_id, self.lid_joint_index)
        lid_pos = lid_state[0]

        obs = np.concatenate([q_left, q_right, base_pos, lid_pos], axis=0)
        return obs

    def _apply_arm_targets(self):
        max_force = 150.0
        p.setJointMotorControlArray(
            self.left_panda,
            jointIndices=self.left_arm_joints,
            controlMode=p.POSITION_CONTROL,
            targetPositions=self.left_q_target.tolist(),
            forces=[max_force] * len(self.left_arm_joints),
        )
        p.setJointMotorControlArray(
            self.right_panda,
            jointIndices=self.right_arm_joints,
            controlMode=p.POSITION_CONTROL,
            targetPositions=self.right_q_target.tolist(),
            forces=[max_force] * len(self.right_arm_joints),
        )

    def _compute_contact_reward(self):
        """
        Fingertip contact reward based on normal forces.
        """
        tip_links = [9, 10]

        left_contacts = p.getContactPoints(bodyA=self.left_panda, bodyB=self.bottle_id)
        right_contacts = p.getContactPoints(bodyA=self.right_panda, bodyB=self.bottle_id)

        def sum_tip_force(contacts, tip_link_ids, target_bottle_link=None):
            total = 0.0
            for cp in contacts:
                link_a = cp[3]
                link_b = cp[4]
                normal_force = cp[9]
                if link_a in tip_link_ids and (target_bottle_link is None or link_b == target_bottle_link):
                    total += max(0.0, normal_force)
            return total

        left_force = sum_tip_force(left_contacts, tip_links, target_bottle_link=0)
        right_force = sum_tip_force(right_contacts, tip_links, target_bottle_link=1)

        gain = float(self.cfg.contact_alpha)
        r_left = np.tanh(gain * left_force)
        r_right = np.tanh(gain * right_force)

        return float(r_left + r_right)

    def _compute_pose_reward(self):
        """
        Encourage bottle main axis to align with world z.
        """
        _, base_orn = p.getBasePositionAndOrientation(self.bottle_id)
        base_rot = p.getMatrixFromQuaternion(base_orn)
        # Local z-axis of bottle (3rd column of rotation matrix)
        z_axis = np.array([base_rot[2], base_rot[5], base_rot[8]], dtype=np.float32)
        # z_axis = np.array([base_rot[0], base_rot[3], base_rot[6]])
        z_axis = z_axis / (np.linalg.norm(z_axis) + 1e-8)

        world_z = np.array([0.0, 0.0, 1.0])
        # world_z = np.array([1.0, 0.0, 0.0])
        cos_theta = np.clip(np.dot(z_axis, world_z), -1.0, 1.0)

        angle = np.arccos(cos_theta)
        return -angle  # <= 0

    # --------------------------------------------------------------------- #
    #                        Visualization / debug lines                    #
    # --------------------------------------------------------------------- #

    def _update_debug_visuals(self, info_dict):
        """
        Draw:
          - bottle axis line
          - EE → keypoint lines
          - overlay text with lid angle & twist
        """
        # Bottle base and orientation
        base_pos, base_orn = p.getBasePositionAndOrientation(self.bottle_id)
        base_rot = p.getMatrixFromQuaternion(base_orn)
        z_axis = np.array([base_rot[2], base_rot[5], base_rot[8]])
        z_axis = z_axis / (np.linalg.norm(z_axis) + 1e-8)

        base_pos = np.array(base_pos)
        axis_end = base_pos + 0.2 * z_axis

        # Bottle keypoints
        lid_state = p.getLinkState(self.bottle_id, self.lid_joint_index)
        lid_pos = np.array(lid_state[0])
        body_top = base_pos + np.array([0.0, 0.0, 0.07])

        # EE positions
        left_ee = np.array(
            p.getLinkState(self.left_panda, self.left_ee_link)[0]
        )
        right_ee = np.array(
            p.getLinkState(self.right_panda, self.right_ee_link)[0]
        )

        # Bottle axis (yellow-ish)
        self.debug_items["bottle_axis"] = p.addUserDebugLine(
            base_pos.tolist(),
            axis_end.tolist(),
            lineWidth=3.0,
            lifeTime=0,
            replaceItemUniqueId=self.debug_items["bottle_axis"],
        )

        # Left EE -> body_top (blue-ish)
        self.debug_items["left_line"] = p.addUserDebugLine(
            left_ee.tolist(),
            body_top.tolist(),
            lineWidth=2.0,
            lifeTime=0,
            replaceItemUniqueId=self.debug_items["left_line"],
        )

        # Right EE -> lid_pos (red-ish)
        self.debug_items["right_line"] = p.addUserDebugLine(
            right_ee.tolist(),
            lid_pos.tolist(),
            lineWidth=2.0,
            lifeTime=0,
            replaceItemUniqueId=self.debug_items["right_line"],
        )

        # Info text above bottle
        text = (
            f"step: {self.step_count}  "
            f"lid_angle: {info_dict['lid_angle']:.3f} rad  "
            f"total_twist: {info_dict['total_twist']:.3f} rad"
        )

        # Slight offset above bottle
        text_pos = (base_pos + np.array([0.0, 0.0, 0.22])).tolist()

        self.debug_items["info_text"] = p.addUserDebugText(
            text,
            text_pos,
            textSize=1.4,
            lifeTime=0,
            replaceItemUniqueId=self.debug_items["info_text"],
        )


# ------------------------------------------------------------------------- #
#                        Simple test / visualization loop                  #
# ------------------------------------------------------------------------- #

if __name__ == "__main__":
    cfg = EnvConfig(use_gui=True)
    env = DualPandaLidTwistEnv(cfg)

    obs, _ = env.reset()
    print("Initial obs shape:", obs.shape)

    # Scripted "twist" policy (for visual debugging)
    for episode in range(30):
        obs, _ = env.reset()
        done = False
        t = 0.0
        while not done:
            # Simple hand-crafted action
            a = np.zeros(14, dtype=np.float32)
            # small oscillation on right wrist joints (5 & 6)
            a[5] = -0.1 * np.sin(2.0 * np.pi * 0.125 * t)
            a[6] = -0.1 * np.cos(2.0 * np.pi * 0.125 * t)
            a[7 + 5] = 0.3 * np.sin(2.0 * np.pi * 0.125 * t)
            a[7 + 6] = 0.3 * np.cos(2.0 * np.pi * 0.125 * t)

            obs, reward, terminated, truncated, info = env.step(a)
            done = terminated or truncated
            t += cfg.control_dt

            if episode == 0 and env.step_count % 20 == 0:
                print(
                    f"step={env.step_count}, "
                    f"reward={reward:.3f}, "
                    f"lid_angle={info['lid_angle']:.3f}, "
                    f"total_twist={info['total_twist']:.3f}"
                )

        print(f"Episode {episode} finished with info:", info)

    env.close()
