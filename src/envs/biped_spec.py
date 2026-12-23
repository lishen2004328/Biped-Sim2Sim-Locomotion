"""
双足机器人规格与观测空间定义 (L0 基准考场规范)
对齐 Unitree G1 / Booster T1 典型腿部 12-DoF 构型，显式区分 Student 传感器观测与 Teacher 特权信息。
"""
from dataclasses import dataclass, field
from typing import List


@dataclass(frozen=True)
class BipedRobotSpec:
    name: str = "Booster_T1_12DoF"
    num_joints: int = 12  # 双腿各 6 DoF: hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll
    # Student 可观测真实传感器:
    # base_ang_vel(3) + projected_gravity(3) + commands(3) + dof_pos(12) + dof_vel(12) + last_actions(12) + gait_phase(2)
    student_obs_dim: int = 47
    # Teacher 额外特权信息:
    # base_lin_vel(3) + height_scan(16) + foot_contact_forces(2) + friction_coef(1) + payload_mass(1)
    priv_obs_dim: int = 23
    action_dim: int = 12
    control_dt: float = 0.02  # 50 Hz 策略控制频率
    sim_dt: float = 0.005     # 200 Hz 物理步进频率
    default_joint_pos: List[float] = field(
        default_factory=lambda: [0.0, 0.0, -0.2, 0.4, -0.2, 0.0] * 2
    )
    # PhysX (Isaac Lab) 到 MuJoCo 的关节索引映射（默认恒等映射，更换 URDF/MJCF 时在此显式校准）
    isaac_to_mujoco_joint_map: List[int] = field(
        default_factory=lambda: list(range(12))
    )

    @property
    def teacher_obs_dim(self) -> int:
        return self.student_obs_dim + self.priv_obs_dim
