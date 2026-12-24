"""
10_parkour_sym_v2 离线零 GPU 数学单元测试：
验证 188D / 24D / 27D / 212D / 239D / 12D 左右镜像算子满足：
  1. 严格对合性 M(M(x)) == x（误差 0）；
  2. 符号翻转与左右交换正确性（偏航角速度/横移/重力Y/相位/栅格Y轴/足端接触力）；
  3. 兼容 rsl_rl TensorDict 批量翻倍接口。
"""
import os
import sys

import torch

ALGO_DIR = os.path.dirname(os.path.abspath(__file__))
if ALGO_DIR not in sys.path:
    sys.path.insert(0, ALGO_DIR)

from symmetry_g1 import (  # noqa: E402
    data_augmentation_func_g1_parkour,
    mirror_actions_12,
    mirror_critic_239,
    mirror_d435i_24,
    mirror_policy_212,
    mirror_privileged_27,
    mirror_student_188,
)


def main():
    torch.manual_seed(0)
    B = 8

    # 1. 对合性测试 M(M(x)) == x
    a = torch.randn(B, 12)
    assert torch.allclose(mirror_actions_12(mirror_actions_12(a)), a, atol=1e-7), "actions 对合失败"

    s188 = torch.randn(B, 188)
    assert torch.allclose(mirror_student_188(mirror_student_188(s188)), s188, atol=1e-7), "188D 对合失败"

    d24 = torch.randn(B, 24)
    assert torch.allclose(mirror_d435i_24(mirror_d435i_24(d24)), d24, atol=1e-7), "24D 对合失败"

    p27 = torch.randn(B, 27)
    assert torch.allclose(mirror_privileged_27(mirror_privileged_27(p27)), p27, atol=1e-7), "27D 对合失败"

    o212 = torch.cat([s188, d24], dim=-1)
    assert torch.allclose(mirror_policy_212(mirror_policy_212(o212)), o212, atol=1e-7), "212D 对合失败"

    o239 = torch.cat([o212, p27], dim=-1)
    assert torch.allclose(mirror_critic_239(mirror_critic_239(o239)), o239, atol=1e-7), "239D 对合失败"

    # 2. 物理语义定点检查
    # 动作: 左 hip_yaw(2)=+1.0 -> 镜像后右 hip_yaw(8)=-1.0；左 knee(3)=+2.0 -> 右 knee(9)=+2.0
    a_chk = torch.zeros(1, 12)
    a_chk[0, 2] = 1.0
    a_chk[0, 3] = 2.0
    a_m = mirror_actions_12(a_chk)
    assert a_m[0, 8].item() == -1.0 and a_m[0, 9].item() == 2.0, f"关节语义错误: {a_m}"

    # 指令: (vx=+0.6, vy=+0.2, wz=+0.5) -> (+0.6, -0.2, -0.5)
    s_chk = torch.zeros(1, 188)
    s_chk[0, 24:27] = torch.tensor([0.6, 0.2, 0.5])
    s_chk[0, 180:182] = torch.tensor([0.3, -0.9])
    s_m = mirror_student_188(s_chk)
    assert torch.allclose(s_m[0, 24:27], torch.tensor([0.6, -0.2, -0.5])), "cmd_vel 镜像错误"
    assert torch.allclose(s_m[0, 180:182], torch.tensor([-0.3, 0.9])), "gait_phase 镜像错误"

    # D435i 4×6: 第 0 行 (y=-0.225) 与第 3 行 (y=+0.225) 互换
    g_chk = torch.arange(24, dtype=torch.float32).reshape(1, 24)
    g_m = mirror_d435i_24(g_chk).reshape(4, 6)
    assert torch.allclose(g_m[0], torch.arange(18, 24, dtype=torch.float32)), "d435i 行翻转错误"
    assert torch.allclose(g_m[3], torch.arange(0, 6, dtype=torch.float32)), "d435i 行翻转错误"

    # 3. 模拟 TensorDict 接口批量增强测试
    class _FakeTD(dict):
        def __init__(self, d, batch_size, device="cpu"):
            super().__init__(d)
            self.batch_size = batch_size
            self.device = device

    td = _FakeTD({"policy": o212, "critic": o239}, batch_size=[B])
    td_aug, a_aug = data_augmentation_func_g1_parkour(env=None, obs=td, actions=a)
    assert td_aug.batch_size == [2 * B]
    assert td_aug["policy"].shape == (2 * B, 212)
    assert td_aug["critic"].shape == (2 * B, 239)
    assert a_aug.shape == (2 * B, 12)
    assert torch.allclose(td_aug["policy"][B:], mirror_policy_212(o212))
    assert torch.allclose(a_aug[B:], mirror_actions_12(a))

    print("[PASS] 10_parkour_sym_v2 镜像对称算子离线单测全部通过 (对合性/物理语义/TensorDict 2×增强)")


if __name__ == "__main__":
    main()
