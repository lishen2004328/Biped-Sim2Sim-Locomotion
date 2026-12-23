"""
07/08 双技能无缝热切换路由器（Skill Router）
复用已有训练好的两个冠军 ONNX 权重（零重训）：
  - flat   -> 07_official_asym_ppo (188D, 标准抗推 99.67% / 恶劣微凹凸 87.67%)
  - stairs -> 08_extreme_terrain_parkour ck1150 (212D 含 D435i, 高楼梯上下全程 82.22%)
支持：
  1. auto 模式依据 D435i 6×4 前向深度起伏度自动切换，并带滞回计数防高频来回跳切；
  2. 切换瞬间启用 300ms (15 步) 余弦交叉淡入混合 (Action Blending)，消除关节力矩阶跃。
"""
from __future__ import annotations

import math
import os
from typing import Dict, Optional

import numpy as np
import onnxruntime as ort

ALGO_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(ALGO_DIR))

DEFAULT_FLAT_ONNX = os.path.join(
    ROOT_DIR,
    "algorithms",
    "07_official_asym_ppo",
    "runs",
    "run_g1_asym_ppo_01",
    "checkpoints",
    "g1_asym_ppo_actor.onnx",
)
DEFAULT_STAIRS_ONNX = os.path.join(
    ROOT_DIR,
    "algorithms",
    "08_extreme_terrain_parkour",
    "runs",
    "run_parkour_asym_1500",
    "checkpoints",
    "g1_parkour_asym_ppo.onnx",
)


class _OnnxSkill:
    def __init__(self, name: str, onnx_path: str, obs_dim: int):
        if not os.path.exists(onnx_path):
            raise FileNotFoundError(f"未找到技能模型 ({name}): {onnx_path}")
        self.name = name
        self.onnx_path = onnx_path
        self.obs_dim = obs_dim
        self.sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        self.in_name = self.sess.get_inputs()[0].name
        self.out_name = self.sess.get_outputs()[0].name

    def infer(self, obs_vec: np.ndarray) -> np.ndarray:
        x = np.asarray(obs_vec[: self.obs_dim], dtype=np.float32)[None, :]
        return self.sess.run([self.out_name], {self.in_name: x})[0][0].astype(np.float32)


class DualSkillRouter:
    """07 平地抗推 ↔ 08 爬高楼梯 双技能热切换与平滑混合器。"""

    def __init__(
        self,
        flat_onnx: str = DEFAULT_FLAT_ONNX,
        stairs_onnx: str = DEFAULT_STAIRS_ONNX,
        blend_steps: int = 15,
        slope_enter_thresh: float = 0.055,
        slope_exit_thresh: float = 0.025,
        hysteresis_steps: int = 12,
    ):
        self.flat_skill = _OnnxSkill("flat", flat_onnx, obs_dim=188)
        self.stairs_skill = _OnnxSkill("stairs", stairs_onnx, obs_dim=212)
        self.blend_steps = max(1, int(blend_steps))
        self.slope_enter_thresh = float(slope_enter_thresh)
        self.slope_exit_thresh = float(slope_exit_thresh)
        self.hysteresis_steps = max(1, int(hysteresis_steps))

        self.active_skill: str = "flat"
        self.prev_skill: str = "flat"
        self.blend_counter: int = self.blend_steps
        self._confirm_counter: int = 0
        self.switch_count: int = 0

    def reset(self, initial_skill: str = "flat") -> None:
        sk = initial_skill if initial_skill in ("flat", "stairs") else "flat"
        self.active_skill = sk
        self.prev_skill = sk
        self.blend_counter = self.blend_steps
        self._confirm_counter = 0
        self.switch_count = 0

    def _estimate_terrain_roughness(self, obs_212: np.ndarray) -> float:
        scan_24 = obs_212[188:212]
        # 24D 前向高程相对平地的最大起伏与标准差共同反映是否进入台阶区
        return float(max(np.std(scan_24), 0.35 * (np.max(scan_24) - np.min(scan_24))))

    def _select_skill(self, obs_212: np.ndarray, skill_req: str) -> str:
        if skill_req in ("flat", "stairs"):
            self._confirm_counter = 0
            return skill_req
        rough = self._estimate_terrain_roughness(obs_212)
        if self.active_skill == "flat":
            if rough >= self.slope_enter_thresh:
                self._confirm_counter += 1
                if self._confirm_counter >= self.hysteresis_steps:
                    self._confirm_counter = 0
                    return "stairs"
            else:
                self._confirm_counter = 0
        else:
            if rough <= self.slope_exit_thresh:
                self._confirm_counter += 1
                if self._confirm_counter >= self.hysteresis_steps * 2:
                    self._confirm_counter = 0
                    return "flat"
            else:
                self._confirm_counter = 0
        return self.active_skill

    def _infer_by_name(self, name: str, obs_212: np.ndarray) -> np.ndarray:
        return self.stairs_skill.infer(obs_212) if name == "stairs" else self.flat_skill.infer(obs_212)

    def compute_action(self, obs_212: np.ndarray, skill_req: str = "auto") -> Dict[str, object]:
        desired = self._select_skill(obs_212, skill_req)
        if desired != self.active_skill:
            self.prev_skill = self.active_skill
            self.active_skill = desired
            self.blend_counter = 0
            self.switch_count += 1

        act_new = self._infer_by_name(self.active_skill, obs_212)
        if self.blend_counter < self.blend_steps and self.prev_skill != self.active_skill:
            act_old = self._infer_by_name(self.prev_skill, obs_212)
            phase = float(self.blend_counter + 1) / float(self.blend_steps)
            w = 0.5 * (1.0 - math.cos(math.pi * phase))  # 余弦平滑淡入
            action = ((1.0 - w) * act_old + w * act_new).astype(np.float32)
            self.blend_counter += 1
            blending = True
        else:
            w = 1.0
            action = act_new
            blending = False

        return {
            "action": action,
            "skill": self.active_skill,
            "blend_weight": round(w, 3),
            "blending": blending,
            "roughness": round(self._estimate_terrain_roughness(obs_212), 4),
            "switch_count": self.switch_count,
        }
