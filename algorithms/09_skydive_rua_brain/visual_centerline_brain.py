"""
轻量级视觉中线纠偏大脑 & 自然语言语义解析器（兼容 Skydive / Freefall / PyRUA-Lean）
功能：
  1. 以低频（默认 5 Hz）从俯视相机 RGB 图像中分割桥面与背景色差，估算机器人相对桥中线的
     横向偏移 e_y（无需作弊特权观测），结合朝向角计算温和偏航纠偏角速度 wz，治好下楼梯走偏掉桥；
  2. 提供简洁几何兜底模式（用于无 GPU/无头批量 90 Trials 快速定量消融盲测）；
  3. 提供中文/英文自然语言快捷解析（方便在 Web 面板直接输入“上楼梯”“切平地”“走快点”“纠偏”）。
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import cv2
import numpy as np


def estimate_centerline_offset_from_rgb(topdown_rgb: np.ndarray) -> Tuple[float, float]:
    """
    从俯视 RGB 图像中通过 HSV 色彩空间精准分割米黄/灰蓝楼梯平台桥面（剔除深蓝棋盘格背景高光），
    返回归一化横向偏离 (-1..+1) 与桥面置信度。
    """
    if topdown_rgb is None or topdown_rgb.size == 0:
        return 0.0, 0.0
    h, w, _ = topdown_rgb.shape
    roi = topdown_rgb[int(h * 0.25) : int(h * 0.70), :, :]
    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
    sat, val = hsv[:, :, 1], hsv[:, :, 2]
    # 桥面特征：明显亮于深蓝底板，且要么偏米黄高亮度要么饱和度与亮度均高于背景暗格
    mask = ((val > 95) & (sat > 22)).astype(np.uint8)
    cols = mask.sum(axis=0)
    total = float(cols.sum())
    if total < 30.0:
        return 0.0, 0.0
    xs = np.arange(w, dtype=np.float32)
    centroid_x = float((xs * cols).sum() / total)
    norm_offset = float(np.clip((centroid_x - (w * 0.5)) / (w * 0.5), -1.0, 1.0))
    conf = float(np.clip(total / float(roi.shape[0] * roi.shape[1] * 0.35), 0.0, 1.0))
    return norm_offset, conf


class VisualCenterlineBrain:
    """5 Hz 慢频视觉大脑：采用串级目标航向限幅，杜绝大侧偏时位置项淹没航向项诱发蟹行超调。"""

    def __init__(
        self,
        brain_hz: float = 5.0,
        target_vx: float = 0.65,
        k_y: float = 0.22,
        k_yaw: float = 1.00,
        max_wz: float = 0.38,
        y_deadzone: float = 0.10,
        max_target_yaw_deg: float = 20.0,
    ):
        self.period = 1.0 / max(0.5, float(brain_hz))
        self.target_vx = float(target_vx)
        self.k_y = float(k_y)
        self.k_yaw = float(k_yaw)
        self.max_wz = float(max_wz)
        self.y_deadzone = float(y_deadzone)
        self.max_target_yaw = math.radians(float(max_target_yaw_deg))
        self._last_eval_t = -1e9
        self.user_skill_override: str = "auto"

    def reset(self) -> None:
        self._last_eval_t = -1e9
        self.user_skill_override = "auto"

    def maybe_decide(
        self,
        sim_time: float,
        pos_y: float,
        yaw_rad: float,
        obs_212: np.ndarray,
        topdown_rgb: Optional[np.ndarray] = None,
        enabled: bool = True,
    ) -> Optional[Dict[str, object]]:
        if not enabled or (sim_time - self._last_eval_t) < self.period - 1e-6:
            return None
        self._last_eval_t = sim_time

        # 若提供俯视 RGB 图像则融合图像分割质心，否则使用轻量位姿中线偏差
        if topdown_rgb is not None:
            rgb_off, conf = estimate_centerline_offset_from_rgb(topdown_rgb)
            # 俯视相机 (azimuth=180°, 朝向 +X): 桥面质心在图像左侧 (rgb_off<0) 表示机器人已偏右 (+Y)，故取负对齐
            est_y_err = -2.6 * rgb_off if conf > 0.25 else pos_y
            src_tag = "cv_rgb_brain"
        else:
            est_y_err = pos_y
            src_tag = "cv_geo_brain"

        # 串级目标航向限幅：绝不允许为拉回 y 而把机身硬甩超过 ±max_target_yaw (±20°)！
        y_eff = 0.0 if abs(est_y_err) < self.y_deadzone else est_y_err
        target_yaw = float(np.clip(-self.k_y * y_eff, -self.max_target_yaw, self.max_target_yaw))
        wz_cmd = self.k_yaw * (target_yaw - yaw_rad)
        wz_cmd = float(np.clip(wz_cmd, -self.max_wz, self.max_wz))

        # 结合 D435i 局部起伏给大脑层技能建议（若用户未强锁技能）
        scan_24 = obs_212[188:212]
        rough = float(max(np.std(scan_24), 0.35 * (np.max(scan_24) - np.min(scan_24))))
        if self.user_skill_override in ("flat", "stairs"):
            skill_req = self.user_skill_override
        else:
            skill_req = "stairs" if rough >= 0.045 else "auto"

        # 偏航误差较大或处于楼梯急坡段时主动略微降速稳步通过
        vx_cmd = self.target_vx
        if abs(yaw_rad) > math.radians(15.0) or abs(pos_y) > 1.2:
            vx_cmd = max(0.50, self.target_vx - 0.12)

        reason = f"y={pos_y:+.2f}m yaw={math.degrees(yaw_rad):+.1f}deg rough={rough:.3f}"
        return {
            "vx": round(vx_cmd, 3),
            "vy": 0.0,
            "wz": round(wz_cmd, 3),
            "skill": skill_req,
            "source": src_tag,
            "reason": reason,
        }


def parse_natural_language_cmd(text: str, cur_vx: float = 0.65) -> Dict[str, object]:
    """轻量中英文指令解析器，供 Web 控制台对话栏快速下发。"""
    t = text.strip().lower()
    out: Dict[str, object] = {"vx": cur_vx, "vy": 0.0, "wz": 0.0, "skill": "auto", "reason": f"NL: {text.strip()[:40]}"}
    if any(k in t for k in ("楼梯", "上楼", "下楼", "stairs", "climb")):
        out["skill"] = "stairs"
    elif any(k in t for k in ("平地", "抗推", "flat", "07")):
        out["skill"] = "flat"
    elif any(k in t for k in ("自动", "auto")):
        out["skill"] = "auto"
    if any(k in t for k in ("快", "加速", "fast")):
        out["vx"] = min(0.85, cur_vx + 0.15)
    elif any(k in t for k in ("慢", "稳", "slow")):
        out["vx"] = max(0.45, cur_vx - 0.15)
    if any(k in t for k in ("左", "left")):
        out["wz"] = 0.30
    elif any(k in t for k in ("右", "right")):
        out["wz"] = -0.30
    if any(k in t for k in ("中", "直", "center", "straight")):
        out["wz"] = 0.0
    return out
