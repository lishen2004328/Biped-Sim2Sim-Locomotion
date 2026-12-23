"""
C++17 实时安全保护环 (libsafety_guard.so) Python ctypes 封装
提供与 C++ 零堆分配核心一致的 4 重实机安全拦截：
  1. 姿态倾角 > tilt_estop_deg 急停纯阻尼卸力
  2. 关节非对称软限位裁剪
  3. 单步指令斜坡速率限幅
  4. 亚步 PD 力矩包络安全饱和 + NaN 哨兵
"""
from __future__ import annotations

import ctypes
import os
from typing import Dict, Tuple

import numpy as np

FLAG_NONE = 0
FLAG_NAN_SANITIZED = 1 << 0
FLAG_ESTOP_ACTIVE = 1 << 1
FLAG_SOFT_LIMIT_CLAMPED = 1 << 2
FLAG_RATE_LIMITED = 1 << 3
FLAG_TORQUE_CLAMPED = 1 << 4


def _load_lib() -> ctypes.CDLL:
    so_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libsafety_guard.so")
    if not os.path.exists(so_path):
        raise FileNotFoundError(
            f"未找到编译后的 C++ 安全保护库: {so_path}，请先运行 bash build.sh"
        )
    lib = ctypes.CDLL(so_path)

    c_double_p = ctypes.POINTER(ctypes.c_double)
    c_int_p = ctypes.POINTER(ctypes.c_int)
    c_u64_p = ctypes.POINTER(ctypes.c_uint64)

    lib.bsg_create_g1_default.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
    ]
    lib.bsg_create_g1_default.restype = ctypes.c_void_p

    lib.bsg_destroy.argtypes = [ctypes.c_void_p]
    lib.bsg_destroy.restype = None

    lib.bsg_reset.argtypes = [ctypes.c_void_p]
    lib.bsg_reset.restype = None

    lib.bsg_set_pd_gains.argtypes = [ctypes.c_void_p, c_double_p, c_double_p]
    lib.bsg_set_pd_gains.restype = None

    lib.bsg_filter_step.argtypes = [
        ctypes.c_void_p,
        c_double_p,
        c_double_p,
        c_double_p,
        c_double_p,
        c_double_p,
        c_double_p,
        c_double_p,
        c_int_p,
    ]
    lib.bsg_filter_step.restype = ctypes.c_uint32

    lib.bsg_filter_substep_torques.argtypes = [
        ctypes.c_void_p,
        c_double_p,
        c_double_p,
        c_double_p,
        ctypes.c_int,
        c_double_p,
    ]
    lib.bsg_filter_substep_torques.restype = ctypes.c_int

    lib.bsg_get_stats.argtypes = [
        ctypes.c_void_p,
        c_u64_p,
        c_u64_p,
        c_u64_p,
        c_u64_p,
        c_u64_p,
        c_u64_p,
    ]
    lib.bsg_get_stats.restype = None
    return lib


_LIB: ctypes.CDLL | None = None


class CppSafetyGuard:
    """Unitree G1 12-DoF C++17 实时安全保护环包装器。"""

    def __init__(
        self,
        action_scale: float = 0.25,
        max_delta_q_per_step: float = 0.45,
        tilt_estop_deg: float = 55.0,
        torque_safety_ratio: float = 0.96,
        latch_estop: bool = True,
    ):
        global _LIB
        if _LIB is None:
            _LIB = _load_lib()
        self._lib = _LIB
        self._handle = self._lib.bsg_create_g1_default(
            float(action_scale),
            float(max_delta_q_per_step),
            float(tilt_estop_deg),
            float(torque_safety_ratio),
            1 if latch_estop else 0,
        )
        if not self._handle:
            raise RuntimeError("bsg_create_g1_default 创建 C++ SafetyGuard 失败")

        # 预分配固定缓冲区，避免每步 Python/ctypes 堆分配
        self._safe_action = np.zeros(12, dtype=np.float64)
        self._safe_q_des = np.zeros(12, dtype=np.float64)
        self._tau_out = np.zeros(12, dtype=np.float64)
        self._tilt_rad = ctypes.c_double(0.0)
        self._estop_active = ctypes.c_int(0)

    def __del__(self):
        if getattr(self, "_handle", None) and getattr(self, "_lib", None):
            self._lib.bsg_destroy(self._handle)
            self._handle = None

    def reset(self) -> None:
        self._lib.bsg_reset(self._handle)

    def set_pd_gains(self, kp_12: np.ndarray, kd_12: np.ndarray) -> None:
        kp = np.ascontiguousarray(kp_12, dtype=np.float64)
        kd = np.ascontiguousarray(kd_12, dtype=np.float64)
        self._lib.bsg_set_pd_gains(
            self._handle,
            kp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            kd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )

    def filter_control_step(
        self,
        raw_action_12: np.ndarray,
        q_12: np.ndarray,
        dq_12: np.ndarray,
        proj_gravity_3: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, int, float, bool]:
        act = np.ascontiguousarray(raw_action_12, dtype=np.float64)
        q = np.ascontiguousarray(q_12, dtype=np.float64)
        dq = np.ascontiguousarray(dq_12, dtype=np.float64)
        grav = np.ascontiguousarray(proj_gravity_3, dtype=np.float64)

        flags = int(
            self._lib.bsg_filter_step(
                self._handle,
                act.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                q.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                dq.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                grav.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                self._safe_action.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                self._safe_q_des.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.byref(self._tilt_rad),
                ctypes.byref(self._estop_active),
            )
        )
        return (
            self._safe_action.copy(),
            self._safe_q_des.copy(),
            flags,
            float(self._tilt_rad.value),
            bool(self._estop_active.value),
        )

    def filter_substep_torques(
        self,
        safe_q_des_12: np.ndarray,
        q_12: np.ndarray,
        dq_12: np.ndarray,
        estop_active: bool = False,
    ) -> Tuple[np.ndarray, bool]:
        q_des = np.ascontiguousarray(safe_q_des_12, dtype=np.float64)
        q = np.ascontiguousarray(q_12, dtype=np.float64)
        dq = np.ascontiguousarray(dq_12, dtype=np.float64)
        clamped = int(
            self._lib.bsg_filter_substep_torques(
                self._handle,
                q_des.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                q.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                dq.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                1 if estop_active else 0,
                self._tau_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
        )
        return self._tau_out.copy(), bool(clamped)

    def get_stats(self) -> Dict[str, int]:
        total = ctypes.c_uint64(0)
        estop = ctypes.c_uint64(0)
        soft = ctypes.c_uint64(0)
        rate = ctypes.c_uint64(0)
        torque = ctypes.c_uint64(0)
        nan_cnt = ctypes.c_uint64(0)
        self._lib.bsg_get_stats(
            self._handle,
            ctypes.byref(total),
            ctypes.byref(estop),
            ctypes.byref(soft),
            ctypes.byref(rate),
            ctypes.byref(torque),
            ctypes.byref(nan_cnt),
        )
        return {
            "total_steps": int(total.value),
            "estop_steps": int(estop.value),
            "soft_limit_events": int(soft.value),
            "rate_limit_events": int(rate.value),
            "torque_clamp_events": int(torque.value),
            "nan_sanitize_events": int(nan_cnt.value),
        }
