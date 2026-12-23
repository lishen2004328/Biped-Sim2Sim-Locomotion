"""
线程安全的异步慢频大脑指令总线（Async Command Bus）
模拟开源 Skydive / Freefall / PyRUA-Lean 等大模型视觉 Agent 的真实异步延迟特性：
  - 物理与小脑按 50Hz 独立运转（绝不因大脑推理而暂停 Wall-Clock 仿真时钟）；
  - 大脑下发的指令附带目标生效时间 `deliver_at`（模拟 100~500ms 网络/VLM 推理延迟）；
  - 内置心跳看门狗（Watchdog）：一旦大脑长时间卡顿超时，自动平滑退回安全直行指令 [safe_vx, 0, 0]。
"""
from __future__ import annotations

import collections
import dataclasses
import threading
import time
from typing import Deque, Dict, List, Optional


@dataclasses.dataclass
class BrainCommand:
    vx: float = 0.65
    vy: float = 0.0
    wz: float = 0.0
    skill: str = "auto"          # "auto" | "flat" | "stairs"
    source: str = "default"      # "cv_brain" | "web_ui" | "external_rua" | "watchdog"
    reason: str = ""
    sent_at: float = 0.0
    deliver_at: float = 0.0


class AsyncCommandBus:
    """带延迟注入、速率限幅与看门狗兜底的异步指令队列。"""

    def __init__(
        self,
        latency_sec: float = 0.15,
        watchdog_timeout_sec: float = 0.45,
        safe_vx: float = 0.58,
        enable_watchdog: bool = True,
        max_wz: float = 0.45,
        max_vy: float = 0.15,
        smooth_alpha: float = 0.25,
    ):
        self._lock = threading.Lock()
        self.latency_sec = float(max(0.0, latency_sec))
        self.watchdog_timeout_sec = float(max(0.1, watchdog_timeout_sec))
        self.safe_vx = float(safe_vx)
        self.enable_watchdog = bool(enable_watchdog)
        self.max_wz = float(max_wz)
        self.max_vy = float(max_vy)
        self.smooth_alpha = float(smooth_alpha)

        self._queue: Deque[BrainCommand] = collections.deque()
        self._active = BrainCommand(vx=safe_vx, vy=0.0, wz=0.0, skill="auto", source="init")
        self._last_cmd_time: float = -1e9
        self._last_cmd_wall: float = 0.0
        self._filtered_vx = float(safe_vx)
        self._filtered_vy = 0.0
        self._filtered_wz = 0.0
        self.watchdog_triggers = 0
        self.history: Deque[Dict[str, object]] = collections.deque(maxlen=40)

    def reset(self, sim_time: float = 0.0, init_vx: Optional[float] = None) -> None:
        with self._lock:
            vx = self.safe_vx if init_vx is None else float(init_vx)
            self._queue.clear()
            self._active = BrainCommand(vx=vx, vy=0.0, wz=0.0, skill="auto", source="reset", sent_at=sim_time, deliver_at=sim_time)
            self._last_cmd_time = sim_time
            self._last_cmd_wall = time.time()
            self._filtered_vx = vx
            self._filtered_vy = 0.0
            self._filtered_wz = 0.0
            self.watchdog_triggers = 0
            self.history.clear()

    def set_latency_ms(self, latency_ms: float) -> None:
        with self._lock:
            self.latency_sec = max(0.0, min(1.0, float(latency_ms) / 1000.0))

    def publish(
        self,
        sim_time: float,
        vx: float,
        vy: float = 0.0,
        wz: float = 0.0,
        skill: str = "auto",
        source: str = "external_rua",
        reason: str = "",
        override_latency_sec: Optional[float] = None,
    ) -> BrainCommand:
        lat = self.latency_sec if override_latency_sec is None else max(0.0, float(override_latency_sec))
        cmd = BrainCommand(
            vx=float(max(0.30, min(0.90, vx))),
            vy=float(max(-self.max_vy, min(self.max_vy, vy))),
            wz=float(max(-self.max_wz, min(self.max_wz, wz))),
            skill=skill if skill in ("auto", "flat", "stairs") else "auto",
            source=source,
            reason=reason,
            sent_at=float(sim_time),
            deliver_at=float(sim_time) + lat,
        )
        with self._lock:
            self._queue.append(cmd)
            self._last_cmd_wall = time.time()
            self.history.appendleft(
                {
                    "t_sent": round(cmd.sent_at, 2),
                    "t_due": round(cmd.deliver_at, 2),
                    "vx": round(cmd.vx, 2),
                    "vy": round(cmd.vy, 2),
                    "wz": round(cmd.wz, 2),
                    "skill": cmd.skill,
                    "source": cmd.source,
                    "reason": cmd.reason,
                }
            )
        return cmd

    def poll(self, sim_time: float) -> Dict[str, object]:
        """在 50Hz 小脑控制周期内非阻塞取指令（严格遵循 Wall-Clock 到期交付）。"""
        with self._lock:
            while self._queue and self._queue[0].deliver_at <= sim_time + 1e-6:
                self._active = self._queue.popleft()
                self._last_cmd_time = sim_time

            stale_sec = sim_time - self._last_cmd_time
            is_stale = self.enable_watchdog and (stale_sec > self.watchdog_timeout_sec)
            if is_stale:
                target_vx = self.safe_vx
                target_vy = 0.0
                target_wz = 0.0
                active_source = "watchdog"
                self.watchdog_triggers += 1
            else:
                target_vx = self._active.vx
                target_vy = self._active.vy
                target_wz = self._active.wz
                active_source = self._active.source

            # 一阶平滑防止慢频大脑阶跃指令冲击双足角动量
            a = self.smooth_alpha
            self._filtered_vx = (1.0 - a) * self._filtered_vx + a * target_vx
            self._filtered_vy = (1.0 - a) * self._filtered_vy + a * target_vy
            self._filtered_wz = (1.0 - a) * self._filtered_wz + a * target_wz

            return {
                "vx": self._filtered_vx,
                "vy": self._filtered_vy,
                "wz": self._filtered_wz,
                "skill_req": self._active.skill,
                "source": active_source,
                "stale_sec": round(max(0.0, stale_sec), 3),
                "is_stale": is_stale,
                "reason": self._active.reason,
                "queue_len": len(self._queue),
            }

    def recent_history(self, limit: int = 10) -> List[Dict[str, object]]:
        with self._lock:
            return list(self.history)[:limit]
