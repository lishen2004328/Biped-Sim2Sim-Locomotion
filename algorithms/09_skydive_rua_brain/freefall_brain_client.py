"""
路线 A：真正调用 walidboulanouar/freefall 官方多模态流式引擎 (OpenAICompatibleProvider)
将 Freefall 的实时视觉推理能力与 09_skydive_rua_brain (8091 实时流 + 50Hz 小脑 + 400Hz C++ 护盾) 完整对接。

运行前请在 algorithms/09_skydive_rua_brain/.env.local 中填入 RUA_BASE_URL / RUA_API_KEY / RUA_MODEL。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
import urllib.request
from typing import Dict

ALGO_DIR = os.path.dirname(os.path.abspath(__file__))
FREEFALL_SRC = os.environ.get("FREEFALL_SRC", "/root/rua_apps/freefall/src")
if FREEFALL_SRC not in sys.path and os.path.isdir(FREEFALL_SRC):
    sys.path.insert(0, FREEFALL_SRC)

from freefall.providers.openai_compatible import OpenAICompatibleProvider  # noqa: E402
from freefall.types import Frame, Message  # noqa: E402


def _load_env_file(path: str) -> None:
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if k and v and not os.environ.get(k):
                os.environ[k] = v


def _http_get(url: str, timeout: float = 5.0) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read()


def _http_post_json(url: str, data: dict, timeout: float = 5.0) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(data).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


SYSTEM_PROMPT = """你是一个运行在双足人形机器人 Unitree G1 顶层的 Skydive/Freefall 实时视觉大脑（慢频 0.5~2Hz）。
你会看到一张左右拼接的实时图像：
- 左半图：第三人称跟随视角（右上角有 D435i 6x4 前向深度热图）
- 右半图：俯视视角（黄色竖线为桥面中线，浅色区域是楼梯/平台，深蓝棋盘格是桥外悬崖）

底层有 50Hz RL 平衡小脑（07-FLAT 平地抗推，08-STAIRS 上下高楼梯）和 400Hz C++17 安全护盾兜底。
你的任务是根据图像和当前状态，只输出一行合法 JSON（不要解释、不要 markdown 代码块）：
{"vx": 0.55~0.78, "wz": -0.35~0.35, "skill": "auto|flat|stairs", "reason": "不超过15字原因"}

规则：
1. 若右半俯视图中机器人偏右（深蓝悬崖出现在右侧/黄色桥面偏左），输出负 wz（如 -0.25~-0.35）向左回中；偏左则输出正 wz。
2. 居中稳行时 wz 取 0.0。
3. 看到前方即将上下台阶选 "stairs"，平直大平台选 "flat"，不确定选 "auto"。
"""


def _parse_json_cmd(text: str) -> Dict[str, object]:
    m = re.search(r"\{[^{}]*\}", text, re.S)
    if not m:
        raise ValueError(f"模型未返回合法 JSON: {text[:120]}")
    d = json.loads(m.group(0))
    return {
        "vx": float(max(0.45, min(0.80, float(d.get("vx", 0.62))))),
        "vy": 0.0,
        "wz": float(max(-0.38, min(0.38, float(d.get("wz", 0.0))))),
        "skill": d.get("skill", "auto") if d.get("skill") in ("auto", "flat", "stairs") else "auto",
        "reason": str(d.get("reason", "freefall_vlm"))[:40],
        "source": "freefall_vlm",
    }


async def run_loop(args):
    _load_env_file(os.path.join(ALGO_DIR, ".env.local"))
    base_url = (args.base_url or os.environ.get("RUA_BASE_URL", "")).rstrip("/")
    api_key = args.api_key or os.environ.get("RUA_API_KEY", "") or os.environ.get("OPENAI_COMPATIBLE_API_KEY", "")
    model = args.model or os.environ.get("RUA_MODEL", "")
    server_url = (args.server_url or os.environ.get("RUA_SERVER_URL", "http://127.0.0.1:8091")).rstrip("/")
    interval = float(args.interval or os.environ.get("RUA_DECIDE_INTERVAL_SEC", "1.0"))

    if not base_url or not model:
        raise SystemExit("缺少 RUA_BASE_URL 或 RUA_MODEL！请先在 algorithms/09_skydive_rua_brain/.env.local 填入配置。")

    # 真正实例化 walidboulanouar/freefall 官方 Provider
    provider = OpenAICompatibleProvider(model=model, api_key=api_key, base_url=base_url, vendor="openai-compatible")
    print("=" * 80)
    print(f"[Freefall 真实视觉大脑已启动] model={model} | base_url={base_url} | target={server_url}")
    print("=" * 80)

    # 接管 8091 视觉纠偏（关闭本地 OpenCV 替代脑，完全交由 Freefall 大模型驱动！）
    _http_post_json(f"{server_url}/api/config", {"cv_brain_enabled": False})

    step = 0
    while args.max_steps <= 0 or step < args.max_steps:
        t0 = time.time()
        try:
            state = json.loads(_http_get(f"{server_url}/api/state").decode("utf-8"))
            jpg = _http_get(f"{server_url}/api/frame.jpg")
            frame = Frame(jpeg=jpg, width=960, height=360, t=float(state.get("sim_time", 0.0)))
            user_text = (
                f"当前遥测: t={state.get('sim_time')}s, x={state.get('x')}m, y={state.get('y')}m, "
                f"yaw={state.get('yaw_deg')}deg, skill={state.get('skill')}, rough={state.get('roughness')}"
            )
            chunks = []
            async for delta in provider.stream(
                [Message(role="system", content=SYSTEM_PROMPT), Message(role="user", content=user_text)],
                images=[frame],
                max_tokens=120,
            ):
                chunks.append(delta)
            reply = "".join(chunks).strip()
            cmd = _parse_json_cmd(reply)
            # 实测推理延迟直接汇报（Wall-Clock 真实耗时）
            wall_ms = (time.time() - t0) * 1000.0
            ttft_ms = (getattr(provider.timing, "first_token_ms", None) or 0.0)
            in_tok = getattr(provider.timing, "input_tokens", None)
            out_tok = getattr(provider.timing, "output_tokens", None)
            res = _http_post_json(f"{server_url}/api/brain_cmd", cmd)
            print(
                f"[Freefall #{step:03d}] wall={wall_ms:6.0f}ms ttft={ttft_ms:5.0f}ms tok=({in_tok},{out_tok}) "
                f"-> vx={cmd['vx']:.2f} wz={cmd['wz']:+.2f} skill={cmd['skill']:6s} | {cmd['reason']} | ok={res.get('ok')}"
            )
        except Exception as exc:
            print(f"[Freefall #{step:03d} WARN] {exc}")
        step += 1
        sleep_s = max(0.05, interval - (time.time() - t0))
        if args.max_steps <= 0 or step < args.max_steps:
            await asyncio.sleep(sleep_s)


def main():
    p = argparse.ArgumentParser(description="Freefall 官方 Provider 驱动 8091 双足大小脑")
    p.add_argument("--base_url", type=str, default="")
    p.add_argument("--api_key", type=str, default="")
    p.add_argument("--model", type=str, default="")
    p.add_argument("--server_url", type=str, default="")
    p.add_argument("--interval", type=float, default=0.0)
    p.add_argument("--max_steps", type=int, default=0, help="0 表示持续运行")
    args = p.parse_args()
    asyncio.run(run_loop(args))


if __name__ == "__main__":
    main()
