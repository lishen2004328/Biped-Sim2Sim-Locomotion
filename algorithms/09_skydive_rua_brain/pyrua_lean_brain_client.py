"""
路线 B：基于 DAGroup-PKU/PyRUA-Lean 官方包 (pyrualean) 范式的 Lean 机器人视觉代码大脑
核心理念（"Fewer Tokens, Better Action"）：
  - 将 8091 实时 MuJoCo 双足考场包装为标准 `robo` 控制对象（仅暴露安全白名单方法）；
  - 多模态视觉大模型看实时双视角图像后，直接输出极短的 Python 控制代码（如 `robo.set_velocity(0.64, -0.25); robo.switch_skill("stairs")`）；
  - 通过 AST 白名单安全校验后调用 `robo.*`（严禁执行任意系统代码），实时统计 Token 消耗与 Wall-Clock 延迟！
"""
from __future__ import annotations

import argparse
import ast
import base64
import json
import os
import re
import time
import urllib.request
from typing import Dict, List

import pyrualean  # 确认官方 DAGroup-PKU/PyRUA-Lean 已真实安装
from openai import OpenAI

ALGO_DIR = os.path.dirname(os.path.abspath(__file__))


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


class BipedG1Robo:
    """PyRUA-Lean 风格的安全机器人接口封装（供视觉大模型写极简 Python 调用）。"""

    def __init__(self, server_url: str):
        self.server_url = server_url.rstrip("/")
        self._pending: Dict[str, object] = {"vx": 0.62, "vy": 0.0, "wz": 0.0, "skill": "auto", "reason": "pyrua_lean"}
        self.calls: List[str] = []

    def observe(self) -> tuple[dict, bytes]:
        state = json.loads(_http_get(f"{self.server_url}/api/state").decode("utf-8"))
        jpg = _http_get(f"{self.server_url}/api/frame.jpg")
        return state, jpg

    def set_velocity(self, vx: float, wz: float = 0.0) -> None:
        self._pending["vx"] = float(max(0.45, min(0.80, vx)))
        self._pending["wz"] = float(max(-0.38, min(0.38, wz)))
        self.calls.append(f"set_velocity({self._pending['vx']:.2f}, {self._pending['wz']:+.2f})")

    def switch_skill(self, skill: str) -> None:
        if skill in ("auto", "flat", "stairs"):
            self._pending["skill"] = skill
            self.calls.append(f"switch_skill({skill!r})")

    def note(self, text: str) -> None:
        self._pending["reason"] = str(text)[:40]

    def flush(self) -> dict:
        payload = {**self._pending, "source": "pyrua_lean"}
        res = _http_post_json(f"{self.server_url}/api/brain_cmd", payload)
        self.calls.clear()
        return res


_ALLOWED_METHODS = {"set_velocity", "switch_skill", "note"}


def safe_exec_robo_code(code: str, robo: BipedG1Robo) -> List[str]:
    """用 AST 白名单严格限制只允许执行 `robo.set_velocity(...)` / `robo.switch_skill(...)` / `robo.note(...)`。"""
    cleaned = re.sub(r"^```(?:python)?|```$", "", code.strip(), flags=re.M).strip()
    tree = ast.parse(cleaned, mode="exec")
    executed: List[str] = []
    for node in tree.body:
        if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
            raise ValueError(f"拒绝非白名单语句: {ast.dump(node)}")
        call = node.value
        if (
            not isinstance(call.func, ast.Attribute)
            or not isinstance(call.func.value, ast.Name)
            or call.func.value.id != "robo"
            or call.func.attr not in _ALLOWED_METHODS
        ):
            raise ValueError(f"拒绝非白名单调用: {ast.unparse(call)}")
        args = [ast.literal_eval(a) for a in call.args]
        kwargs = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords if kw.arg}
        getattr(robo, call.func.attr)(*args, **kwargs)
        executed.append(ast.unparse(call))
    return executed


SYSTEM_PROMPT = """你是基于 PyRUA-Lean 范式控制双足人形机器人 Unitree G1 的顶层视觉大脑。
只输出调用 `robo` 对象的极简 Python 代码（禁止 import、禁止赋值、禁止解释、最多 3 行）：
可用 API：
- robo.set_velocity(vx, wz)   # vx∈[0.45, 0.80], wz∈[-0.38, 0.38]；右半俯视图桥面偏左/偏右悬崖时给负 wz 左拐回中，反之正 wz
- robo.switch_skill("flat" | "stairs" | "auto")  # 即将/正在上下台阶用 "stairs"，平直大台用 "flat"
- robo.note("简短原因")
"""


def main():
    p = argparse.ArgumentParser(description="PyRUA-Lean 范式视觉代码大脑驱动 8091 双足大小脑")
    p.add_argument("--base_url", type=str, default="")
    p.add_argument("--api_key", type=str, default="")
    p.add_argument("--model", type=str, default="")
    p.add_argument("--server_url", type=str, default="")
    p.add_argument("--interval", type=float, default=0.0)
    p.add_argument("--max_steps", type=int, default=0)
    args = p.parse_args()

    _load_env_file(os.path.join(ALGO_DIR, ".env.local"))
    base_url = (args.base_url or os.environ.get("RUA_BASE_URL", "")).rstrip("/")
    api_key = args.api_key or os.environ.get("RUA_API_KEY", "") or os.environ.get("OPENAI_API_KEY", "")
    model = args.model or os.environ.get("RUA_MODEL", "")
    server_url = (args.server_url or os.environ.get("RUA_SERVER_URL", "http://127.0.0.1:8091")).rstrip("/")
    interval = float(args.interval or os.environ.get("RUA_DECIDE_INTERVAL_SEC", "1.0"))

    if not base_url or not model:
        raise SystemExit("缺少 RUA_BASE_URL 或 RUA_MODEL！请先在 algorithms/09_skydive_rua_brain/.env.local 填入配置。")

    client = OpenAI(base_url=base_url, api_key=api_key or "EMPTY")
    robo = BipedG1Robo(server_url)
    print("=" * 80)
    print(f"[PyRUA-Lean v{getattr(pyrualean, '__version__', 'installed')} 视觉代码大脑启动] model={model} | target={server_url}")
    print("=" * 80)

    _http_post_json(f"{server_url}/api/config", {"cv_brain_enabled": False})

    step = 0
    while args.max_steps <= 0 or step < args.max_steps:
        t0 = time.time()
        try:
            state, jpg = robo.observe()
            b64 = base64.b64encode(jpg).decode("ascii")
            user_text = (
                f"t={state.get('sim_time')}s x={state.get('x')}m y={state.get('y')}m "
                f"yaw={state.get('yaw_deg')}deg skill={state.get('skill')} rough={state.get('roughness')}"
            )
            resp = client.chat.completions.create(
                model=model,
                temperature=0.1,
                max_tokens=90,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                            {"type": "text", "text": user_text},
                        ],
                    },
                ],
            )
            code = (resp.choices[0].message.content or "").strip()
            executed = safe_exec_robo_code(code, robo)
            res = robo.flush()
            wall_ms = (time.time() - t0) * 1000.0
            usage = resp.usage
            tok_str = f"({usage.prompt_tokens},{usage.completion_tokens})" if usage else "(-,-)"
            print(f"[PyRUA-Lean #{step:03d}] wall={wall_ms:6.0f}ms tok={tok_str} | exec={executed} | ok={res.get('ok')}")
        except Exception as exc:
            print(f"[PyRUA-Lean #{step:03d} WARN] {exc}")
        step += 1
        sleep_s = max(0.05, interval - (time.time() - t0))
        if args.max_steps <= 0 or step < args.max_steps:
            time.sleep(sleep_s)


if __name__ == "__main__":
    main()
