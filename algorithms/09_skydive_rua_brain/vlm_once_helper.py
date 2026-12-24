"""由 biped 渲染进程按单步调用（运行于隔离 conda 环境 rua），确保真实调用 Freefall 与 PyRUA-Lean 官方代码且零污染 biped 环境。"""
import asyncio
import base64
import json
import os
import sys
import time

ALGO_DIR = os.path.dirname(os.path.abspath(__file__))
FREEFALL_SRC = os.environ.get("FREEFALL_SRC", "/root/rua_apps/freefall/src")
for p in (ALGO_DIR, FREEFALL_SRC):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

from freefall.providers.openai_compatible import OpenAICompatibleProvider  # noqa: E402
from freefall.types import Frame, Message  # noqa: E402
from freefall_brain_client import SYSTEM_PROMPT as FF_PROMPT, _load_env_file, _parse_json_cmd  # noqa: E402
from openai import OpenAI  # noqa: E402
from pyrua_lean_brain_client import BipedG1Robo, SYSTEM_PROMPT as PYRUA_PROMPT, safe_exec_robo_code  # noqa: E402


async def _run_ff(base_url: str, api_key: str, model: str, jpg: bytes, user_text: str):
    provider = OpenAICompatibleProvider(model=model, api_key=api_key, base_url=base_url, vendor="openai-compatible")
    t0 = time.monotonic()
    chunks = []
    async for delta in provider.stream(
        [Message(role="system", content=FF_PROMPT), Message(role="user", content=user_text)],
        images=[Frame(jpeg=jpg, width=960, height=360, t=0.0)],
        max_tokens=110,
    ):
        chunks.append(delta)
    wall_ms = (time.monotonic() - t0) * 1000.0
    raw = "".join(chunks).strip()
    cmd = _parse_json_cmd(raw)
    in_t = getattr(provider.timing, "input_tokens", None) or 0
    out_t = getattr(provider.timing, "output_tokens", None) or 0
    return {"cmd": cmd, "wall_ms": wall_ms, "in_tok": int(in_t), "out_tok": int(out_t), "hud": f"vx={cmd['vx']:.2f} wz={cmd['wz']:+.2f} sk={cmd['skill']}"}


def _run_pyrua(base_url: str, api_key: str, model: str, jpg: bytes, user_text: str):
    client = OpenAI(base_url=base_url, api_key=api_key)
    robo = BipedG1Robo("http://127.0.0.1:8091")
    b64 = base64.b64encode(jpg).decode("ascii")
    t0 = time.monotonic()
    resp = client.chat.completions.create(
        model=model,
        temperature=0.1,
        max_tokens=80,
        messages=[
            {"role": "system", "content": PYRUA_PROMPT},
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}, {"type": "text", "text": user_text}]},
        ],
    )
    wall_ms = (time.monotonic() - t0) * 1000.0
    code = (resp.choices[0].message.content or "").strip()
    executed = safe_exec_robo_code(code, robo)
    in_t = resp.usage.prompt_tokens if resp.usage else 0
    out_t = resp.usage.completion_tokens if resp.usage else 0
    return {"cmd": dict(robo._pending), "wall_ms": wall_ms, "in_tok": int(in_t), "out_tok": int(out_t), "hud": " ; ".join(executed)[:48]}


def main():
    _load_env_file(os.path.join(ALGO_DIR, ".env.local"))
    mode = sys.argv[1]
    jpg_path = sys.argv[2]
    user_text = sys.argv[3]
    with open(jpg_path, "rb") as f:
        jpg = f.read()
    base_url = os.environ["RUA_BASE_URL"].rstrip("/")
    api_key = os.environ["RUA_API_KEY"]
    model = os.environ.get("RUA_MODEL", "qwen3-vl-plus")
    out = asyncio.run(_run_ff(base_url, api_key, model, jpg, user_text)) if mode == "freefall" else _run_pyrua(base_url, api_key, model, jpg, user_text)
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
