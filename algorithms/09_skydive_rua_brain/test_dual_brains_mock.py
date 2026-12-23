"""
双路线真实大脑端到端冒烟验证（使用本地 Mock OpenAI SSE/JSON 服务，零 API 费用）：
  1. 启动本地 /v1/chat/completions Mock 端点（同时支持 stream=True SSE 给 Freefall，stream=False 给 PyRUA-Lean）
  2. 验证 walidboulanouar/freefall 官方 OpenAICompatibleProvider 真实抓 8091 frame.jpg -> SSE 流式解析 -> 注入 8091
  3. 验证 DAGroup-PKU/PyRUA-Lean 官方 pyrualean + AST 白名单沙箱 -> 抓 8091 frame.jpg -> 执行 robo.* -> 注入 8091
"""
from __future__ import annotations

import http.server
import json
import os
import socketserver
import subprocess
import sys
import threading

MOCK_PORT = 18089


class MockOpenAIHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        # 验证确实收到了真实 JPEG base64 图像
        user_msg = body["messages"][-1]["content"]
        has_img = isinstance(user_msg, list) and any(p.get("type") == "image_url" for p in user_msg)
        assert has_img, "Mock 未收到多模态 image_url 图像！"

        if body.get("stream"):
            # Freefall 官方 OpenAICompatibleProvider 流式 SSE
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            reply = '{"vx": 0.65, "wz": -0.22, "skill": "stairs", "reason": "mock_freefall_ok"}'
            for chunk in (reply[:28], reply[28:]):
                ev = {"choices": [{"delta": {"content": chunk}, "finish_reason": None}]}
                self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
            usage_ev = {"choices": [], "usage": {"prompt_tokens": 120, "completion_tokens": 22}}
            self.wfile.write(f"data: {json.dumps(usage_ev)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            # PyRUA-Lean 非流式极简 Python 代码调用
            code = 'robo.set_velocity(0.66, -0.20)\nrobo.switch_skill("stairs")\nrobo.note("mock_pyrua_ok")'
            resp = {
                "id": "chatcmpl-mock",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": code}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 95, "completion_tokens": 18, "total_tokens": 113},
            }
            data = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)


def main():
    socketserver.ThreadingTCPServer.allow_reuse_address = True
    httpd = socketserver.ThreadingTCPServer(("127.0.0.1", MOCK_PORT), MockOpenAIHandler)
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    algo_dir = os.path.dirname(os.path.abspath(__file__))
    py_bin = sys.executable
    try:
        for script in ("freefall_brain_client.py", "pyrua_lean_brain_client.py"):
            print(f"\n>>> Testing {script} ...")
            cmd = [
                py_bin,
                os.path.join(algo_dir, script),
                "--base_url",
                f"http://127.0.0.1:{MOCK_PORT}/v1",
                "--api_key",
                "mock-key",
                "--model",
                "mock-vision",
                "--server_url",
                "http://127.0.0.1:8091",
                "--max_steps",
                "2",
                "--interval",
                "0.3",
            ]
            subprocess.check_call(cmd)
        print("\n[PASS] Freefall 与 PyRUA-Lean 双路线端到端冒烟验证全部通过！")
    finally:
        httpd.shutdown()


if __name__ == "__main__":
    main()
