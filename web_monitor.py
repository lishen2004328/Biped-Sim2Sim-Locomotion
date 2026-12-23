"""
Biped Sim2Sim Workspace 轻量监控服务 (默认 8089 端口，支持 BIPED_MONITOR_PORT)
自动扫描 algorithms/*/runs/*/ 下的 run_meta.json、teacher_metrics.csv、metrics.csv 与 benchmark_results.json。
"""
import csv
import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(os.environ.get("BIPED_MONITOR_PORT", "8089"))
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ALGO_DIR = os.path.join(BASE_DIR, "algorithms")
HTML_PATH = os.path.join(BASE_DIR, "monitor.html")


def _read_csv_tail(path: str, limit: int = 500) -> list:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as cf:
        return list(csv.DictReader(cf))[-limit:]


def collect_snapshot() -> dict:
    algos = []
    now = time.time()
    if os.path.isdir(ALGO_DIR):
        for algo_name in sorted(os.listdir(ALGO_DIR)):
            algo_path = os.path.join(ALGO_DIR, algo_name)
            if not os.path.isdir(algo_path):
                continue
            runs = []
            runs_dir = os.path.join(algo_path, "runs")
            if os.path.isdir(runs_dir):
                for run_name in sorted(os.listdir(runs_dir)):
                    run_path = os.path.join(runs_dir, run_name)
                    if not os.path.isdir(run_path):
                        continue
                    meta_path = os.path.join(run_path, "run_meta.json")
                    eval_path = os.path.join(run_path, "eval", "benchmark_results.json")
                    csv_path = os.path.join(run_path, "logs", "metrics.csv")
                    teacher_csv_path = os.path.join(run_path, "logs", "teacher_metrics.csv")

                    meta = json.load(open(meta_path, encoding="utf-8")) if os.path.exists(meta_path) else {}
                    eval_data = json.load(open(eval_path, encoding="utf-8")) if os.path.exists(eval_path) else {}
                    student_metrics = _read_csv_tail(csv_path, 500)
                    teacher_metrics = _read_csv_tail(teacher_csv_path, 500)

                    mtimes = [
                        int(os.path.getmtime(p))
                        for p in (csv_path, teacher_csv_path, eval_path, meta_path)
                        if os.path.exists(p)
                    ]
                    latest_mtime = max(mtimes) if mtimes else None
                    is_live = bool(latest_mtime and (now - latest_mtime) < 120 and not os.path.exists(meta_path))

                    if student_metrics:
                        active_phase = "Phase 2 Student / Main"
                    elif teacher_metrics:
                        active_phase = "Phase 1 Teacher PPO (LIVE)" if is_live else "Phase 1 Teacher PPO"
                    else:
                        active_phase = "Benchmark / No Curve"

                    runs.append(
                        {
                            "run_id": run_name,
                            "is_smoke": "smoke" in run_name.lower(),
                            "is_live": is_live,
                            "active_phase": active_phase,
                            "meta": meta,
                            "eval": eval_data,
                            "metrics_tail": student_metrics if student_metrics else teacher_metrics,
                            "student_metrics": student_metrics,
                            "teacher_metrics": teacher_metrics,
                            "csv_mtime": latest_mtime,
                        }
                    )
            algos.append({"algo_id": algo_name, "runs": runs})
    return {"workspace": "Biped_Sim2Sim_Workspace", "port": PORT, "algorithms": algos}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/api/snapshot"):
            payload = json.dumps(collect_snapshot(), ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(payload)
            return
        if self.path == "/" or self.path.startswith("/index"):
            html = open(HTML_PATH, "rb").read() if os.path.exists(HTML_PATH) else b"<h1>monitor.html missing</h1>"
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(html)
            return
        self.send_response(404)
        self.end_headers()

    def log_message(self, format, *args):
        return


if __name__ == "__main__":
    print(f"[Biped Monitor] 启动成功 -> http://localhost:{PORT}/", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
