"""
自动扫描各算法 runs/*/eval/benchmark_results.json 并导出带粗体最优值的 IEEE 论文 LaTeX 表格。
"""
import glob
import json
import os


def _parse_mean(val) -> float:
    """从 'xx.xx ± yy.yy' 或数值中提取均值用于比较最优项。"""
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).split("±")[0].strip()
    try:
        return float(s)
    except ValueError:
        return float("nan")


def main():
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    pattern = os.path.join(root, "algorithms", "*", "runs", "*", "eval", "benchmark_results.json")
    rows = []
    for p in sorted(glob.glob(pattern)):
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "smoke" in str(data.get("run_id", "")).lower():
            continue
        rows.append(data)

    if not rows:
        print("% No formal benchmark_results.json found.")
        return

    cfr_vals = [_parse_mean(r.get("cfr_pct")) for r in rows]
    surv_vals = [_parse_mean(r.get("survival_sec")) for r in rows]
    vel_vals = [_parse_mean(r.get("vel_rmse")) for r in rows]
    best_cfr = max(v for v in cfr_vals if v == v)
    best_surv = max(v for v in surv_vals if v == v)
    best_vel = min(v for v in vel_vals if v == v)

    print("% === Biped Sim-to-Sim Benchmark Table (IEEE LaTeX) ===")
    print("\\begin{tabular}{lllcccc}")
    print("\\toprule")
    print("Algorithm & Run & Protocol & CFR (\\%) $\\uparrow$ & Survival (s) $\\uparrow$ & Vel RMSE $\\downarrow$ & Height (m) \\\\")
    print("\\midrule")
    for r, cfr_m, surv_m, vel_m in zip(rows, cfr_vals, surv_vals, vel_vals):
        algo = str(r.get("algo_id", "-")).replace("_", "\\_")
        run_id = str(r.get("run_id", "-")).replace("_", "\\_")
        proto = str(r.get("protocol", "-")).replace("_", "\\_")
        cfr_str = str(r.get("cfr_pct", "-")).replace("±", "$\\pm$")
        surv_str = str(r.get("survival_sec", "-")).replace("±", "$\\pm$")
        vel_str = str(r.get("vel_rmse", "-")).replace("±", "$\\pm$")
        h_val = r.get("final_pelvis_height", "-")
        h_str = f"{float(h_val):.4f}" if isinstance(h_val, (int, float)) else str(h_val)

        if abs(cfr_m - best_cfr) < 1e-6:
            cfr_str = f"\\textbf{{{cfr_str}}}"
        if abs(surv_m - best_surv) < 1e-6:
            surv_str = f"\\textbf{{{surv_str}}}"
        if abs(vel_m - best_vel) < 1e-6:
            vel_str = f"\\textbf{{{vel_str}}}"

        print(f"{algo} & {run_id} & {proto} & {cfr_str} & {surv_str} & {vel_str} & {h_str} \\\\")
    print("\\bottomrule")
    print("\\end{tabular}")


if __name__ == "__main__":
    main()
