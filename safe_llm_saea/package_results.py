import os
import json
import time
from typing import Dict, List
try:
    from .statistical_tests import summarize, average_ranks, compare, holm_bonferroni, cliffs_delta
except Exception:
    from statistical_tests import summarize, average_ranks, compare, holm_bonferroni, cliffs_delta

def load_results(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as fp:
        return json.load(fp)

def extract_best(run):
    if isinstance(run, (int, float)):
        return run
    if isinstance(run, dict):
        if "best_fitness" in run:
            return run["best_fitness"]
        for key in ("best", "best_score", "best_value", "final_fitness", "final_best_fitness", "best_cost"):
            if key in run:
                return run[key]
        curve = run.get("convergence_curve")
        if isinstance(curve, list) and curve:
            return min(curve)
    return None

def build_summary_table(results: Dict) -> List[str]:
    lines = ["Function,Dimension,Method,Mean,Std,Median,Min,Max"]
    for key, val in results.items():
        dim = key.split("_")[-1].replace("D", "")
        safe_runs = val.get("safe", [])
        bl = val.get("baseline", {})
        if safe_runs:
            vals = [extract_best(r) for r in safe_runs]
            vals = [v for v in vals if v is not None]
            if vals:
                s = summarize(vals)
                lines.append(f"{key},{dim},L-ADE-CSA,{s['mean']:.6e},{s['std']:.6e},{s['median']:.6e},{s['min']:.6e},{s['max']:.6e}")
        for m, runs in bl.items():
            vals = [extract_best(r) for r in runs]
            vals = [v for v in vals if v is not None]
            if vals:
                s = summarize(vals)
                lines.append(f"{key},{dim},{m},{s['mean']:.6e},{s['std']:.6e},{s['median']:.6e},{s['min']:.6e},{s['max']:.6e}")
    return lines

def build_ranking(results: Dict) -> Dict[str, float]:
    rows = []
    for key, val in results.items():
        row = {}
        safe_runs = val.get("safe", [])
        if safe_runs:
            vals = [extract_best(r) for r in safe_runs]
            vals = [v for v in vals if v is not None]
            if vals:
                row["L-ADE-CSA"] = min(vals)
        for m, runs in val.get("baseline", {}).items():
            vals = [extract_best(r) for r in runs]
            vals = [v for v in vals if v is not None]
            if vals:
                row[m] = min(vals)
        if len(row) > 0:
            rows.append(row)
    return average_ranks(rows)

def build_significance_vs_safe(results: Dict) -> Dict[str, Dict[str, float]]:
    pvals = {}
    effects = {}
    for key, val in results.items():
        safe_runs = val.get("safe", [])
        if not safe_runs:
            continue
        safe_vals = [extract_best(r) for r in safe_runs]
        safe_vals = [v for v in safe_vals if v is not None]
        if not safe_vals:
            continue
        for m, runs in val.get("baseline", {}).items():
            vals = [extract_best(r) for r in runs]
            vals = [v for v in vals if v is not None]
            if not vals:
                continue
            comp = compare(safe_vals, vals)
            p = comp.get("mannwhitney_p", 1.0)
            pvals[f"{key}_{m}"] = p
            effects[f"{key}_{m}"] = cliffs_delta(safe_vals, vals)
    decisions = holm_bonferroni(pvals, alpha=0.05)
    return {"pvals": pvals, "holm": decisions, "effects": effects}

def write_latex_summary(out_dir: str, ranking: Dict[str, float]):
    lines = ["\\begin{tabular}{lc}", "Method & AvgRank \\ ", "\\hline"]
    for m, r in sorted(ranking.items(), key=lambda x: x[1]):
        lines.append(f"{m} & {r:.3f} \\ ")
    lines.append("\\end{tabular}")
    with open(os.path.join(out_dir, "ranking.tex"), "w", encoding="utf-8") as fp:
        fp.write("\n".join(lines))

def package_all(json_path: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    data = load_results(json_path)
    table = build_summary_table(data)
    with open(os.path.join(out_dir, "summary.csv"), "w", encoding="utf-8") as fp:
        fp.write("\n".join(table))
    ranking = build_ranking(data)
    write_latex_summary(out_dir, ranking)
    sig = build_significance_vs_safe(data)
    with open(os.path.join(out_dir, "significance.json"), "w", encoding="utf-8") as fp:
        json.dump(sig, fp, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    ts = time.strftime("%Y%m%d_%H%M%S")
    path = os.path.join("safe_llm_saea", "lightweight_paper_results", f"experiment_results_{ts}.json")
    out = os.path.join("safe_llm_saea", "lightweight_paper_results", f"package_{ts}")
    if os.path.exists(path):
        package_all(path, out)

