import os
import json
import math
import matplotlib.pyplot as plt

def build_cost_benefit(json_path: str, out_dir: str):
    with open(json_path, "r", encoding="utf-8") as fp:
        data = json.load(fp)
    os.makedirs(out_dir, exist_ok=True)
    agg = {}
    for key, val in data.items():
        safe_runs = val.get("safe", [])
        if not safe_runs:
            continue
        costs = [r.get("total_cost_usd", 0.0) for r in safe_runs]
        bests = [r.get("best_fitness", math.inf) for r in safe_runs]
        agg[key] = {"mean_cost": float(sum(costs)/len(costs)), "mean_best": float(sum(bests)/len(bests))}
    with open(os.path.join(out_dir, "cost_benefit_summary.json"), "w", encoding="utf-8") as fp:
        json.dump(agg, fp, ensure_ascii=False, indent=2)
    xs = [v["mean_cost"] for v in agg.values()]
    ys = [v["mean_best"] for v in agg.values()]
    plt.figure(figsize=(5,4), dpi=200)
    plt.scatter(xs, ys, s=10)
    plt.xlabel("cost usd")
    plt.ylabel("best fitness")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "cost_benefit_scatter.png"))
    plt.close()

if __name__ == "__main__":
    pass
