import json
import os
import numpy as np
import matplotlib.pyplot as plt

def plot_performance_profile(json_path: str, out_dir: str):
    """
    Generates a Performance Profile plot (Dolan & More, 2002).
    """
    with open(json_path, "r", encoding="utf-8") as fp:
        data = json.load(fp)
    
    os.makedirs(out_dir, exist_ok=True)
    
    # Collect data: {problem: {method: min_fitness}}
    problems = sorted(list(data.keys()))
    methods = set()
    
    # First pass to identify all methods
    for prob in problems:
        if "safe" in data[prob] and data[prob]["safe"]:
            methods.add("L-ADE-CSA")
        if "baseline" in data[prob]:
            for m in data[prob]["baseline"]:
                methods.add(m)
    
    methods = sorted(list(methods))
    if not methods:
        return

    # Build performance matrix: rows=problems, cols=methods
    n_p = len(problems)
    n_m = len(methods)
    perf_matrix = np.full((n_p, n_m), np.inf)
    
    for i, prob in enumerate(problems):
        # SAFE
        if "safe" in data[prob] and data[prob]["safe"]:
            best = min([r.get("best_fitness", np.inf) for r in data[prob]["safe"]])
            if methods.index("L-ADE-CSA") >= 0:
                perf_matrix[i, methods.index("L-ADE-CSA")] = best
        
        # Baselines
        if "baseline" in data[prob]:
            for m, runs in data[prob]["baseline"].items():
                if not runs: continue
                best = min([r.get("best_fitness", np.inf) for r in runs])
                if m in methods:
                    perf_matrix[i, methods.index(m)] = best

    # Calculate ratios
    # r_{p,s} = t_{p,s} / min_{s'} {t_{p,s'}}
    # Here metric is fitness (minimization). 
    # Performance profile usually works on positive values (like time or error).
    # If fitness can be negative, we shift it or use error (f - f_opt).
    # Assuming CEC2022 global optimum is shifted to 0 or we use raw values.
    # For robust profile on raw fitness, we use error = f_best - f_opt + epsilon.
    # Since we don't strictly know f_opt here, we use min_val across methods as reference.
    
    ratios = np.full((n_p, n_m), np.inf)
    for i in range(n_p):
        min_val = np.min(perf_matrix[i, :])
        if np.isinf(min_val):
            continue
        # Avoid division by zero if min_val is 0 (perfect solution)
        # We use absolute error approach: ratio = (f_i - f_opt) / (f_min - f_opt) ? 
        # Simpler: ratio = f_i / f_min (if positive).
        # Robust way for EA: if f_min < 0, shift everything.
        
        row_vals = perf_matrix[i, :]
        shift = 0
        if min_val < 0:
            shift = abs(min_val) + 1e-8
        elif abs(min_val) < 1e-8:
            shift = 1e-8
            
        # Using normalized performance ratio
        # r = value / best_value
        best_ref = min_val + shift
        for j in range(n_m):
            val = row_vals[j] + shift
            ratios[i, j] = val / best_ref

    # Plot
    plt.figure(figsize=(8, 6), dpi=200)
    tau_max = 5.0 # Max ratio to plot
    taus = np.linspace(1.0, tau_max, 100)
    
    for j, method in enumerate(methods):
        rho = []
        col_ratios = ratios[:, j]
        valid_ratios = col_ratios[np.isfinite(col_ratios)]
        for t in taus:
            count = np.sum(valid_ratios <= t)
            rho.append(count / n_p)
        plt.plot(taus, rho, label=method, linewidth=2 if method=="L-ADE-CSA" else 1)

    plt.xlabel("Performance Ratio (tau)")
    plt.ylabel("Probability (rho)")
    plt.title("Performance Profile")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "performance_profile.png"))
    plt.close()

if __name__ == "__main__":
    json_path = r"e:\postgraduate\second year\large language model\safe_llm_saea\engineering_results\engineering_results.json"
    out_dir = r"e:\postgraduate\second year\large language model\safe_llm_saea\engineering_results\Final_Engineering_Plots"
    plot_performance_profile(json_path, out_dir)
    print("Performance profile generated.")

