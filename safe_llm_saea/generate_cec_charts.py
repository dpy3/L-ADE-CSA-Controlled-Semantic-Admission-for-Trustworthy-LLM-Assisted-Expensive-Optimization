import os
import json
import shutil
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from safe_llm_saea.package_results import package_all
from safe_llm_saea.paper_ready_boxplot_visualizer import plot_box, plot_box_overview
from safe_llm_saea.paper_ready_convergence_visualizer import plot_convergence, plot_convergence_overview
from safe_llm_saea.paper_ready_performance_profile import plot_performance_profile

CEC_PAPER_ALGO_ORDER = [
    "L-ADE-CSA",
    "LLM-DE",
    "LLM-DE-Direct",
    "LLM-SAEA",
    "SHADE",
    "DE",
    "PSO",
    "HHO",
    "GWO",
]

def _normalize_convergence(runs):
    normalized = []
    for run in runs:
        if isinstance(run, dict) and "convergence" in run and "convergence_curve" not in run:
            run = dict(run)
            run["convergence_curve"] = run.get("convergence", [])
        normalized.append(run)
    return normalized

def _convert_parallel_results(raw):
    converted = {}
    for key, methods in raw.items():
        if not isinstance(methods, dict):
            continue
        safe_runs = _normalize_convergence(methods.get("L-ADE-CSA", []))
        baseline = {m: _normalize_convergence(runs) for m, runs in methods.items() if m != "L-ADE-CSA"}
        converted[key] = {"safe": safe_runs, "baseline": baseline}
    return converted

def _load_safe_batches(batch_paths):
    merged = {}
    for path in batch_paths:
        if not os.path.exists(path):
            print(f"Warning: {path} not found, skipping.")
            continue
        with open(path, "r", encoding="utf-8") as fp:
            data = json.load(fp)
        for key, val in data.items():
            safe_runs = val.get("safe", [])
            if safe_runs:
                merged[key] = safe_runs
    return merged

def _merge_llm_baselines(converted, extra_paths):
    llm_keys = ["LLM-DE", "LLM-DE-Direct", "LLM-SAEA"]
    for extra_path in extra_paths:
        if not os.path.exists(extra_path):
            continue
        with open(extra_path, "r", encoding="utf-8-sig") as fp:
            extra = json.load(fp)
        for key, val in extra.items():
            baselines = val.get("baseline", {})
            if not baselines:
                continue
            for name in llm_keys:
                runs = baselines.get(name, [])
                if not runs:
                    continue
                if key not in converted:
                    converted[key] = {"safe": [], "baseline": {}}
                if "baseline" not in converted[key]:
                    converted[key]["baseline"] = {}
                existing = converted[key]["baseline"].get(name, [])
                if len(runs) >= len(existing):
                    converted[key]["baseline"][name] = runs

def main():
    base_dir = r"e:\postgraduate\second year\large language model\safe_llm_saea"
    source_json = os.path.join(base_dir, "lightweight_paper_results", "parallel_experiment_results_sniper_full.json")
    converted_json = os.path.join(base_dir, "safe_llm_saea", "lightweight_paper_results", "experiment_results_latest.json")
    llm_baseline_json = os.path.join(base_dir, "safe_llm_saea", "lightweight_paper_results", "experiment_results_latest.json")
    analysis_dir = os.path.join(base_dir, "safe_llm_saea", "lightweight_paper_results", "analysis_final")
    final_package_dir = os.path.join(base_dir, "safe_llm_saea", "lightweight_paper_results", "final_package")
    output_dir = r"e:\postgraduate\second year\large language model\paper\figures"
    batch_paths = [
        os.path.join(base_dir, "lightweight_paper_results", "experiment_results_sniper_batch1.json"),
        os.path.join(base_dir, "lightweight_paper_results", "experiment_results_sniper_batch2.json"),
        os.path.join(base_dir, "lightweight_paper_results", "experiment_results_sniper_batch3.json"),
    ]
    
    if not os.path.exists(source_json):
        print(f"Error: {source_json} not found.")
        return

    print(f"Generating CEC charts from {source_json}...")
    os.makedirs(analysis_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    try:
        plot_json = llm_baseline_json
        if not os.path.exists(plot_json):
            plot_json = converted_json
            
        plot_box(plot_json, analysis_dir, algorithm_order=CEC_PAPER_ALGO_ORDER)
        plot_convergence(plot_json, analysis_dir, algorithm_order=CEC_PAPER_ALGO_ORDER)
        plot_box_overview(plot_json, analysis_dir, algorithm_order=CEC_PAPER_ALGO_ORDER)
        plot_convergence_overview(plot_json, analysis_dir, algorithm_order=CEC_PAPER_ALGO_ORDER)
        plot_performance_profile(plot_json, analysis_dir)

        shutil.copy(os.path.join(analysis_dir, "performance_profile.png"), os.path.join(output_dir, "cec_performance_profile.png"))
        for func in [f"F{i:02d}" for i in range(1, 13)]:
            for dim in ["10D", "20D"]:
                for type in ["boxplot", "convergence"]:
                    extensions = [".png"]
                    if type == "convergence":
                        extensions.append(".pdf")
                    for ext in extensions:
                        src = os.path.join(analysis_dir, f"{func}_{dim}_{type}{ext}")
                        if type == "convergence" and ext == ".pdf":
                            dsts = [
                                os.path.join(output_dir, f"cec_{func}_{dim}_{type}.pdf"),
                                os.path.join(output_dir, f"{func}_{dim}_{type}.pdf")
                            ]
                        else:
                            dsts = [
                                os.path.join(output_dir, f"cec_{func}_{dim}_{type}.png"),
                                os.path.join(output_dir, f"{func}_{dim}_{type}.png")
                            ]
                        if os.path.exists(src):
                            for dst in dsts:
                                shutil.copy(src, dst)
                                print(f"Copied {src} to {dst}")
                        else:
                            print(f"Warning: {src} not found.")

        for dim in ["10D", "20D"]:
            overview_pngs = [
                f"CEC_{dim}_boxplot_overview.png",
                f"CEC_{dim}_convergence_overview.png",
            ]
            overview_pdfs = [f"CEC_{dim}_convergence_overview.pdf"]
            for name in overview_pngs + overview_pdfs:
                src = os.path.join(analysis_dir, name)
                if not os.path.exists(src):
                    print(f"Warning: {src} not found.")
                    continue
                dst = os.path.join(output_dir, name)
                shutil.copy(src, dst)
                print(f"Copied {src} to {dst}")
                        
        eng_dir = os.path.join(base_dir, "safe_llm_saea", "engineering_results", "analysis")
        if os.path.exists(eng_dir):
            for f in os.listdir(eng_dir):
                if f.endswith(".png"):
                    shutil.copy(os.path.join(eng_dir, f), os.path.join(output_dir, f"eng_{f}"))
            print("Copied engineering charts.")
            
    except Exception as e:
        print(f"Error generating charts: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

