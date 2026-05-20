# L-ADE-CSA

Code release for **L-ADE-CSA: Controlled Semantic Admission in LLM-Assisted Expensive Optimization**.

This repository contains the implementation and reproduction scripts for the L-ADE-CSA optimizer and its benchmark/application experiments. The code is prepared as a clean public release: paper drafts, slides, temporary files, cached bytecode, private local paths, and large intermediate experiment outputs are intentionally excluded.

## What Is Included

- `safe_llm_saea/paper_ready_safe_llm_saea.py`  
  Core L-ADE-CSA optimizer, including DE search, surrogate support, semantic admission control, budget guards, and optional LLM calls.
- `safe_llm_saea/baseline_algorithms_new.py`  
  Baseline optimizers used in the comparison experiments.
- `safe_llm_saea/cec2022.py` and `safe_llm_saea/experiments/`  
  CEC 2022 benchmark runners and packaging utilities.
- `safe_llm_saea/application_benchmark/`  
  WSN and UAV application benchmark generation, execution, aggregation, and plotting.
- `safe_llm_saea/*visualizer.py`, `package_results.py`, `statistical_tests.py`  
  Result analysis, convergence plots, boxplots, performance profiles, and statistical tests.

## Installation

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

For CEC 2022 benchmarks, `opfunu` is required. Some optional baseline algorithms may require `pyade`; the code falls back to internal implementations where possible.

## Quick Smoke Test

Run a small local optimization without calling any online LLM API:

```bash
python examples/smoke_lade_csa.py
```

The smoke test minimizes a sphere function with a very small evaluation budget. It is only a functional check, not a paper-level benchmark.

## Reproducing Experiments

### CEC 2022

```bash
python -m safe_llm_saea.experiments.run_parallel_cec --dims 10 --fids 1 2 --runs 3 --algos L-ADE-CSA DE PSO SHADE --use_api 0
```

Increase dimensions, functions, runs, and evaluation budgets for paper-scale experiments.

### WSN and UAV Applications

```bash
python -m safe_llm_saea.application_benchmark.run_next_stage_experiments --use_api 0
```

The application scripts generate benchmark cases, run selected algorithms, aggregate metrics, and export figures/tables.

## Optional LLM Calls

By default, the code can run without external LLM calls. To enable online LLM-assisted variants, provide credentials through environment variables instead of hard-coding keys:

```bash
set DEEPSEEK_API_KEY=<YOUR_KEY>
set DEEPSEEK_BASE_URL=https://api.deepseek.com
set DEEPSEEK_MODEL=deepseek-chat
```

Then pass the relevant `--use_api 1` flag in experiment scripts.

## Notes on Data

Large raw result files are not included in this code release. When reporting paper results, keep the result manifest, random seeds, API configuration, and generated tables together so that each claim can be traced to a reproducible run.

## Citation

If this code is useful for your work, please cite the associated manuscript after it becomes available. A placeholder `CITATION.cff` is included and should be updated with DOI and publication metadata after acceptance.

## License

This code is released under the MIT License. See `LICENSE`.
