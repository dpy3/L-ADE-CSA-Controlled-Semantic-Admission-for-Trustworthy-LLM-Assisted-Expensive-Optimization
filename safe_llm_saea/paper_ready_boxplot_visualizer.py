import json
import math
import os
import re

import matplotlib.pyplot as plt
import numpy as np

ALGO_ORDER = [
    "L-ADE-CSA",
    "SAEA",
    "LLM-DE",
    "LLM-DE-Direct",
    "LLM-SAEA",
    "ALO",
    "BA",
    "GWO",
    "HHO",
    "MFO",
    "PSO",
    "WOA",
    "DO",
    "GSA",
    "GOA",
    "RIME",
    "MPA",
    "DE",
    "SHADE",
]


def _ordered_algorithms(safe_runs, baselines, algorithm_order=None):
    order = algorithm_order or ALGO_ORDER
    ordered = []
    if safe_runs:
        ordered.append("L-ADE-CSA")
    for algo in order[1:]:
        if baselines.get(algo):
            ordered.append(algo)
    extras = sorted(name for name, runs in baselines.items() if runs and name not in order)
    ordered.extend(extras)
    return ordered


def _extract_series(runs):
    values = []
    for run in runs:
        value = run.get("best_fitness")
        if isinstance(value, (int, float)) and math.isfinite(value):
            values.append(float(value))
    return values


def _style_boxes(boxplot, labels):
    for patch, label in zip(boxplot["boxes"], labels):
        if label == "L-ADE-CSA":
            patch.set_facecolor("#4C78A8")
            patch.set_edgecolor("#2F5D8A")
            patch.set_alpha(0.9)
        else:
            patch.set_facecolor("#D9D9D9")
            patch.set_edgecolor("#7A7A7A")
            patch.set_alpha(0.78)
    for whisker in boxplot["whiskers"]:
        whisker.set_color("#7A7A7A")
        whisker.set_linewidth(1.0)
    for cap in boxplot["caps"]:
        cap.set_color("#7A7A7A")
        cap.set_linewidth(1.0)
    for median in boxplot["medians"]:
        median.set_color("#E17C05")
        median.set_linewidth(1.35)


def _apply_robust_limits(ax, series, vertical=True):
    flat_vals = [value for values in series for value in values]
    if not flat_vals:
        return
    set_scale = ax.set_yscale if vertical else ax.set_xscale
    set_limits = ax.set_ylim if vertical else ax.set_xlim
    set_label = ax.set_ylabel if vertical else ax.set_xlabel
    series_q05 = [float(np.percentile(values, 5)) for values in series if values]
    series_q95 = [float(np.percentile(values, 95)) for values in series if values]
    keep_count = max(3, int(math.ceil(len(series_q95) * 0.7)))
    competitive_q05 = min(sorted(series_q05)[:keep_count]) if series_q05 else None
    competitive_q95 = max(sorted(series_q95)[:keep_count]) if series_q95 else None
    q05 = min(float(np.percentile(values, 5)) for values in series if values)
    q95 = max(float(np.percentile(values, 95)) for values in series if values)
    min_val = min(flat_vals)
    max_val = max(flat_vals)
    if min_val > 0:
        set_scale("log")
        set_label("Best Fitness (Log Scale)")
        lower = min_val * 0.92
        upper = max_val * 1.03
        robust_ref = competitive_q95 if competitive_q95 and competitive_q95 > 0 else q95
        if robust_ref > 0 and max_val > robust_ref * 40:
            upper = robust_ref * 8
        if lower < upper:
            set_limits(lower, upper)
        return
    non_zero_abs = [abs(value) for value in flat_vals if value != 0]
    linthresh = max(1e-6, float(np.percentile(non_zero_abs, 12))) if non_zero_abs else 1e-6
    set_scale("symlog", linthresh=linthresh)
    set_label("Best Fitness (SymLog Scale)")
    lower = min_val * 1.05 if min_val < 0 else min_val - linthresh
    upper = max_val * 1.05 if max_val > 0 else max_val * 0.95
    robust_low = competitive_q05 if competitive_q05 is not None else q05
    robust_high = competitive_q95 if competitive_q95 is not None else q95
    if robust_low < 0 and min_val < robust_low * 40:
        lower = robust_low * 6
    if robust_high > 0 and max_val > robust_high * 40:
        upper = robust_high * 6
    if lower < upper:
        set_limits(lower, upper)


def _problem_sort_key(problem_key):
    match = re.match(r"F(\d+)_(\d+D)", problem_key)
    if not match:
        return (problem_key, 0)
    return (match.group(2), int(match.group(1)))


def _collect_box_data(val, algorithm_order=None):
    safe_runs = val.get("safe", [])
    baselines = val.get("baseline", {})
    labels = []
    series = []
    for algo in _ordered_algorithms(safe_runs, baselines, algorithm_order=algorithm_order):
        if algo == "L-ADE-CSA":
            values = _extract_series(safe_runs)
        else:
            values = _extract_series(baselines.get(algo, []))
        if not values:
            continue
        labels.append(algo)
        series.append(values)
    return labels, series


def _display_label(label):
    label_map = {
        "L-ADE-CSA": "L-ADE\nSniper",
        "LLM-DE-Direct": "LLM-DE\nDirect",
        "LLM-SAEA": "LLM\nSAEA",
    }
    return label_map.get(label, label)


def _engineering_display_label(label):
    label_map = {
        "LLM-DE-Direct": "LLM-DE\nDirect",
        "LLM-SAEA": "LLM\nSAEA",
        "L-ADE-CSA": "L-ADE\nSniper",
    }
    return label_map.get(label, label)


def _compact_problem_title(key, count):
    title = key.replace("_", " ")
    if key.startswith("Eng_"):
        title = title.replace("Pressure Vessel", "Pressure-Vessel")
        title = title.replace("Three Bar Truss", "Three-Bar Truss")
        title = title.replace("Step Cone Pulley", "Step-Cone Pulley")
        title = title.replace("Planetary Gear", "Planetary Gear")
        return f"{title} 鈥?{count} algs"
    return f"{title} ({count} algorithms)"


def _plot_single_problem_box(
    ax,
    key,
    val,
    algorithm_order=None,
    show_labels=True,
    show_title=True,
    force_vertical=None,
    title_fontsize=10,
    tick_fontsize=7.4,
):
    labels, series = _collect_box_data(val, algorithm_order=algorithm_order)
    if len(series) < 2:
        ax.set_axis_off()
        return labels, series
    is_engineering = key.startswith("Eng_")
    vertical = True if force_vertical is None else force_vertical
    display_labels = [
        _engineering_display_label(label) if is_engineering else _display_label(label)
        for label in labels
    ]
    boxplot = ax.boxplot(
        series,
        labels=display_labels if show_labels else None,
        showfliers=False,
        whis=(10, 90),
        patch_artist=True,
        widths=0.58 if vertical else 0.44,
        vert=vertical,
    )
    _style_boxes(boxplot, labels)
    _apply_robust_limits(ax, series, vertical=vertical)
    if show_title:
        ax.set_title(_compact_problem_title(key, len(labels)), fontsize=title_fontsize)
    if show_labels:
        if is_engineering and vertical:
            ax.tick_params(axis="x", labelrotation=36, labelsize=max(6.7, tick_fontsize - 0.45), pad=0.8)
            for label in ax.get_xticklabels():
                label.set_horizontalalignment("right")
            ax.tick_params(axis="y", labelsize=max(7.0, tick_fontsize - 0.15))
        elif is_engineering:
            ax.tick_params(axis="y", labelsize=max(6.65, tick_fontsize - 0.35), pad=1.2)
            ax.tick_params(axis="x", labelsize=max(6.9, tick_fontsize - 0.35))
        else:
            ax.tick_params(axis="x", labelrotation=0, labelsize=tick_fontsize)
            ax.set_xlabel(f"Algorithms (left to right, n={len(labels)})", fontsize=max(7.8, tick_fontsize + 0.2))
    else:
        if is_engineering and not vertical:
            ax.set_yticklabels([])
        else:
            ax.set_xticklabels([])
    if not is_engineering:
        ax.tick_params(axis="y", labelsize=max(7.4, tick_fontsize))
    else:
        if vertical:
            ax.margins(x=0.01)
        else:
            ax.margins(y=0.01)
    ax.grid(True, which="both", axis="y" if vertical else "x", alpha=0.2 if is_engineering else 0.26)
    return labels, series


def plot_box(json_path: str, out_dir: str, algorithm_order=None):
    with open(json_path, "r", encoding="utf-8") as fp:
        data = json.load(fp)
    os.makedirs(out_dir, exist_ok=True)
    for key, val in data.items():
        labels, series = _collect_box_data(val, algorithm_order=algorithm_order)
        if len(series) < 2:
            continue
        is_engineering = key.startswith("Eng_")
        if is_engineering:
            fig_width = max(9.8, min(10.9, 0.18 * len(series) + 6.5))
            fig_height = max(4.25, min(4.7, 0.05 * len(series) + 3.9))
        else:
            fig_width = max(11.0, min(16.8, 0.62 * len(series) + 4.2))
            fig_height = 6.2
        fig, ax = plt.subplots(figsize=(fig_width, fig_height), dpi=260)
        _plot_single_problem_box(
            ax,
            key,
            val,
            algorithm_order=algorithm_order,
            show_labels=True,
            show_title=not is_engineering,
            force_vertical=True,
            title_fontsize=10,
            tick_fontsize=7.4,
        )
        if is_engineering:
            fig.subplots_adjust(left=0.06, right=0.995, top=0.965, bottom=0.24)
        else:
            fig.tight_layout(rect=[0.02, 0.06, 1, 0.98], pad=0.7)
        fig.savefig(os.path.join(out_dir, f"{key}_boxplot.png"), bbox_inches="tight")
        plt.close(fig)


def plot_box_overview(json_path: str, out_dir: str, algorithm_order=None):
    with open(json_path, "r", encoding="utf-8") as fp:
        data = json.load(fp)
    os.makedirs(out_dir, exist_ok=True)

    grouped_keys = {}
    for key in sorted(data.keys(), key=_problem_sort_key):
        match = re.match(r"F\d+_(\d+D)", key)
        if not match:
            continue
        grouped_keys.setdefault(match.group(1), []).append(key)

    for dim_label, keys in grouped_keys.items():
        fig, axes = plt.subplots(3, 4, figsize=(19.5, 13.2), dpi=300)
        axes = axes.flatten()
        labels_for_note = []

        for index, key in enumerate(keys):
            ax = axes[index]
            labels, series = _plot_single_problem_box(
                ax,
                key,
                data[key],
                algorithm_order=algorithm_order,
                show_labels=False,
                title_fontsize=12,
                tick_fontsize=8.2,
            )
            if index % 4 != 0:
                ax.set_ylabel("")
            if labels and not labels_for_note:
                labels_for_note = labels

        for ax in axes[len(keys):]:
            ax.set_axis_off()

        if labels_for_note:
            label_note = "Algorithm order from left to right: " + ", ".join(labels_for_note)
            fig.text(0.5, 0.03, label_note, ha="center", va="bottom", fontsize=11.4)

        fig.tight_layout(rect=[0.015, 0.08, 1, 0.985], pad=0.9, h_pad=1.15, w_pad=0.95)
        base_name = f"CEC_{dim_label}_boxplot_overview"
        fig.savefig(os.path.join(out_dir, f"{base_name}.png"), dpi=300, bbox_inches="tight")
        plt.close(fig)

if __name__ == "__main__":
    pass

