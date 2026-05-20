import json
import math
import os
import re

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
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


def _extract_curves(runs):
    curves = []
    evals = []
    for run in runs:
        curve = run.get("convergence_curve", [])
        curve = [float(value) for value in curve if isinstance(value, (int, float)) and math.isfinite(value)]
        best_fitness = run.get("best_fitness")
        best_fitness = float(best_fitness) if isinstance(best_fitness, (int, float)) and math.isfinite(best_fitness) else None
        if curve and best_fitness is not None and best_fitness < min(curve):
            curve = curve + [best_fitness]
        if not curve:
            if best_fitness is None:
                continue
            curve = [best_fitness]
        elif best_fitness is not None:
            curve[-1] = min(curve[-1], best_fitness)
        if not curve:
            continue
        curves.append(np.minimum.accumulate(curve).tolist())
        evaluations_used = run.get("evaluations_used")
        if isinstance(evaluations_used, (int, float)) and math.isfinite(evaluations_used):
            evals.append(float(evaluations_used))
        else:
            evals.append(None)
    return curves, evals


def _curve_eval_budget(curve, eval_budget):
    if isinstance(eval_budget, (int, float)) and math.isfinite(eval_budget):
        return float(eval_budget)
    return len(curve) * 20


def _aggregate_plot_curve(curves, evals_list, representative=False, target="median"):
    if not curves:
        return None, None
    if representative:
        finals = np.array([curve[-1] for curve in curves], dtype=float)
        target_value = float(np.median(finals)) if target == "median" else float(np.mean(finals))
        best_index = min(
            range(len(curves)),
            key=lambda idx: (
                abs(curves[idx][-1] - target_value),
                _curve_eval_budget(curves[idx], evals_list[idx]),
                len(curves[idx]),
            ),
        )
        chosen_curve = np.array(curves[best_index], dtype=float)
        chosen_curve = np.minimum.accumulate(chosen_curve)
        return chosen_curve, _curve_eval_budget(chosen_curve, evals_list[best_index])
    max_algo_len = max(len(curve) for curve in curves)
    padded = []
    for curve in curves:
        if len(curve) < max_algo_len:
            curve = curve + [curve[-1]] * (max_algo_len - len(curve))
        padded.append(curve)
    aggregate_curve = np.median(np.array(padded), axis=0)
    aggregate_curve = np.minimum.accumulate(aggregate_curve)
    valid_evals = [value for value in evals_list if isinstance(value, (int, float)) and math.isfinite(value)]
    aggregate_evals = float(np.median(valid_evals)) if valid_evals else len(aggregate_curve) * 20
    return aggregate_curve, aggregate_evals


def _apply_curve_limits(ax, final_values, all_values):
    if not all_values:
        return
    min_val = min(all_values)
    max_val = max(all_values)
    if min_val > 0:
        ax.set_yscale("log")
        ax.set_ylabel("Best Fitness (Log Scale)")
        q90 = float(np.percentile(final_values, 90))
        lower = min_val * 0.92
        upper = max_val * 1.03
        if q90 > 0 and max_val > q90 * 80:
            upper = q90 * 12
        if lower < upper:
            ax.set_ylim(lower, upper)
        return
    non_zero_abs = [abs(value) for value in all_values if value != 0]
    linthresh = max(1e-6, float(np.percentile(non_zero_abs, 12))) if non_zero_abs else 1e-6
    ax.set_yscale("symlog", linthresh=linthresh)
    ax.set_ylabel("Best Fitness (SymLog Scale)")
    q05 = float(np.percentile(final_values, 5))
    q95 = float(np.percentile(final_values, 95))
    lower = min_val * 1.05 if min_val < 0 else min_val - linthresh
    upper = max_val * 1.05 if max_val > 0 else max_val * 0.95
    if q05 < 0 and min_val < q05 * 80:
        lower = q05 * 12
    if q95 > 0 and max_val > q95 * 80:
        upper = q95 * 12
    if lower < upper:
        ax.set_ylim(lower, upper)


def _problem_sort_key(problem_key):
    match = re.match(r"F(\d+)_(\d+D)", problem_key)
    if not match:
        return (problem_key, 0)
    return (match.group(2), int(match.group(1)))


def _display_label(label):
    label_map = {
        "L-ADE-CSA": "L-ADE-CSA",
        "LLM-DE-Direct": "LLM-DE-Dir",
        "LLM-SAEA": "LLM-SAEA",
    }
    return label_map.get(label, label)


ENGINEERING_COLORS = [
    "#4C78A8",
    "#F58518",
    "#54A24B",
    "#E45756",
    "#72B7B2",
    "#B279A2",
    "#FF9DA6",
    "#9D755D",
    "#BAB0AC",
    "#2E91E5",
    "#E15F99",
    "#1CA71C",
    "#FB0D0D",
    "#DA16FF",
    "#222A2A",
    "#B68100",
    "#750D86",
    "#EB663B",
]


CEC_STYLE_PRESETS = {
    "L-ADE-CSA": {"color": "#1F4E79", "linestyle": "-", "marker": "o"},
    "LLM-DE": {"color": "#D62728", "linestyle": "--", "marker": "s"},
    "LLM-DE-Direct": {"color": "#FF7F0E", "linestyle": "-.", "marker": "^"},
    "LLM-SAEA": {"color": "#9467BD", "linestyle": ":", "marker": "D"},
    "SHADE": {"color": "#2CA02C", "linestyle": (0, (5, 1.2)), "marker": "v"},
    "DE": {"color": "#8C564B", "linestyle": (0, (3, 1.2, 1.1, 1.2)), "marker": "P"},
    "PSO": {"color": "#E377C2", "linestyle": (0, (1.4, 1.1)), "marker": "X"},
    "HHO": {"color": "#17BECF", "linestyle": (0, (7, 1.5, 1.2, 1.5)), "marker": "<"},
    "GWO": {"color": "#7F7F7F", "linestyle": (0, (2.5, 1.0)), "marker": ">"},
}

CEC_FALLBACK_COLORS = [
    "#4C78A8",
    "#F58518",
    "#54A24B",
    "#E45756",
    "#72B7B2",
    "#B279A2",
    "#FF9DA6",
    "#9D755D",
    "#BAB0AC",
]

CEC_FALLBACK_LINESTYLES = [
    "-",
    "--",
    "-.",
    ":",
    (0, (5, 1.2)),
    (0, (3, 1.1, 1.0, 1.1)),
    (0, (1.5, 1.1)),
    (0, (7, 1.4, 1.2, 1.4)),
]

CEC_FALLBACK_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "<", ">", "h", "*"]


def _algorithm_style(algo, key, ordered_algorithms):
    if key.startswith("Eng_"):
        if algo == "L-ADE-CSA":
            return {"color": "#2F6DB2", "linestyle": "-", "marker": "o"}
        baseline_index = max(0, ordered_algorithms.index(algo) - 1)
        return {
            "color": ENGINEERING_COLORS[(baseline_index + 1) % len(ENGINEERING_COLORS)],
            "linestyle": "-",
            "marker": None,
        }

    preset = CEC_STYLE_PRESETS.get(algo)
    if preset:
        return dict(preset)

    extra_algorithms = [name for name in ordered_algorithms if name not in CEC_STYLE_PRESETS]
    extra_index = extra_algorithms.index(algo) if algo in extra_algorithms else 0
    return {
        "color": CEC_FALLBACK_COLORS[extra_index % len(CEC_FALLBACK_COLORS)],
        "linestyle": CEC_FALLBACK_LINESTYLES[extra_index % len(CEC_FALLBACK_LINESTYLES)],
        "marker": CEC_FALLBACK_MARKERS[extra_index % len(CEC_FALLBACK_MARKERS)],
    }


def _compact_problem_title(key, count):
    title = key.replace("_", " ")
    if key.startswith("Eng_"):
        title = title.replace("Pressure Vessel", "Pressure-Vessel")
        title = title.replace("Three Bar Truss", "Three-Bar Truss")
        title = title.replace("Step Cone Pulley", "Step-Cone Pulley")
        return f"{title} 鈥?{count} curves"
    return f"{title} ({count} curves)"


def _overview_problem_title(key):
    match = re.match(r"(F\d+)_(\d+D)", key)
    if match:
        return match.group(1)
    return key.replace("_", " ")


def _build_marker_positions(curve_length, marker_count=4):
    if curve_length <= 0:
        return None
    if curve_length == 1:
        return [0]
    marker_count = max(2, min(marker_count, curve_length))
    positions = np.linspace(0, curve_length - 1, marker_count, dtype=int).tolist()
    return sorted(set(positions))


def _engineering_highlight_algorithms(algo_records, top_k=4):
    if not algo_records:
        return set()
    ranked = sorted(algo_records, key=lambda item: (item["final"], item["algo"]))
    highlight = []
    for item in ranked:
        if item["algo"] == "L-ADE-CSA":
            highlight.append(item["algo"])
            break
    for item in ranked:
        if item["algo"] not in highlight:
            highlight.append(item["algo"])
        if len(highlight) >= top_k:
            break
    return set(highlight)


def _engineering_focus_algorithms(algo_records, baseline_top_k=5):
    if not algo_records:
        return []
    ranked = sorted(algo_records, key=lambda item: (item["final"], item["algo"]))
    focus = []
    if any(item["algo"] == "L-ADE-CSA" for item in ranked):
        focus.append("L-ADE-CSA")
    for item in ranked:
        if item["algo"] == "L-ADE-CSA":
            continue
        focus.append(item["algo"])
        if len(focus) >= baseline_top_k + 1:
            break
    return focus


def _spread_axis_positions(axis_positions, lower=0.08, upper=0.92, min_gap=0.06):
    if not axis_positions:
        return []
    pairs = sorted(enumerate(axis_positions), key=lambda item: item[1])
    adjusted = []
    for _, pos in pairs:
        pos = min(max(pos, lower), upper)
        if adjusted:
            pos = max(pos, adjusted[-1] + min_gap)
        adjusted.append(pos)
    overflow = adjusted[-1] - upper if adjusted else 0.0
    if overflow > 0:
        adjusted = [max(lower, pos - overflow) for pos in adjusted]
        for index in range(len(adjusted) - 2, -1, -1):
            adjusted[index] = min(adjusted[index], adjusted[index + 1] - min_gap)
        if adjusted[0] < lower:
            shift = lower - adjusted[0]
            adjusted = [min(upper, pos + shift) for pos in adjusted]
    result = [0.0] * len(axis_positions)
    for (original_index, _), pos in zip(pairs, adjusted):
        result[original_index] = pos
    return result


def _find_label_anchor_point(x_data, y_data):
    if x_data.size == 0 or y_data.size == 0:
        return None, None
    if x_data.size == 1:
        return float(x_data[0]), float(y_data[0])
    final_y = float(y_data[-1])
    abs_tol = max(1e-9, abs(final_y) * 1e-6)
    rel_tol = 1e-8
    anchor_index = len(y_data) - 1
    for idx in range(len(y_data) - 2, -1, -1):
        if not math.isclose(float(y_data[idx]), final_y, rel_tol=rel_tol, abs_tol=abs_tol):
            anchor_index = idx + 1
            break
    return float(x_data[anchor_index]), float(y_data[anchor_index])


def _add_right_edge_labels(ax, plotted_items, label_fontsize=6.6):
    if not plotted_items:
        return
    x_min, x_max = ax.get_xlim()
    x_range = x_max - x_min if x_max > x_min else max(1.0, abs(x_max))
    connector_x = x_max + x_range * 0.022
    text_x = x_max + x_range * 0.058
    ax.set_xlim(x_min, x_max + x_range * 0.135)

    label_records = []
    for algo, line in plotted_items:
        x_data = np.asarray(line.get_xdata(), dtype=float)
        y_data = np.asarray(line.get_ydata(), dtype=float)
        if x_data.size == 0 or y_data.size == 0:
            continue
        anchor_x, anchor_y = _find_label_anchor_point(x_data, y_data)
        end_x = float(x_data[-1])
        end_y = float(y_data[-1])
        axis_y = ax.transAxes.inverted().transform(ax.transData.transform((anchor_x, anchor_y)))[1]
        label_records.append(
            {
                "algo": algo,
                "color": line.get_color(),
                "anchor_x": anchor_x,
                "anchor_y": anchor_y,
                "end_x": end_x,
                "end_y": end_y,
                "axis_y": min(max(axis_y, 0.05), 0.95),
            }
        )

    adjusted_positions = _spread_axis_positions([record["axis_y"] for record in label_records], min_gap=0.065)
    for record, axis_y in zip(label_records, adjusted_positions):
        text_y = ax.transData.inverted().transform(ax.transAxes.transform((0.0, axis_y)))[1]
        connector_line = ax.plot(
            [record["anchor_x"], connector_x],
            [record["anchor_y"], text_y],
            color=record["color"],
            linewidth=0.86 if record["algo"] == "L-ADE-CSA" else 0.72,
            alpha=0.86,
            solid_capstyle="round",
            zorder=24,
            clip_on=False,
        )[0]
        connector_line.set_path_effects([pe.Stroke(linewidth=connector_line.get_linewidth() + 1.2, foreground="white"), pe.Normal()])
        text_artist = ax.text(
            text_x,
            text_y,
            _display_label(record["algo"]),
            color=record["color"],
            fontsize=label_fontsize,
            va="center",
            ha="left",
            fontweight="semibold" if record["algo"] == "L-ADE-CSA" else "normal",
            zorder=25,
            clip_on=False,
            bbox={
                "boxstyle": "round,pad=0.12",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.72,
            },
        )
        text_artist.set_path_effects([pe.withStroke(linewidth=1.5, foreground="white")])


def _plot_single_problem(
    ax,
    key,
    val,
    algorithm_order=None,
    show_legend=True,
    legend_mode="bottom",
    title_fontsize=10,
    axis_label_fontsize=8.6,
    tick_fontsize=8,
    safe_linewidth=2.9,
    baseline_linewidth=1.45,
    legend_fontsize=7.4,
    show_title=True,
    title_mode="full",
    engineering_mode="context",
    engineering_baseline_top_k=5,
    direct_label=False,
    emphasize_end_markers=False,
    sparse_markers=False,
):
    colors = ENGINEERING_COLORS if key.startswith("Eng_") else plt.cm.tab20.colors
    representative_mode = key.startswith("Eng_")
    baselines = val.get("baseline", {})
    safe_runs = val.get("safe", [])
    all_curves = []
    all_evals = []
    ordered_algorithms = _ordered_algorithms(safe_runs, baselines, algorithm_order=algorithm_order)

    for algo in ordered_algorithms:
        if algo == "L-ADE-CSA":
            curves, evals = _extract_curves(safe_runs)
        else:
            curves, evals = _extract_curves(baselines.get(algo, []))
        all_curves.extend(curves)
        all_evals.extend(value for value in evals if isinstance(value, (int, float)) and math.isfinite(value))

    if not all_curves:
        ax.set_axis_off()
        return []

    global_max_evals = max(all_evals) if all_evals else max(len(curve) for curve in all_curves) * 20
    final_values = []
    all_values = []
    algo_records = []

    for algo in ordered_algorithms:
        if algo == "L-ADE-CSA":
            curves, evals_list = _extract_curves(safe_runs)
        else:
            curves, evals_list = _extract_curves(baselines.get(algo, []))
        if not curves:
            continue
        plot_curve, plot_evals = _aggregate_plot_curve(
            curves,
            evals_list,
            representative=representative_mode,
            target="mean" if representative_mode else "median",
        )
        style = _algorithm_style(algo, key, ordered_algorithms)
        final_values.append(float(plot_curve[-1]))
        all_values.extend(float(value) for value in plot_curve)
        algo_records.append(
            {
                "algo": algo,
                "plot_curve": np.array(plot_curve, dtype=float),
                "plot_evals": float(plot_evals),
                "final": float(plot_curve[-1]),
                "style": style,
            }
        )

    focused_algorithms = set()
    if representative_mode and engineering_mode == "focused":
        focused_algorithms = set(_engineering_focus_algorithms(algo_records, baseline_top_k=engineering_baseline_top_k))
    highlighted_algorithms = _engineering_highlight_algorithms(algo_records, top_k=4) if representative_mode and engineering_mode != "focused" else set()
    highlight_styles = ["--", "-.", ":", (0, (3.4, 1.4, 1.1, 1.4))]
    plotted_items = []
    emphasized_count = 0

    for record in algo_records:
        algo = record["algo"]
        plot_curve = record["plot_curve"].copy()
        plot_evals = record["plot_evals"]
        x_axis = np.linspace(0, plot_evals, len(plot_curve))
        if plot_evals < global_max_evals * 0.99:
            x_axis = np.append(x_axis, global_max_evals)
            plot_curve = np.append(plot_curve, plot_curve[-1])

        if representative_mode:
            if engineering_mode == "focused" and algo not in focused_algorithms:
                continue
            if engineering_mode != "focused" and algo not in highlighted_algorithms:
                ax.plot(
                    x_axis,
                    plot_curve,
                    linewidth=max(0.7, baseline_linewidth * 0.75),
                    linestyle="-",
                    drawstyle="steps-post",
                    color="#C4CBD4",
                    alpha=0.55,
                    zorder=4,
                )
                continue

        if algo == "L-ADE-CSA":
            line_style = record["style"]["linestyle"]
            line_color = record["style"]["color"]
            line_width = safe_linewidth + (0.15 if representative_mode else 0.0)
            line_alpha = 1.0
            line_marker = record["style"]["marker"]
            zorder = 20
        else:
            line_style = highlight_styles[emphasized_count % len(highlight_styles)] if representative_mode else record["style"]["linestyle"]
            line_color = record["style"]["color"]
            line_width = baseline_linewidth + (0.35 if representative_mode else 0.0)
            line_alpha = 0.96 if representative_mode else 0.92
            line_marker = None if representative_mode else record["style"]["marker"]
            zorder = 14
            emphasized_count += 1

        (line,) = ax.plot(
            x_axis,
            plot_curve,
            label=algo,
            linewidth=line_width,
            linestyle=line_style,
            drawstyle="steps-post" if representative_mode else "default",
            color=line_color,
            alpha=line_alpha,
            zorder=zorder,
            marker=line_marker if emphasize_end_markers else None,
            markevery=(
                _build_marker_positions(len(plot_curve), marker_count=4)
                if sparse_markers and line_marker
                else ([-1] if emphasize_end_markers and line_marker else None)
            ),
            markersize=5.2 if algo == "L-ADE-CSA" else 4.6,
            markerfacecolor=line_color,
            markeredgecolor="white",
            markeredgewidth=0.45 if emphasize_end_markers and line_marker else 0.0,
        )
        stroke_width = line_width + (1.4 if algo == "L-ADE-CSA" else 0.9)
        line.set_path_effects([pe.Stroke(linewidth=stroke_width, foreground="white"), pe.Normal()])
        if representative_mode:
            ax.scatter(
                [x_axis[-1]],
                [plot_curve[-1]],
                s=18 if algo == "L-ADE-CSA" else 13,
                color=line_color,
                edgecolors="white",
                linewidths=0.45,
                zorder=zorder + 3,
            )
        plotted_items.append((algo, line))

    _apply_curve_limits(ax, final_values, all_values)
    if all_values and min(all_values) <= 0:
        ax.axhline(0, color="#8A8A8A", linewidth=0.8, alpha=0.45)
    if show_title:
        title_text = _compact_problem_title(key, len(plotted_items)) if title_mode == "full" else _overview_problem_title(key)
        ax.set_title(title_text, fontsize=title_fontsize, fontweight="semibold" if title_mode != "full" else None)
    ax.set_xlabel("Function Evaluations", fontsize=axis_label_fontsize)
    ax.set_ylabel(ax.get_ylabel(), fontsize=axis_label_fontsize)
    ax.tick_params(axis="both", labelsize=tick_fontsize)
    ax.grid(True, which="both", alpha=0.18 if key.startswith("Eng_") else 0.28)
    if representative_mode and direct_label:
        _add_right_edge_labels(ax, plotted_items, label_fontsize=max(6.0, axis_label_fontsize - 0.2))

    if show_legend:
        plotted_labels = [algo for algo, _ in plotted_items]
        missing_labels = [algo for algo in ordered_algorithms if algo not in plotted_labels]
        display_labels = [_display_label(algo) for algo in plotted_labels]
        if representative_mode:
            if engineering_mode == "focused":
                hidden_count = max(0, len(ordered_algorithms) - len(plotted_labels))
                status_note = f"proposed + top-{max(0, len(plotted_labels) - 1)} baselines"
                if hidden_count:
                    status_note += f" 路 {hidden_count} hidden in convergence"
            else:
                context_count = max(0, len(ordered_algorithms) - len(plotted_labels))
                status_note = f"top-{len(plotted_labels)} emphasized"
                if context_count:
                    status_note += f" 路 {context_count} context curves"
        else:
            status_note = f"{len(plotted_labels)}/{len(ordered_algorithms)} shown"
        if representative_mode:
            status_note += " 路 representative curve"
        if missing_labels:
            status_note += " 路 no data: " + ", ".join(_display_label(algo) for algo in missing_labels)
        if key.startswith("Eng_"):
            ax.text(
                0.985,
                0.985,
                status_note,
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=max(6.6, legend_fontsize - 0.2),
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "#D0D0D0", "alpha": 0.88},
            )
        legend_loc = "best"
        legend_bbox = None
        legend_title = None if key.startswith("Eng_") else status_note
        legend_frameon = False
        legend_framealpha = None
        if legend_mode == "bottom":
            legend_loc = "upper center"
            legend_bbox = (0.5, -0.17)
        elif legend_mode == "inside":
            legend_loc = "upper right"
            legend_bbox = (0.988, 0.988)
            legend_title = None
            legend_frameon = True
            legend_framealpha = 0.9
        legend = ax.legend(
            [handle for _, handle in plotted_items],
            display_labels,
            loc=legend_loc,
            bbox_to_anchor=legend_bbox,
            ncol=6 if key.startswith("Eng_") else (5 if len(plotted_labels) > 10 else 4 if len(plotted_labels) > 8 else 3 if len(plotted_labels) > 4 else 2),
            fontsize=legend_fontsize,
            frameon=legend_frameon,
            framealpha=legend_framealpha,
            handlelength=1.8,
            handletextpad=0.35,
            columnspacing=0.75,
            labelspacing=0.28,
            borderaxespad=0.0 if legend_mode == "bottom" else 0.18,
            title=legend_title,
            title_fontsize=max(7.0, legend_fontsize),
        )
        if legend_mode == "inside":
            legend.get_frame().set_facecolor("white")
            legend.get_frame().set_edgecolor("#D8DDE5")
            legend.get_frame().set_linewidth(0.8)
        legend._legend_box.align = "left"
    return plotted_items

def plot_convergence(json_path: str, out_dir: str, algorithm_order=None):
    with open(json_path, "r", encoding="utf-8") as fp:
        data = json.load(fp)
    os.makedirs(out_dir, exist_ok=True)

    for key, val in data.items():
        if key.startswith("Eng_"):
            fig, ax = plt.subplots(figsize=(9.6, 3.3), dpi=320)
        else:
            fig, ax = plt.subplots(figsize=(10.35, 5.0), dpi=320)
        plotted_items = _plot_single_problem(
            ax,
            key,
            val,
            algorithm_order=algorithm_order,
            show_legend=True,
            legend_mode="bottom" if key.startswith("Eng_") else "inside",
            legend_fontsize=6.55 if key.startswith("Eng_") else 6.7,
            title_fontsize=10 if key.startswith("Eng_") else 9.2,
            show_title=not key.startswith("Eng_"),
            baseline_linewidth=1.1 if key.startswith("Eng_") else 1.45,
            safe_linewidth=2.05 if key.startswith("Eng_") else 2.9,
            axis_label_fontsize=7.6 if key.startswith("Eng_") else 8.0,
            tick_fontsize=7.0 if key.startswith("Eng_") else 7.3,
            emphasize_end_markers=not key.startswith("Eng_"),
        )
        if not plotted_items:
            plt.close(fig)
            print(f"Skipping {key}: No convergence curves found.")
            continue
        if key.startswith("Eng_"):
            fig.subplots_adjust(left=0.09, right=0.995, top=0.985, bottom=0.28)
        else:
            fig.tight_layout(rect=[0.01, 0.01, 0.997, 0.992], pad=0.38)
        fig.savefig(os.path.join(out_dir, f"{key}_convergence.png"), dpi=320, bbox_inches="tight", pad_inches=0.02)
        fig.savefig(os.path.join(out_dir, f"{key}_convergence.pdf"), bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
        print(f"Saved convergence plot for {key}")


def plot_convergence_overview(json_path: str, out_dir: str, algorithm_order=None):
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
        fig, axes = plt.subplots(3, 4, figsize=(22.4, 14.6), dpi=320)
        axes = axes.flatten()
        legend_handles = {}

        for index, key in enumerate(keys):
            ax = axes[index]
            plotted_items = _plot_single_problem(
                ax,
                key,
                data[key],
                algorithm_order=algorithm_order,
                show_legend=False,
                title_fontsize=13.2,
                axis_label_fontsize=10.0,
                tick_fontsize=8.9,
                safe_linewidth=3.0,
                baseline_linewidth=1.9,
                title_mode="overview",
                emphasize_end_markers=True,
                sparse_markers=True,
            )
            if index % 4 != 0:
                ax.set_ylabel("")
            if index < 8:
                ax.set_xlabel("")
            ax.tick_params(axis="both", labelsize=8.9, width=0.9)
            for spine in ax.spines.values():
                spine.set_alpha(0.55)
            for algo, handle in plotted_items:
                if algo not in legend_handles:
                    legend_handles[algo] = handle

        for ax in axes[len(keys):]:
            ax.set_axis_off()

        if legend_handles:
            ordered_labels = [algo for algo in (algorithm_order or ALGO_ORDER) if algo in legend_handles]
            extra_labels = [algo for algo in legend_handles if algo not in ordered_labels]
            final_labels = ordered_labels + extra_labels
            display_labels = [_display_label(label) for label in final_labels]
            fig.legend(
                [legend_handles[label] for label in final_labels],
                display_labels,
                loc="center left",
                bbox_to_anchor=(0.845, 0.5),
                ncol=1,
                fontsize=12.2,
                frameon=True,
                handlelength=3.2,
                columnspacing=1.0,
                labelspacing=0.78,
                borderpad=0.7,
                fancybox=False,
                title="Algorithms",
                title_fontsize=13.2,
            )
            legend = fig.legends[-1]
            legend.get_frame().set_facecolor("white")
            legend.get_frame().set_edgecolor("#D6DCE5")
            legend.get_frame().set_linewidth(0.9)
            legend._legend_box.align = "left"

        fig.suptitle(f"CEC 2022 {dim_label} Convergence Overview", fontsize=18, fontweight="bold", y=0.995)
        fig.tight_layout(rect=[0.02, 0.04, 0.83, 0.95], pad=1.1, h_pad=1.3, w_pad=1.05)
        base_name = f"CEC_{dim_label}_convergence_overview"
        fig.savefig(os.path.join(out_dir, f"{base_name}.png"), dpi=320, bbox_inches="tight")
        fig.savefig(os.path.join(out_dir, f"{base_name}.pdf"), bbox_inches="tight")
        plt.close(fig)
        print(f"Saved convergence overview for {dim_label}")

def plot_box(json_path: str, out_dir: str, algorithm_order=None):
    """
    Plots boxplots for all problems.
    """
    with open(json_path, "r", encoding="utf-8") as fp:
        data = json.load(fp)
    os.makedirs(out_dir, exist_ok=True)
    
    for key, val in data.items():
        all_fitness = []
        labels = []
        
        safe_runs = val.get("safe", [])
        baselines = val.get("baseline", {})
        
        ordered_algorithms = _ordered_algorithms(safe_runs, baselines, algorithm_order=algorithm_order)
        
        for algo in ordered_algorithms:
            if algo == "L-ADE-CSA":
                f = [r.get("best_fitness", 1e15) for r in safe_runs if r.get("best_fitness") is not None]
            else:
                f = [r.get("best_fitness", 1e15) for r in baselines.get(algo, []) if r.get("best_fitness") is not None]
            if f:
                all_fitness.append(f)
                labels.append(algo)
            
        if not all_fitness:
            continue
            
        plt.figure(figsize=(max(10, 0.5 * len(labels) + 2), 6), dpi=200)
        plt.boxplot(all_fitness, labels=labels)
        
        # Use log scale if values are all positive and large
        min_f = min(min(f) for f in all_fitness)
        if min_f > 0:
            plt.yscale('log')
            
        plt.title(f"Performance Comparison on {key}")
        plt.ylabel("Best Fitness")
        plt.xticks(rotation=45, ha='right')
        plt.grid(True, which="both", alpha=0.3)
        plt.tight_layout()
        
        plt.savefig(os.path.join(out_dir, f"{key}_boxplot.png"))
        plt.close()
        print(f"Saved boxplot for {key}")

if __name__ == "__main__":
    json_path = r"e:\postgraduate\second year\large language model\safe_llm_saea\engineering_results\engineering_results.json"
    out_dir = r"e:\postgraduate\second year\large language model\safe_llm_saea\engineering_results\Final_Engineering_Plots"
    plot_convergence(json_path, out_dir)
    plot_box(json_path, out_dir)

