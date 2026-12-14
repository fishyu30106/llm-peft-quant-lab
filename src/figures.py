"""Publication-quality figures for the experiment report.

Every panel is drawn directly from the artifacts under ``results/``. Accuracy
panels carry percentile-bootstrap 95% CIs; latency panels carry +/-1 standard
deviation over the timed benchmark iterations. Colors follow the Okabe-Ito
colorblind-safe palette, with the color encoding the model family and the
marker / line style separating variants within a family.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.analyze_and_plot import (  # noqa: E402
    CI_ALPHA,
    ERROR_CATEGORIES,
    EVAL_EXPS,
    REFERENCE_EXP,
    SHORT_LABELS,
    TRAIN_EXPS,
    build_summary,
    correctness_vector,
    is_correct,
    is_strict_correct,
    pred_map,
)
from src.stats import BootstrapResampler  # noqa: E402

# Okabe-Ito palette.
C_BLUE = "#0072B2"
C_SKY = "#56B4E9"
C_GREEN = "#009E73"
C_ORANGE = "#E69F00"
C_VERMILION = "#D55E00"
C_PURPLE = "#CC79A7"
C_GREY = "#8C8C8C"
C_BLACK = "#1A1A1A"
INK = "#1A1A1A"

ERROR_COLORS = {
    "hard_truncation": C_VERMILION,
    "repetition_loop": C_ORANGE,
    "format_failure": C_SKY,
    "reasoning_or_arithmetic_error": C_BLUE,
}
ERROR_LABELS = {
    "hard_truncation": "Hard truncation (384-token budget)",
    "repetition_loop": "Repetition loop",
    "format_failure": "Format failure (no answer marker)",
    "reasoning_or_arithmetic_error": "Reasoning / arithmetic error",
}

# color, marker, linestyle
MODEL_STYLE: Dict[str, Tuple[str, str, str]] = {
    "base_bf16_0shot": (C_GREY, "o", "-"),
    "base_bf16_4shot": (C_BLACK, "s", "-"),
    "lora_r16_bf16": (C_BLUE, "o", "-"),
    "lora_r16_bf16_merged": (C_BLUE, "o", "-"),
    "lora_r16_fp16_merged": (C_SKY, "v", "-"),
    "lora_r16_bf16_unmerged": (C_GREEN, "D", "-"),
    "lora_r8_bf16": (C_GREEN, "D", "--"),  # dashed: its loss curve nearly coincides with LoRA r16
    "lora_r8_bf16_merged": (C_GREEN, "D", "-"),
    "lora_r16_int8_t6": (C_ORANGE, "s", "-"),
    "lora_r16_int8_t0": (C_ORANGE, "P", "--"),
    "qlora_r16_nf4dq": (C_PURPLE, "^", "-"),
    "lora_r16_int4_nf4_dq": (C_PURPLE, "v", ":"),
    "lora_r16_int4_nf4": (C_PURPLE, "X", "--"),
    "lora_r16_int4_fp4": (C_VERMILION, "*", "-"),
}

FIG2_ORDER = [
    "base_bf16_0shot",
    "base_bf16_4shot",
    "lora_r8_bf16_merged",
    "lora_r16_bf16_merged",
    "qlora_r16_nf4dq",
]
FIG3_ORDER = [
    "lora_r16_bf16_merged",
    "lora_r16_int8_t6",
    "lora_r16_int8_t0",
    "qlora_r16_nf4dq",
    "lora_r16_int4_nf4_dq",
    "lora_r16_int4_nf4",
    "lora_r16_int4_fp4",
]
BENCH_EXPS = [
    "lora_r16_bf16_merged",
    "lora_r16_bf16_unmerged",
    "lora_r16_fp16_merged",
    "lora_r16_int8_t6",
    "lora_r16_int8_t0",
    "lora_r16_int4_nf4_dq",
    "lora_r16_int4_fp4",
    "qlora_r16_nf4dq",
]
FIG6_EXPS = ["lora_r16_bf16_merged", "lora_r16_bf16_unmerged", "qlora_r16_nf4dq"]

FIGURE_SPECS = [
    ("fig1_training_curves.png", "fig1"),
    ("fig2_peft_vram_speed_tradeoff.png", "fig2"),
    ("fig3_quant_pareto_frontier.png", "fig3"),
    ("fig4_roofline_latency_throughput.png", "fig4"),
    ("fig5_error_taxonomy_flips.png", "fig5"),
    ("fig6_adapter_merge_overhead.png", "fig6"),
]


# ---------------------------------------------------------------------------
# Styling helpers
# ---------------------------------------------------------------------------
def style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 300,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 9.5,
            "axes.titlesize": 10,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "axes.edgecolor": "#333333",
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linewidth": 0.6,
            "grid.color": "#7F7F7F",
            "axes.axisbelow": True,
            "xtick.color": "#333333",
            "ytick.color": "#333333",
            "text.color": INK,
            "axes.labelcolor": INK,
            "legend.frameon": False,
            "lines.linewidth": 1.7,
            "lines.markersize": 5.5,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.06,
            "errorbar.capsize": 2.5,
            "mathtext.fontset": "dejavusans",
        }
    )


def _panel(ax, letter: str, title: str) -> None:
    ax.set_title(f"({letter}) {title}", loc="left", fontweight="bold")


def _label(name: str) -> str:
    return SHORT_LABELS.get(name, name)


def _style_of(exp: str) -> Tuple[str, str, str]:
    return MODEL_STYLE.get(exp, (C_GREY, "o", "-"))


def _handles(exps: Sequence[str]) -> List[Line2D]:
    handles: List[Line2D] = []
    for exp in exps:
        color, marker, ls = _style_of(exp)
        handles.append(
            Line2D([0], [0], color=color, marker=marker, linestyle=ls, markersize=6, linewidth=1.8, label=_label(exp))
        )
    return handles


def _line(
    ax,
    xs: Sequence[float],
    ys: Sequence[float],
    exp: str,
    yerr: Optional[Sequence[float]] = None,
    label: Optional[str] = None,
) -> None:
    color, marker, ls = _style_of(exp)
    kw: Dict[str, Any] = dict(
        color=color, marker=marker, linestyle=ls, label=label,
        markeredgecolor="white", markeredgewidth=0.6, capsize=2.5, elinewidth=0.9,
    )
    if yerr is not None and any(v for v in yerr):
        ax.errorbar(xs, ys, yerr=yerr, **kw)
    else:
        ax.plot(xs, ys, **{k: v for k, v in kw.items() if k not in ("capsize", "elinewidth")})


def _bar_labels(ax, bars, fmt: str = "{:.1f}", size: float = 7.8, dy: float = 2.5) -> None:
    for bar in bars:
        h = bar.get_height()
        ax.annotate(
            fmt.format(h), (bar.get_x() + bar.get_width() / 2.0, h),
            xytext=(0, dy), textcoords="offset points", ha="center", va="bottom", fontsize=size, color=INK,
        )


def _save(fig, path: Path) -> None:
    fig.savefig(path)
    plt.close(fig)


def _no_data(ax, message: str = "No data available") -> None:
    ax.text(0.5, 0.5, message, ha="center", va="center", transform=ax.transAxes, color=C_GREY)
    ax.set_xticks([])
    ax.set_yticks([])


def _dedupe_history(history: Sequence[Dict[str, Any]], key: str) -> Tuple[List[int], List[float]]:
    by_step: Dict[int, float] = {}
    for h in history or []:
        step, value = h.get("step"), h.get(key)
        if isinstance(step, (int, float)) and isinstance(value, (int, float)):
            by_step[int(step)] = float(value)  # the final evaluate() logs the last step twice
    steps = sorted(by_step)
    return steps, [by_step[s] for s in steps]


def _accuracy_ci(
    res, boot: BootstrapResampler, indices: Sequence[int], exp: str, predicate: Callable
) -> Tuple[float, float, float]:
    """Point estimate and percentile-bootstrap CI bounds, in percent."""
    vec = correctness_vector(pred_map(res.preds(exp)), indices, predicate)
    ci = boot.mean_ci(vec, CI_ALPHA)
    return 100.0 * ci["mean"], 100.0 * ci["lower"], 100.0 * ci["upper"]


def _yerr(mean: float, lo: float, hi: float) -> List[List[float]]:
    return [[max(mean - lo, 0.0)], [max(hi - mean, 0.0)]]


# ---------------------------------------------------------------------------
# Figure 1: training dynamics
# ---------------------------------------------------------------------------
def fig1_training_curves(res, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), layout="constrained")
    panels = (
        ("loss_history", "loss", "a", "Training loss", "Cross-entropy loss"),
        ("eval_history", "eval_loss", "b", "Validation loss", "Cross-entropy loss"),
    )
    for ax, (history_key, value_key, letter, title, ylabel) in zip(axes, panels):
        plotted = False
        for exp in TRAIN_EXPS:
            steps, values = _dedupe_history((res.train(exp) or {}).get(history_key), value_key)
            if steps:
                _line(ax, steps, values, exp, label=_label(exp))
                plotted = True
        if not plotted:
            _no_data(ax, "No loss history available")
            continue
        ax.set_xlabel("Optimizer step")
        ax.set_ylabel(ylabel)
        ax.set_xlim(left=0)
        ax.margins(y=0.12)
        _panel(ax, letter, title)
        ax.legend(loc="upper right")
    _save(fig, path)


# ---------------------------------------------------------------------------
# Figure 2: PEFT memory / speed / accuracy / inference memory
# ---------------------------------------------------------------------------
def fig2_peft_vram_speed(res, boot: Optional[BootstrapResampler], indices: Sequence[int], path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.8), layout="constrained")
    tm = build_summary(res, None, indices)["summary_metrics"]["table1_peft_training"]
    w = 0.36

    # (a) Training memory
    ax = axes[0, 0]
    pre = [tm[e]["pre_train_vram_gib"] or 0 for e in TRAIN_EXPS]
    peak = [tm[e]["peak_train_vram_gib"] or 0 for e in TRAIN_EXPS]
    x = np.arange(len(TRAIN_EXPS))
    colors = [_style_of(e)[0] for e in TRAIN_EXPS]
    b1 = ax.bar(x - w / 2, pre, w, color=colors, alpha=0.45, edgecolor="white")
    b2 = ax.bar(x + w / 2, peak, w, color=colors, edgecolor="white")
    _bar_labels(ax, b1, "{:.2f}")
    _bar_labels(ax, b2, "{:.2f}")
    ax.set_xticks(x, [_label(e) for e in TRAIN_EXPS])
    ax.set_ylabel("GPU memory (GiB)")
    ax.set_ylim(0, max(peak + [1]) * 1.22)
    ax.legend(
        handles=[
            Patch(facecolor=C_GREY, alpha=0.45, label="Weights after load"),
            Patch(facecolor=C_GREY, label="Peak during training"),
        ],
        loc="upper left",
    )
    _panel(ax, "a", "Training memory (batch 8, gradient checkpointing)")

    # (b) Throughput, wall time annotated on the tick labels
    ax = axes[0, 1]
    tps = [tm[e]["tokens_per_sec"] or 0 for e in TRAIN_EXPS]
    wall = [tm[e]["wall_time_min"] or 0 for e in TRAIN_EXPS]
    bars = ax.bar(x, tps, 0.58, color=colors, edgecolor="white")
    _bar_labels(ax, bars, "{:.0f}")
    ax.set_xticks(x, [f"{_label(e)}\n{v:.1f} min" for e, v in zip(TRAIN_EXPS, wall)])
    ax.set_ylabel("Training throughput (tokens/s)")
    ax.set_ylim(0, max(tps + [1]) * 1.16)
    _panel(ax, "b", "Training throughput and wall time (1 epoch)")

    # (c) GSM8K accuracy with bootstrap 95% CIs
    ax = axes[1, 0]
    exps = [e for e in FIG2_ORDER if res.metrics(e)]
    if boot is None or not exps or not indices:
        _no_data(ax, "No evaluation data available")
    else:
        x = np.arange(len(exps))
        for i, exp in enumerate(exps):
            color = _style_of(exp)[0]
            for predicate, off, face in ((is_correct, -0.18, color), (is_strict_correct, 0.18, "white")):
                mean, lo, hi = _accuracy_ci(res, boot, indices, exp, predicate)
                ax.errorbar(
                    [x[i] + off], [mean], yerr=_yerr(mean, lo, hi), fmt="o", color=color,
                    markerfacecolor=face, markersize=6.5, elinewidth=1.0, capsize=2.5,
                )
        ax.set_xticks(x, [_label(e) for e in exps])
        ax.set_xlim(-0.6, len(exps) - 0.4)
        ax.set_ylim(0, 100)
        ax.set_ylabel("GSM8K test accuracy (%)")
        ax.legend(
            handles=[
                Line2D([0], [0], color=INK, marker="o", linestyle="none", markersize=6.5, label="Exact match"),
                Line2D([0], [0], color=INK, marker="o", markerfacecolor="white", linestyle="none", markersize=6.5, label="Strict (requires ####)"),
            ],
            loc="lower left",
        )
    _panel(ax, "c", f"GSM8K accuracy (n = {len(indices):,}; 95% bootstrap CI)")

    # (d) Inference memory
    ax = axes[1, 1]
    load_v = [res.load_vram(e) or 0 for e in exps]
    peak_v = [res.inference_vram(e) or 0 for e in exps]
    ex = np.arange(len(exps))
    colors = [_style_of(e)[0] for e in exps]
    bl1 = ax.bar(ex - w / 2, load_v, w, color=colors, alpha=0.45, edgecolor="white")
    bl2 = ax.bar(ex + w / 2, peak_v, w, color=colors, edgecolor="white")
    _bar_labels(ax, bl1, "{:.2f}")
    _bar_labels(ax, bl2, "{:.2f}")
    ax.set_xticks(ex, [_label(e) for e in exps])
    ax.set_ylabel("GPU memory (GiB)")
    ax.set_ylim(0, max(peak_v + [1]) * 1.22)
    ax.legend(
        handles=[
            Patch(facecolor=C_GREY, alpha=0.45, label="Weights after load"),
            Patch(facecolor=C_GREY, label="Peak during GSM8K generation"),
        ],
        loc="upper left",
    )
    _panel(ax, "d", "Inference memory (GSM8K generation)")
    _save(fig, path)


# ---------------------------------------------------------------------------
# Figure 3: quantization Pareto frontier
# ---------------------------------------------------------------------------
def fig3_quant_pareto(res, boot: Optional[BootstrapResampler], indices: Sequence[int], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.9), layout="constrained")
    exps = [e for e in FIG3_ORDER if res.load_vram(e) is not None and res.metrics(e)]
    # Hand-tuned label offsets (points, dx, dy) so that no two labels overlap.
    em_offsets = {
        "lora_r16_bf16_merged": (-11, 5),
        "lora_r16_int8_t6": (11, 3),
        "lora_r16_int8_t0": (11, -11),
        "qlora_r16_nf4dq": (-10, 7),
        "lora_r16_int4_nf4_dq": (-10, -4),
        "lora_r16_int4_nf4": (11, -12),
        "lora_r16_int4_fp4": (11, -3),
    }
    ppl_offsets = {
        "lora_r16_bf16_merged": (11, -3),
        "lora_r16_int8_t6": (11, 3),
        "lora_r16_int8_t0": (11, -11),
        "qlora_r16_nf4dq": (-10, -11),
        "lora_r16_int4_nf4_dq": (-10, 9),
        "lora_r16_int4_nf4": (11, -5),
        "lora_r16_int4_fp4": (11, -3),
    }

    ax = axes[0]
    if boot is None or not exps or not indices:
        _no_data(ax)
    else:
        for exp in exps:
            mean, lo, hi = _accuracy_ci(res, boot, indices, exp, is_correct)
            color, marker, _ = _style_of(exp)
            ax.errorbar(
                [res.load_vram(exp)], [mean], yerr=_yerr(mean, lo, hi), fmt=marker, color=color,
                markersize=9, capsize=3, elinewidth=1.1, markeredgecolor="white", markeredgewidth=0.8,
            )
            dx, dy = em_offsets.get(exp, (10, 4))
            ax.annotate(
                f"{_label(exp)}  {mean:.1f}%", (res.load_vram(exp), mean), xytext=(dx, dy),
                textcoords="offset points", fontsize=8.3, ha="right" if dx < 0 else "left", va="center",
            )
    ax.set_xlim(0.9, 6.7)
    ax.set_ylim(52, 76)
    ax.set_xlabel("Model memory after load (GiB)")
    ax.set_ylabel("GSM8K exact match (%)")
    _panel(ax, "a", "Accuracy vs. model memory (95% bootstrap CI)")

    ax = axes[1]
    plotted = False
    for exp in exps:
        lv, ppl = res.load_vram(exp), res.ppl_value(exp)
        if lv is None or ppl is None:
            continue
        color, marker, _ = _style_of(exp)
        ax.plot([lv], [ppl], marker=marker, color=color, markersize=9, linestyle="none", markeredgecolor="white", markeredgewidth=0.8)
        dx, dy = ppl_offsets.get(exp, (10, 4))
        ax.annotate(
            f"{_label(exp)}  {ppl:.2f}", (lv, ppl), xytext=(dx, dy), textcoords="offset points",
            fontsize=8.3, ha="right" if dx < 0 else "left", va="center",
        )
        plotted = True
    if not plotted:
        _no_data(ax)
    ax.set_xlim(0.9, 6.7)
    ax.set_ylim(7.3, 9.9)
    ax.set_xlabel("Model memory after load (GiB)")
    ax.set_ylabel("WikiText-2 perplexity (lower is better)")
    _panel(ax, "b", "Perplexity vs. model memory")
    _save(fig, path)


# ---------------------------------------------------------------------------
# Figure 4: prefill / decode latency, throughput, roofline bandwidth
# ---------------------------------------------------------------------------
def fig4_roofline(res, path: Path) -> None:
    exps = [e for e in BENCH_EXPS if res.bench(e)]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), layout="constrained")
    lengths = sorted({p["prompt_len"] for e in exps for p in (res.bench(e) or {}).get("prefill", []) if isinstance(p, dict)})
    batches = sorted({d["batch_size"] for e in exps for d in (res.bench(e) or {}).get("decode", []) if isinstance(d, dict)})

    # (a) TTFT vs prompt length (categorical x)
    ax = axes[0, 0]
    plotted = False
    xpos = list(range(len(lengths)))
    for exp in exps:
        if any(res.ttft(exp, L) is None for L in lengths):
            continue
        _line(ax, xpos, [res.ttft(exp, L) for L in lengths], exp, yerr=[res.ttft_std(exp, L) or 0 for L in lengths], label=_label(exp))
        plotted = True
    if not plotted:
        _no_data(ax)
    ax.set_xticks(xpos, [str(v) for v in lengths])
    ax.set_xlabel("Prompt length (tokens)")
    ax.set_ylabel("Time to first token (ms)")
    ax.set_ylim(bottom=0)
    ax.margins(y=0.08)
    _panel(ax, "a", "Prefill: time to first token (batch 1)")

    # (b) TPOT vs batch size
    ax = axes[0, 1]
    plotted = False
    xpos = list(range(len(batches)))
    for exp in exps:
        if any(res.tpot(exp, b) is None for b in batches):
            continue
        _line(ax, xpos, [res.tpot(exp, b) for b in batches], exp, yerr=[res.tpot_std(exp, b) or 0 for b in batches], label=_label(exp))
        plotted = True
    if not plotted:
        _no_data(ax)
    ax.set_xticks(xpos, [str(v) for v in batches])
    ax.set_xlabel("Decode batch size")
    ax.set_ylabel("Time per output token (ms)")
    ax.set_ylim(bottom=0)
    ax.margins(y=0.08)
    _panel(ax, "b", "Decode: time per output token (256 prompt + 128 new tokens)")

    # (c) Decode throughput vs batch size
    ax = axes[1, 0]
    plotted = False
    for exp in exps:
        if any(res.throughput(exp, b) is None for b in batches):
            continue
        _line(ax, xpos, [res.throughput(exp, b) for b in batches], exp, label=_label(exp))
        plotted = True
    if not plotted:
        _no_data(ax)
    ax.set_xticks(xpos, [str(v) for v in batches])
    ax.set_xlabel("Decode batch size")
    ax.set_ylabel("Decode throughput (tokens/s)")
    ax.set_ylim(bottom=0)
    ax.margins(y=0.08)
    _panel(ax, "c", "Decode throughput scaling")

    # (d) Effective bandwidth at batch 1
    ax = axes[1, 1]
    bw_exps = [e for e in exps if res.bandwidth(e, 1) is not None]
    if not bw_exps:
        _no_data(ax)
    else:
        xpos = np.arange(len(bw_exps))
        vals = [res.bandwidth(e, 1) for e in bw_exps]
        bars = ax.bar(xpos, vals, 0.62, color=[_style_of(e)[0] for e in bw_exps], edgecolor="white")
        for bar, exp in zip(bars, bw_exps):
            ax.annotate(
                f"{bar.get_height():.0f}\n({res.bw_pct(exp, 1):.0f}%)",
                (bar.get_x() + bar.get_width() / 2.0, bar.get_height()), xytext=(0, 3),
                textcoords="offset points", ha="center", va="bottom", fontsize=7.6, color=INK,
            )
        ax.axhline(300.0, color=C_GREY, lw=0.9, ls="--")
        ax.annotate("L4 nominal peak 300 GB/s", (len(bw_exps) - 0.5, 300.0), xytext=(0, 3), textcoords="offset points", ha="right", va="bottom", fontsize=7.6, color=C_GREY)
        ax.set_xticks(xpos, [_label(e) for e in bw_exps], rotation=20, ha="right")
        ax.set_ylabel("Effective memory bandwidth (GB/s)")
        ax.set_ylim(0, 340)
        _panel(ax, "d", "Decode roofline at batch 1 (weights + GQA KV cache per step)")
    fig.legend(handles=_handles(exps), loc="outside lower center", ncol=4)
    _save(fig, path)


# ---------------------------------------------------------------------------
# Figure 5: error taxonomy and paired flips
# ---------------------------------------------------------------------------
def fig5_error_taxonomy(res, error_payload: Dict[str, Any], path: Path) -> None:
    per_model = error_payload["per_model"]
    flips = error_payload["pairwise_flips"]
    order = [e for e in EVAL_EXPS if e in per_model]
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.6), layout="constrained", gridspec_kw={"width_ratios": [1.0, 1.05]})

    # (a) Mutually exclusive error taxonomy
    ax = axes[0]
    ypos = np.arange(len(order))
    left = np.zeros(len(order))
    for cat in ERROR_CATEGORIES:
        vals = np.array([per_model[e]["taxonomy_counts"].get(cat, 0) for e in order], dtype=float)
        ax.barh(ypos, vals, left=left, height=0.68, color=ERROR_COLORS[cat], edgecolor="white", linewidth=0.5, label=ERROR_LABELS[cat])
        for y, v, x_left in zip(ypos, vals, left):
            if v >= 14:
                ax.text(x_left + v / 2, y, f"{int(v)}", ha="center", va="center", fontsize=7.2, color="white")
        left += vals
    for y, total in zip(ypos, left):
        ax.text(total + 4, y, f"{int(total)}", va="center", ha="left", fontsize=7.8, color=INK)
    ax.set_yticks(ypos, [_label(e) for e in order])
    ax.invert_yaxis()
    ax.set_xlabel("Incorrect predictions (count; n = 1,319 per model)")
    ax.set_xlim(0, max(left) * 1.1)
    ax.grid(axis="y", visible=False)
    _panel(ax, "a", "Error taxonomy (mutually exclusive)")
    handles_a, labels_a = ax.get_legend_handles_labels()
    fig.legend(handles_a, labels_a, loc="outside lower left", ncol=2, fontsize=7.6)

    # (b) Paired flips vs the BF16 merged reference
    ax = axes[1]
    flip_exps = [e for e in order if e != REFERENCE_EXP and f"{e}_vs_{REFERENCE_EXP}" in flips]
    ypos = np.arange(len(flip_exps))
    a_only = [flips[f"{e}_vs_{REFERENCE_EXP}"]["a_only_correct"] for e in flip_exps]
    b_only = [flips[f"{e}_vs_{REFERENCE_EXP}"]["b_only_correct"] for e in flip_exps]
    ax.barh(ypos, [-v for v in a_only], height=0.68, color=C_BLUE, edgecolor="white", linewidth=0.5, label="Reference (BF16 merged) only")
    ax.barh(ypos, b_only, height=0.68, color=C_ORANGE, edgecolor="white", linewidth=0.5, label="Other model only")
    for y, a_v, b_v, exp in zip(ypos, a_only, b_only, flip_exps):
        ax.text(-a_v - 5, y, str(a_v), va="center", ha="right", fontsize=7.6, color=INK)
        p = flips[f"{exp}_vs_{REFERENCE_EXP}"]["mcnemar_exact_p_two_sided"]
        ax.text(b_v + 5, y, f"{b_v}   p = {_fmt_p(p)}", va="center", ha="left", fontsize=7.6, color=INK)
    ax.axvline(0, color="#333333", lw=0.8)
    ax.set_yticks(ypos, [_label(e) for e in flip_exps])
    ax.invert_yaxis()
    ax.set_xlabel("Examples answered correctly by exactly one model")
    ax.grid(axis="y", visible=False)
    _panel(ax, "b", "Paired flips vs. BF16 merged (exact McNemar p)")
    handles_b, labels_b = ax.get_legend_handles_labels()
    fig.legend(handles_b, labels_b, loc="outside lower right", ncol=1, fontsize=7.6)
    _save(fig, path)


def _fmt_p(p: Optional[float]) -> str:
    if p is None:
        return "N/A"
    return f"{p:.1e}" if p < 1e-3 else f"{p:.3f}"


# ---------------------------------------------------------------------------
# Figure 6: adapter merge overhead
# ---------------------------------------------------------------------------
def fig6_merge_overhead(res, boot: Optional[BootstrapResampler], indices: Sequence[int], path: Path) -> None:
    exps = [e for e in FIG6_EXPS if res.metrics(e)]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.4), layout="constrained")
    x = np.arange(len(exps))
    colors = [_style_of(e)[0] for e in exps]

    def bars(ax, values: List[Optional[float]], errs: Optional[List[Optional[float]]], letter: str, title: str, ylabel: str, fmt: str, ylim_top: float) -> None:
        vals = [v or 0 for v in values]
        yerr = ([e or 0 for e in errs] if errs is not None else None)
        container = ax.bar(x, vals, 0.58, color=colors, edgecolor="white", yerr=yerr, capsize=3, error_kw=dict(elinewidth=0.9, ecolor=INK))
        _bar_labels(ax, container, fmt, dy=6 if errs is not None else 2.5)
        ax.set_xticks(x, [_label(e) for e in exps])
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, ylim_top)
        _panel(ax, letter, title)

    bars(axes[0, 0], [res.ttft(e, 512) for e in exps], [res.ttft_std(e, 512) for e in exps], "a", "Prefill: time to first token at 512 tokens", "TTFT (ms)", "{:.1f}", 330)
    bars(axes[0, 1], [res.tpot(e, 1) for e in exps], [res.tpot_std(e, 1) for e in exps], "b", "Decode: time per output token at batch 1", "TPOT (ms/token)", "{:.2f}", 165)
    bars(axes[1, 0], [res.throughput(e, 16) for e in exps], None, "c", "Decode throughput at batch 16", "Throughput (tokens/s)", "{:.1f}", 400)
    if boot is not None and indices:
        stats = [_accuracy_ci(res, boot, indices, e, is_correct) for e in exps]
        ax_d = axes[1, 1]
        means = [s[0] for s in stats]
        ax_d.bar(x, means, 0.58, color=colors, edgecolor="white")
        for xi, (mean, lo, hi) in zip(x, stats):
            ax_d.errorbar([xi], [mean], yerr=_yerr(mean, lo, hi), fmt="none", ecolor=INK, elinewidth=1.0, capsize=3)
            ax_d.text(xi, hi + 1.4, f"{mean:.1f}", ha="center", va="bottom", fontsize=8.0, color=INK)
        ax_d.set_xticks(x, [_label(e) for e in exps])
        ax_d.set_ylabel("Accuracy (%)")
        ax_d.set_ylim(0, 85)
        _panel(ax_d, "d", "GSM8K exact match (95% bootstrap CI)")
    else:
        _no_data(axes[1, 1], "No evaluation data available")
    _save(fig, path)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def make_figures(
    res,
    boot: Optional[BootstrapResampler],
    indices: Sequence[int],
    figures_dir: Path,
    error_payload: Dict[str, Any],
) -> List[str]:
    style()
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    builders = {
        "fig1": lambda p: fig1_training_curves(res, p),
        "fig2": lambda p: fig2_peft_vram_speed(res, boot, indices, p),
        "fig3": lambda p: fig3_quant_pareto(res, boot, indices, p),
        "fig4": lambda p: fig4_roofline(res, p),
        "fig5": lambda p: fig5_error_taxonomy(res, error_payload, p),
        "fig6": lambda p: fig6_merge_overhead(res, boot, indices, p),
    }
    written: List[str] = []
    for name, key in FIGURE_SPECS:
        builders[key](figures_dir / name)
        written.append(name)
    return written
