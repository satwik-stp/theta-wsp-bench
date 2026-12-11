"""Generate all 4 publication-grade figures for theta-wsp-bench directly from verified BF16 JSONs."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
FIG_DIR = REPO_ROOT / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

BACKBONES = ("theta-200M", "theta-1B", "theta-3B")
BB_LABELS = {"theta-200M": "Theta-200M", "theta-1B": "Theta-1B", "theta-3B": "Theta-3B"}
BB_COLORS = {"theta-200M": "#dc2626", "theta-1B": "#2563eb", "theta-3B": "#059669"}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": True,
        "legend.framealpha": 0.93,
        "figure.dpi": 150,
    }
)


def load_data() -> tuple[dict, dict]:
    scorecard = json.loads((RESULTS_DIR / "wsp_bench_scorecard.json").read_text())
    axis6 = json.loads((RESULTS_DIR / "axis6_cross_rd_systems_bf16.json").read_text())
    return scorecard, axis6


def make_fig1_radar_and_scores(scorecard: dict) -> None:
    """Figure 1: (a) 6-Axis WSP-Bench Radar Chart; (b) Composite & Axis Bar Comparison."""
    fig = plt.figure(figsize=(14.6, 5.4))
    ax1 = fig.add_subplot(1, 2, 1, projection="polar")
    ax2 = fig.add_subplot(1, 2, 2)

    axes_keys = ["fidelity", "conditioning", "symmetry", "forensics", "repair", "compression_systems"]
    axes_lbls = ["Fidelity", "Cond. &\nLAPE", "Symmetry &\nGeometry", "Forensics &\nProvenance", "Surgical\nRepair", "Comp. &\nSystems"]
    n = len(axes_keys)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]

    styles = [
        ("theta-200M", "Theta-200M (56.9)", "#dc2626", "--", 0.06),
        ("theta-1B", "Theta-1B (62.8)", "#2563eb", "-.", 0.06),
        ("theta-3B", "Theta-3B Vanilla (62.4)", "#64748b", "-", 0.09),
        ("theta-3B + WSP Toolkit", "Theta-3B + WSP Toolkit (88.4)", "#059669", "-", 0.18),
    ]
    for mkey, mlbl, col, ls, alpha_f in styles:
        vals = [scorecard["models"][mkey]["axis_scores"][k] for k in axes_keys]
        vals += vals[:1]
        lw = 2.8 if "Toolkit" in mkey else 2.0
        ax1.plot(angles, vals, linestyle=ls, color=col, lw=lw, label=mlbl)
        ax1.fill(angles, vals, color=col, alpha=alpha_f)

    ax1.set_xticks(angles[:-1])
    ax1.set_xticklabels(axes_lbls, fontsize=9.2, fontweight="bold")
    ax1.set_ylim(0, 105)
    ax1.set_yticks([20, 40, 60, 80, 100])
    ax1.set_yticklabels(["20", "40", "60", "80", "100"], fontsize=8.0, color="#64748b")
    ax1.set_title("(a) 6-Axis WSP-Bench Capability Profile", pad=18)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, -0.25), ncol=2, fontsize=8.5)

    # Panel (b): Composite WSP-Bench scores + per-axis grouped bars for Theta-3B vs Theta-3B + Toolkit
    m_order = ["theta-200M", "theta-1B", "theta-3B", "theta-3B + WSP Toolkit"]
    m_short = ["Theta-200M\n(Vanilla)", "Theta-1B\n(Vanilla)", "Theta-3B\n(Vanilla)", "Theta-3B +\nWSP Toolkit"]
    m_cols = ["#dc2626", "#2563eb", "#64748b", "#059669"]
    comps = [scorecard["models"][k]["composite_score"] for k in m_order]
    x = np.arange(len(m_order))
    bars = ax2.bar(x, comps, width=0.56, color=m_cols, alpha=0.92)
    for bar, val in zip(bars, comps):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.1f}", ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax2.annotate(
        "15x parameter scaling:\n+5.5 pts (plateaus at ~62.4)\n(symmetry & repair stay low)",
        xy=(2.0, comps[2] + 0.8),
        xytext=(0.15, 76.5),
        fontsize=8.6,
        fontweight="bold",
        color="#334155",
        arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 1.2},
        bbox={"boxstyle": "round,pad=0.25", "fc": "#f8fafc", "ec": "#cbd5e1"},
    )
    ax2.annotate(
        "Zero-retraining WSP Toolkit:\n+26.0 pts (62.4 -> 88.4)!",
        xy=(3.0, comps[3] - 1.5),
        xytext=(1.65, 93.5),
        fontsize=8.8,
        fontweight="bold",
        color="#065f46",
        arrowprops={"arrowstyle": "->", "color": "#059669", "lw": 1.4},
        bbox={"boxstyle": "round,pad=0.26", "fc": "#ecfdf5", "ec": "#6ee7b7"},
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(m_short, fontsize=9.6)
    ax2.set_ylim(0, 106)
    ax2.set_ylabel("Composite WSP-Bench Score (0–100)")
    ax2.set_title("(b) Scaling Plateau vs. Zero-Retraining WSP Toolkit Lift")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig1_wspbench_radar_and_scores.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2_rate_distortion(axis6: dict) -> None:
    """Figure 2: Latent Rate-Distortion Curve (1.0 to 16.0 bpp) + 25% Channel Dropout Collapse."""
    tasks = [
        ("vit_cifar10", "ViT-S (CIFAR-10)"),
        ("resnet18_cifar10", "ResNet-18 (CIFAR-10)"),
        ("resnet18_cifar100", "ResNet-18 (CIFAR-100)"),
    ]
    tags = [
        ("int2_1bpp", 1.0),
        ("int3_1.5bpp", 1.5),
        ("int4_2bpp", 2.0),
        ("int6_3bpp", 3.0),
        ("int8_4bpp", 4.0),
        ("bf16_8bpp", 8.0),
        ("fp32_16bpp", 16.0),
    ]
    bpps = [b for _, b in tags]

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.6), sharey=False)
    for ax, (task, title) in zip(axes, tasks):
        for bb, mk in [("theta-200M", "o"), ("theta-1B", "s"), ("theta-3B", "D")]:
            rd = axis6["backbones"][bb]["rate_distortion"][task]
            ys = [rd[t]["eval"].get("top1_bn_recal", rd[t]["eval"]["top1"]) for t, _ in tags]
            ax.plot(bpps, ys, f"-{mk}", color=BB_COLORS[bb], lw=2.3, ms=6.5, label=BB_LABELS[bb])
            if bb == "theta-3B":
                # Mark 25% channel dropout collapse for direct contrast
                drop25 = rd["drop_25pct"]["eval"].get("top1_bn_recal", rd["drop_25pct"]["eval"]["top1"])
                ax.scatter([12.0], [drop25], marker="X", s=110, color="#991b1b", zorder=6, label="Theta-3B: 25% Channel Drop (12 bpp)")

        ax.axvline(3.0, color="#059669", linestyle="--", lw=1.3, alpha=0.75)
        ax.axvline(2.0, color="#ea580c", linestyle=":", lw=1.3, alpha=0.8)
        if ax is axes[0]:
            ax.text(3.15, 22, "INT6 (3 bpp)\n10.7x lossless", fontsize=8.3, fontweight="bold", color="#065f46")
            ax.text(12.0, 21, "25% dim drop\ncollapses!", ha="center", fontsize=8.1, fontweight="bold", color="#991b1b")
        elif ax is axes[1]:
            ax.text(3.15, 28, "INT6: 88.4%\nINT4 (16x): 86.0%", fontsize=8.3, fontweight="bold", color="#065f46")
        else:
            ax.text(3.15, 18, "INT6: 61.5%\nINT4 (16x): 57.5%", fontsize=8.3, fontweight="bold", color="#065f46")

        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 3, 4, 8, 16])
        ax.set_xticklabels(["1", "2", "3", "4", "8", "16"], fontsize=9.2)
        ax.set_xlabel("Effective Bits / Weight Parameter (log2)")
        ax.set_title(title)
        ax.grid(True, linestyle="--", alpha=0.35)
        if ax is axes[0]:
            ax.set_ylabel("Decoded Top-1 Accuracy (%)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02), fontsize=9.2)
    fig.suptitle("Latent Rate-Distortion Frontier: Lossless 10.7x Compression at INT6 vs. Collapse Under 25% Channel Drop", fontsize=12.0, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0.08, 1, 0.94])
    fig.savefig(FIG_DIR / "fig2_rate_distortion_compression.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig3_lape_reliance(axis6: dict) -> None:
    """Figure 3: LAPE Reliance Decay Law across 200M -> 1B -> 3B."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 4.8))

    # Panel (a): Mean accuracy drop across 3 eval zoos under zero_lape, decode_only_zero_lape, shuffled_lape
    modes = [
        ("zero_lape", "Zero LAPE (Enc + Dec)", "#2563eb", "o"),
        ("decode_only_zero_lape", "Zero LAPE (Decode Only)", "#ea580c", "s"),
        ("shuffled_lape", "Shuffled LAPE (Layer Mismatch)", "#dc2626", "D"),
    ]
    xs = np.arange(3)
    for mkey, mlbl, col, mk in modes:
        drops = []
        for bb in BACKBONES:
            ds = []
            for task in ("vit_cifar10", "resnet18_cifar10", "resnet18_cifar100"):
                la = axis6["backbones"][bb]["lape_ablation"][task]
                t = la["true_lape"]["eval"].get("top1_bn_recal", la["true_lape"]["eval"]["top1"])
                v = la[mkey]["eval"].get("top1_bn_recal", la[mkey]["eval"]["top1"])
                ds.append(v - t)
            drops.append(float(np.mean(ds)))
        ax1.plot(xs, drops, f"-{mk}", color=col, lw=2.4, ms=7.5, label=mlbl)
        for xi, yi in zip(xs, drops):
            if mkey == "zero_lape":
                dx, off = 0.0, 1.5
            elif mkey == "shuffled_lape":
                dx, off = (0.0, -2.5) if xi != 1 else (-0.18, -2.4)
            else:
                dx, off = (0.0, 1.5) if xi == 0 else ((0.22, -1.8) if xi == 1 else (0.0, 1.3))
            ax1.text(xi + dx, yi + off, f"{yi:+.1f} pp", ha="center", va="center", fontsize=8.8, fontweight="bold", color=col)

    ax1.axhline(0.0, color="#64748b", linestyle=":", lw=1.2)
    ax1.set_xticks(xs)
    ax1.set_xticklabels(["Theta-200M", "Theta-1B", "Theta-3B"], fontsize=10)
    ax1.set_ylim(-28.5, 5.5)
    ax1.set_ylabel("Mean Accuracy Change vs. True LAPE (pp)")
    ax1.set_title("(a) LAPE Reliance Decays 5x–10x With Scale (3-Task Mean)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8.8)

    # Panel (b): Per-task comparison of True vs Zero vs Shuffled LAPE at 200M vs 3B
    tasks = [
        ("vit_cifar10", "ViT-S\n(C10)"),
        ("resnet18_cifar10", "RN18\n(C10)"),
        ("resnet18_cifar100", "RN18\n(C100)"),
    ]
    x2 = np.arange(len(tasks))
    w = 0.13
    series = [
        ("theta-200M", "true_lape", "200M True", "#fca5a5"),
        ("theta-200M", "shuffled_lape", "200M Shuffled", "#dc2626"),
        ("theta-3B", "true_lape", "3B True", "#6ee7b7"),
        ("theta-3B", "zero_lape", "3B Zero", "#059669"),
        ("theta-3B", "shuffled_lape", "3B Shuffled", "#064e3b"),
    ]
    for i_s, (bb, mk, lbl, col) in enumerate(series):
        vals = []
        for task, _ in tasks:
            la = axis6["backbones"][bb]["lape_ablation"][task][mk]["eval"]
            vals.append(la.get("top1_bn_recal", la["top1"]))
        bars = ax2.bar(x2 + (i_s - 2) * w, vals, w, color=col, label=lbl)
        if mk in ("true_lape", "shuffled_lape"):
            for bar in bars:
                h = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.0f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    ax2.set_xticks(x2)
    ax2.set_xticklabels([t[1] for t in tasks], fontsize=9.6)
    ax2.set_ylim(0, 104)
    ax2.set_ylabel("Decoded Top-1 Accuracy (%)")
    ax2.set_title("(b) Per-Task LAPE Sensitivity: 200M vs. 3B")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", ncol=2, fontsize=8.0)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig3_lape_reliance_decay.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig4_cross_modality_and_pareto(scorecard: dict, axis6: dict) -> None:
    """Figure 4: (a) Cross-Modality Weight R2 (ResNet-50, MobileNetV2, GPT-2 124M); (b) A100-40GB Pareto Frontier."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 4.8))

    # Panel (a): Cross-modality Weight R2 across 200M, 1B, 3B
    cmodels = [
        ("resnet50_imagenet", "ResNet-50\n(25.6M CNN)"),
        ("mobilenet_v2_imagenet", "MobileNetV2\n(3.5M CNN)"),
        ("gpt2_small_124m", "GPT-2 Small\n(124M LLM)"),
    ]
    x = np.arange(len(cmodels))
    w = 0.24
    for i_b, bb in enumerate(BACKBONES):
        r2s = [axis6["backbones"][bb]["cross_modality_systems"][m]["weight_r2"] for m, _ in cmodels]
        bars = ax1.bar(x + (i_b - 1) * w, r2s, w, color=BB_COLORS[bb], alpha=0.92, label=BB_LABELS[bb])
        for bar, val in zip(bars, r2s):
            ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.015, f"{val:.2f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    ax1.annotate(
        "High R2 = 0.891 on GPT-2 124M,\nyet zero-shot PPL explodes (>1e8)\n(R2 != LLM functional fidelity!)",
        xy=(2 + w, 0.891),
        xytext=(0.75, 0.42),
        fontsize=8.3,
        fontweight="bold",
        color="#7f1d1d",
        arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.2},
        bbox={"boxstyle": "round,pad=0.26", "fc": "#fef2f2", "ec": "#fca5a5"},
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels([c[1] for c in cmodels], fontsize=9.4)
    ax1.set_ylim(0, 1.07)
    ax1.set_ylabel("Global Weight Reconstruction R2")
    ax1.set_title("(a) Cross-Modality Reconstruction (100% Bundled LAPE)")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower left", fontsize=8.6)

    # Panel (b): Same-Hardware A100-40GB Systems Pareto Frontier (Fidelity Retention vs Encode Throughput, size=VRAM)
    pts = [
        ("theta-200M", "Theta-200M\n(1.6 GB)", BB_COLORS["theta-200M"], 1.0),
        ("theta-1B", "Theta-1B\n(4.6 GB)", BB_COLORS["theta-1B"], 1.0),
        ("theta-3B", "Theta-3B\n(13.2 GB)", BB_COLORS["theta-3B"], 1.0),
    ]
    xs_p, ys_p = [], []
    for bb, lbl, col, tput_mult in pts:
        sub = scorecard["models"][bb]["raw_submetrics"]
        tp = sub["a100_mean_encode_Mparams_per_s"] * tput_mult
        fid = sub["mean_top1_retention_pct"]
        vram = sub["a100_peak_vram_gb"]
        xs_p.append(tp)
        ys_p.append(fid)
        ax2.scatter([tp], [fid], s=vram * 48, color=col, alpha=0.88, edgecolors="#0f172a", lw=1.3, zorder=5)
        dx = -2.2 if bb == "theta-200M" else (2.5 if bb == "theta-1B" else -1.5)
        dy = -6.0 if bb == "theta-200M" else (2.4 if bb == "theta-1B" else -8.8)
        ax2.annotate(
            f"{lbl}\n{fid:.1f}% @ {tp:.1f} M/s",
            xy=(tp, fid),
            xytext=(tp + dx, fid + dy),
            fontsize=8.6,
            fontweight="bold",
            color=col,
        )

    # Add Theta-3B + WS-TTA (K=4 approx 1/4 throughput, higher fidelity) and Theta-200M + WS-TTA (K=8)
    sub200 = scorecard["models"]["theta-200M"]["raw_submetrics"]
    sub3b = scorecard["models"]["theta-3B"]["raw_submetrics"]
    ax2.scatter([sub200["a100_mean_encode_Mparams_per_s"] / 8.0], [sub200["ws_tta_k8_retention_pct"]], marker="*", s=180, color="#dc2626", edgecolors="#0f172a", lw=1.0, zorder=6, label="Theta-200M + WS-TTA (K=8)")
    ax2.scatter([sub3b["a100_mean_encode_Mparams_per_s"] / 8.0], [sub3b["ws_tta_k8_retention_pct"]], marker="*", s=220, color="#059669", edgecolors="#0f172a", lw=1.0, zorder=6, label="Theta-3B + WS-TTA (K=8): 90.5%")

    ax2.plot(xs_p, ys_p, "--", color="#94a3b8", lw=1.4, zorder=2)
    ax2.set_xlim(-2, 54)
    ax2.set_ylim(54, 96)
    ax2.set_xlabel("Mean Encode Throughput on NVIDIA A100-40GB (M params / sec)")
    ax2.set_ylabel("Mean Zero-Shot Accuracy Retention (%)")
    ax2.set_title("(b) A100-40GB Accuracy–Throughput–VRAM Pareto Frontier")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=8.3)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig4_cross_modality_and_pareto.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    scorecard, axis6 = load_data()
    make_fig1_radar_and_scores(scorecard)
    make_fig2_rate_distortion(axis6)
    make_fig3_lape_reliance(axis6)
    make_fig4_cross_modality_and_pareto(scorecard, axis6)
    print("Generated all 4 WSP-Bench figures in", FIG_DIR)


if __name__ == "__main__":
    main()
