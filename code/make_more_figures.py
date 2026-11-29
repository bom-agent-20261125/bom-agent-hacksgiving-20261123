"""Seven further result figures (round 2) for the APMCM 2026 Problem C paper.

Renders seven additional figures directly from tables/*.csv and
data/Data01 (descriptive boxplots); no model is re-run, so every number
shown matches the shipped result tables. Conventions follow
make_extra_figures.py: lowercase underscore names, png + pdf at 300 dpi,
PDF CreationDate stripped for byte-stable regeneration.

Run from the repository root:  python code/make_more_figures.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "tables"
FIG = ROOT / "figures"
DATA = ROOT / "data"

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "figure.dpi": 120,
})

CLASSES = ("flat", "mod", "tv")
COLORS = {"flat": "#1f77b4", "mod": "#ff7f0e", "tv": "#2ca02c"}
TYPE_COLORS = {"call": "#2ca02c", "control": "#7f7f7f"}
PDF_META = {"CreationDate": None}


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", metadata=PDF_META)
    plt.close(fig)
    print(f"[fig] {name}")


def fig_q1_descriptive() -> None:
    df = pd.read_csv(DATA / "Data01_AfricanPenguins_seasurface_calls_acoustics.csv")
    measures = ["Duration", "F01", "F02", "Fpeak", "Q25", "Q50", "Q75", "PulseRate"]
    fig, axes = plt.subplots(2, 4, figsize=(12.5, 5.4))
    for ax, m in zip(axes.flat, measures):
        present = []
        for c in CLASSES:
            vals = df.loc[df["CallType"] == c, m].dropna().to_numpy(dtype=float)
            if vals.size:
                present.append((c, vals))
        bp = ax.boxplot([v for _, v in present], patch_artist=True, widths=0.55,
                        medianprops={"color": "black", "linewidth": 1.0})
        for patch, (c, _) in zip(bp["boxes"], present):
            patch.set_facecolor(COLORS[c])
            patch.set_alpha(0.6)
        ax.set_xticks(range(1, len(present) + 1))
        ax.set_xticklabels([c for c, _ in present])
        ax.set_title(m)
    fig.suptitle("Acoustic measures by call type (Data01); structurally missing values omitted", y=1.0)
    fig.tight_layout()
    save(fig, "fig_q1_descriptive")


def _grouped_bars(ax: plt.Axes, sub: pd.DataFrame, order: list[str], width: float) -> None:
    for i, lv in enumerate(order):
        for j, typ in enumerate(("call", "control")):
            row = sub[(sub["level"] == lv) & (sub["type"] == typ)]
            if row.empty:
                continue
            row = row.iloc[0]
            x = i + (j - 0.5) * width
            ax.bar(x, row["rate"], width=width * 0.92, color=TYPE_COLORS[typ])
            ax.errorbar(x, row["rate"],
                        yerr=[[row["rate"] - row["ci_low"]], [row["ci_high"] - row["rate"]]],
                        fmt="none", ecolor="#333333", capsize=2.5, linewidth=0.8)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order)
    handles = [plt.Rectangle((0, 0), 1, 1, color=TYPE_COLORS[t]) for t in ("call", "control")]
    ax.legend(handles, ["call", "control"])
    ax.set_ylim(0, 1.05)


def fig_q3_context_rates() -> None:
    fct = pd.read_csv(TAB / "tab_q3_by_factor.csv")
    sub = fct[fct["factor"] == "context"]
    order = ["commuting", "searching", "after"]
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    _grouped_bars(ax, sub, order, width=0.36)
    ax.set_ylabel("response rate")
    ax.set_title("Response rate by behavioural context (Wilson 95% CI)")
    fig.tight_layout()
    save(fig, "fig_q3_context_rates")


def fig_q3_response_distance() -> None:
    fct = pd.read_csv(TAB / "tab_q3_by_factor.csv")
    sub = fct[fct["factor"] == "distance_bin"]
    order = ["<=50", "51-100", "101-150", ">150"]
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    for typ in ("call", "control"):
        xs, ys, lo, hi = [], [], [], []
        for i, lv in enumerate(order):
            row = sub[(sub["level"] == lv) & (sub["type"] == typ)].iloc[0]
            xs.append(i)
            ys.append(float(row["rate"]))
            lo.append(float(row["ci_low"]))
            hi.append(float(row["ci_high"]))
        ys_a, lo_a, hi_a = np.array(ys), np.array(lo), np.array(hi)
        ax.errorbar(xs, ys_a, yerr=[ys_a - lo_a, hi_a - ys_a], fmt="o-",
                    color=TYPE_COLORS[typ], capsize=3, label=typ, linewidth=1.2)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order)
    ax.set_xlabel("playback distance bin (m)")
    ax.set_ylabel("response rate")
    ax.set_ylim(0, 1.08)
    ax.legend()
    ax.set_title("Response rate versus playback distance (Wilson 95% CI)")
    fig.tight_layout()
    save(fig, "fig_q3_response_distance")


def fig_q3_group_size() -> None:
    fct = pd.read_csv(TAB / "tab_q3_by_factor.csv")
    sub = fct[fct["factor"] == "group_size_bin"]
    order = ["<=8", ">8"]
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    _grouped_bars(ax, sub, order, width=0.36)
    ax.set_xlabel("group size bin (penguins)")
    ax.set_ylabel("response rate")
    ax.set_title("Response rate by group size (Wilson 95% CI)")
    fig.tight_layout()
    save(fig, "fig_q3_group_size")


def fig_q4_noise_responders() -> None:
    sc = pd.read_csv(TAB / "tab_q4_scenarios.csv")
    sub = sc[(sc["context"] == "ALL") & (sc["recognition_threshold"] == 0.5)]
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    for cls in CLASSES:
        s = sub[sub["call_type"] == cls].sort_values("fidelity_reduction")
        ax.plot(s["fidelity_reduction"] * 100, s["expected_responders_at_reference_m"],
                "o-", color=COLORS[cls], label=cls, linewidth=1.2)
    ax.set_xlabel("uniform fidelity reduction (%)")
    ax.set_ylabel("expected responders at 50 m")
    ax.legend()
    ax.set_title("Expected responders under ambient-noise reduction (baseline threshold)")
    fig.tight_layout()
    save(fig, "fig_q4_noise_responders")


def fig_q4_scheme_weights() -> None:
    sens = pd.read_csv(TAB / "tab_q4_sensitivity.csv")
    sub = sens[sens["analysis"] == "weight_scheme"]
    schemes = ["baseline", "signal_heavy", "behaviour_heavy"]
    scheme_colors = {"baseline": "#333333", "signal_heavy": "#1f77b4", "behaviour_heavy": "#d62728"}
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    width = 0.26
    for i, cls in enumerate(CLASSES):
        for j, sch in enumerate(schemes):
            row = sub[(sub["call_type"] == cls) & (sub["value"] == sch)]
            if row.empty:
                continue
            x = i + (j - 1) * width
            ax.bar(x, float(row.iloc[0]["effective_radius_m"]), width=width * 0.9,
                   color=scheme_colors[sch])
    ax.set_xticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES)
    ax.set_ylabel("effective radius (m)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=scheme_colors[s]) for s in schemes]
    ax.legend(handles, [s.replace("_", "-") for s in schemes])
    ax.set_title("Effective radius under alternative weight schemes (0 = index unreachable)")
    fig.tight_layout()
    save(fig, "fig_q4_scheme_weights")


def fig_q4_diagnostics() -> None:
    d = pd.read_csv(TAB / "tab_q4_sample_diagnostics.csv")
    sub = d[d["scope"] == "cell"]
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for cls in CLASSES:
        s = sub[sub["call_type"] == cls]
        ax.scatter(s["n_trials"], s["wilson_ci_half_width"], color=COLORS[cls],
                   label=cls, s=40, zorder=3)
    target = float(sub["target_ci_half_width"].iloc[0])
    required = float(sub["required_n_for_target"].iloc[0])
    ax.axhline(target, linestyle="--", color="#666666", linewidth=1.0)
    ax.axvline(required, linestyle=":", color="#666666", linewidth=1.0)
    ax.annotate(f"target half-width {target:.2f}; required n = {required:.0f}",
                xy=(0.42, 0.93), xycoords="axes fraction", fontsize=8, color="#444444")
    ax.set_xlabel("trials in the context x call-type cell")
    ax.set_ylabel("Wilson 95% CI half-width")
    ax.legend()
    ax.set_title("Sampling diagnostics of the playback cells")
    fig.tight_layout()
    save(fig, "fig_q4_diagnostics")


def main() -> None:
    fig_q1_descriptive()
    fig_q3_context_rates()
    fig_q3_response_distance()
    fig_q3_group_size()
    fig_q4_noise_responders()
    fig_q4_scheme_weights()
    fig_q4_diagnostics()


if __name__ == "__main__":
    main()