"""Supplementary experiment figures for the APMCM 2026 Problem C paper.

Reads the result tables in tables/*.csv produced by q1-q4 scripts and
renders 10 additional figures used in the paper. Conventions follow the
repository: lowercase underscore names, png + pdf at 300 dpi, PDF
CreationDate stripped for byte-stable regeneration.

Run from the repository root:  python code/make_extra_figures.py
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
PDF_META = {"CreationDate": None}  # byte-stable PDFs


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", metadata=PDF_META)
    plt.close(fig)
    print(f"[fig] {name}")


def num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


# ---------------------------------------------------------------- Q1
def fig_q1_feature_importance() -> None:
    imp = pd.read_csv(TAB / "tab_q1_feature_importance.csv")
    imp = imp.sort_values("importance")
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    ax.barh(imp["feature"], num(imp["importance"]), color="#4c72b0")
    ax.set_xlabel("Random Forest importance")
    ax.set_xlim(0, 0.36)
    ax.grid(axis="x", alpha=0.3)
    save(fig, "fig_q1_feature_importance")


def fig_q1_class_metrics() -> None:
    m = pd.read_csv(TAB / "tab_q1_metrics.csv")
    order = ["flat", "mod", "tv", "macro avg"]
    rf = m[m["model"] == "random_forest"].set_index("class").loc[order]
    sv = m[m["model"] == "svm"].set_index("class").loc[order]
    x = np.arange(len(order))
    w = 0.36
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    ax.bar(x - w / 2, num(rf["f1_score"]), w, label="Random Forest", color="#4c72b0")
    ax.bar(x + w / 2, num(sv["f1_score"]), w, label="linear SVM", color="#c44e52")
    for xi, v in zip(x - w / 2, num(rf["f1_score"])):
        ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", fontsize=7)
    for xi, v in zip(x + w / 2, num(sv["f1_score"])):
        ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(order)
    ax.set_ylabel("F1 score (held-out test)")
    ax.set_ylim(0, 1.12)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    save(fig, "fig_q1_class_metrics")


# ---------------------------------------------------------------- Q2
def fig_q2_fidelity_measures() -> None:
    fid = pd.read_csv(TAB / "tab_q2_fidelity.csv")
    measures = ("spectrogram", "amplitude_spectrum", "envelope")
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.2), sharex=True)
    for ax, meas in zip(axes, measures):
        sub = fid[fid["measure"] == meas]
        for cls in CLASSES:
            s = sub[sub["class"] == cls].sort_values("distance_m")
            ax.errorbar(
                num(s["distance_m"]), num(s["mean"]), yerr=num(s["sd"]),
                marker="o", ms=3, lw=1, capsize=2, color=COLORS[cls], label=cls,
            )
        ax.set_title(meas.replace("_", " "))
        ax.set_xscale("log", base=2)
        ax.set_xlabel("propagation distance (m)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("correlation with 1 m reference")
    axes[0].legend()
    save(fig, "fig_q2_fidelity_measures")


def fig_q2_threshold_scan() -> None:
    sens = pd.read_csv(TAB / "tab_q2_sensitivity.csv")
    th = sens[(sens["analysis"] == "threshold") & (num(sens["reduction"]) == 0.0)]
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    for cls in CLASSES:
        s = th[th["class"] == cls].sort_values("threshold")
        ax.plot(
            num(s["threshold"]), num(s["effective_m"]), marker="o", ms=4,
            lw=1.2, color=COLORS[cls], label=cls,
        )
    ax.axhline(256, ls="--", lw=1, color="gray")
    ax.text(0.31, 275, "measured span (256 m)", fontsize=7, color="gray")
    ax.set_yscale("log")
    ax.set_xlabel("recognition threshold $\\tau$")
    ax.set_ylabel("effective communication range (m)")
    ax.legend()
    ax.grid(alpha=0.3)
    save(fig, "fig_q2_threshold_scan")


# ---------------------------------------------------------------- Q3
def fig_q3_overall_ci() -> None:
    ov = pd.read_csv(TAB / "tab_q3_overall.csv")
    metrics = ("response", "head_up", "vocal", "approach")
    labels = ("any response", "head-up", "vocalisation", "approach")
    x = np.arange(len(metrics))
    w = 0.36
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    for off, group, color, lab in (
        (-w / 2, "call", "#4c72b0", "natural calls"),
        (w / 2, "control", "#c44e52", "control sounds"),
    ):
        g = ov[ov["group"] == group].set_index("metric").loc[list(metrics)]
        rate = num(g["rate"])
        lo, hi = num(g["ci_low"]), num(g["ci_high"])
        ax.bar(x + off, rate, w, color=color, label=lab)
        ax.errorbar(x + off, rate, yerr=[rate - lo, hi - rate], fmt="none", ecolor="k", elinewidth=0.8, capsize=3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("response rate (Wilson 95% CI)")
    ax.set_ylim(0, 0.85)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    save(fig, "fig_q3_overall_ci")


def fig_q3_latency_distance() -> None:
    lat = pd.read_csv(TAB / "tab_q3_latency_predictions.csv")
    lat = lat[(lat["context"] == "ALL") & (lat["status"] == "predicted")]
    behaviors = ("head_up", "vocal", "approach")
    titles = ("head-up", "vocalisation", "approach")
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.2), sharex=True)
    for ax, beh, tit in zip(axes, behaviors, titles):
        sub = lat[lat["behavior"] == beh]
        for cls in CLASSES:
            s = sub[sub["call_type"] == cls].sort_values("distance_m")
            ax.errorbar(
                num(s["distance_m"]), num(s["predicted_latency_s"]),
                yerr=[
                    num(s["predicted_latency_s"]) - num(s["ci_low"]),
                    num(s["ci_high"]) - num(s["predicted_latency_s"]),
                ],
                marker="o", ms=4, lw=1.2, capsize=2, color=COLORS[cls], label=cls,
            )
        ax.set_title(tit)
        ax.set_xlabel("playback distance (m)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("predicted latency (s)")
    axes[0].legend()
    save(fig, "fig_q3_latency_distance")


# ---------------------------------------------------------------- Q4
def fig_q4_radius_context() -> None:
    rad = pd.read_csv(TAB / "tab_q4_effective_radius.csv")
    contexts = ("commuting", "searching", "after", "ALL")
    x = np.arange(len(contexts))
    w = 0.26
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    for i, cls in enumerate(CLASSES):
        s = rad[rad["call_type"] == cls].set_index("context").loc[list(contexts)]
        val = num(s["effective_radius_m"])
        lo, hi = num(s["radius_ci_low_m"]), num(s["radius_ci_high_m"])
        ax.bar(x + (i - 1) * w, val, w, color=COLORS[cls], label=cls)
        ax.errorbar(
            x + (i - 1) * w, val, yerr=[val - lo, hi - val],
            fmt="none", ecolor="k", elinewidth=0.8, capsize=3,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(("commuting", "searching", "after", "pooled"))
    ax.set_ylabel("effective communication radius (m)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    save(fig, "fig_q4_radius_context")


def fig_q4_responders_distance() -> None:
    exp = pd.read_csv(TAB / "tab_q4_expected_responders.csv")
    exp = exp[exp["context"] == "ALL"]
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    for cls in CLASSES:
        s = exp[exp["call_type"] == cls].sort_values("distance_m")
        d = num(s["distance_m"])
        r = num(s["expected_responders"])
        ax.plot(d, r, marker="o", ms=5, lw=1.2, color=COLORS[cls], label=cls)
        for di, ri in zip(d, r):
            if ri == 0:
                ax.text(di, 0.08, "0", ha="center", fontsize=7, color=COLORS[cls])
    ax.set_xticks([50, 100, 150])
    ax.set_xlabel("playback distance (m)")
    ax.set_ylabel("expected responders (group of 8)")
    ax.set_ylim(0, 3.4)
    ax.legend()
    ax.grid(alpha=0.3)
    save(fig, "fig_q4_responders_distance")


def fig_q4_scenario_grid() -> None:
    sc = pd.read_csv(TAB / "tab_q4_scenarios.csv")
    sc = sc[sc["context"] == "ALL"]
    thresholds = (0.5, 0.6, 0.7)
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.2), sharex=True)
    for ax, cls in zip(axes, CLASSES):
        sub = sc[sc["call_type"] == cls]
        for thr in thresholds:
            s = sub[num(sub["recognition_threshold"]) == thr].sort_values("fidelity_reduction")
            ax.plot(
                num(s["fidelity_reduction"]) * 100, num(s["effective_radius_m"]),
                marker="o", ms=4, lw=1.2, label=f"$\\tau$ = {thr:.1f}",
            )
        ax.set_title(cls)
        ax.set_xlabel("fidelity reduction (%)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("effective radius (m)")
    axes[0].legend()
    save(fig, "fig_q4_scenario_grid")


def fig_q4_sensitivity_pi() -> None:
    s4 = pd.read_csv(TAB / "tab_q4_sensitivity.csv")
    s4 = s4[s4["analysis"] == "individual_response_prob"]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    for cls in CLASSES:
        s = s4[s4["call_type"] == cls].sort_values("value")
        axes[0].plot(num(s["value"]), num(s["effective_radius_m"]), marker="o", ms=4, lw=1.2, color=COLORS[cls], label=cls)
        axes[1].plot(num(s["value"]), num(s["expected_responders_at_reference_m"]), marker="o", ms=4, lw=1.2, color=COLORS[cls], label=cls)
    axes[0].set_xlabel("individual response propensity $p$")
    axes[0].set_ylabel("effective radius (m)")
    axes[1].set_xlabel("individual response propensity $p$")
    axes[1].set_ylabel("expected responders at 50 m")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend()
    save(fig, "fig_q4_sensitivity_pi")


def main() -> None:
    for fn in (
        fig_q1_feature_importance,
        fig_q1_class_metrics,
        fig_q2_fidelity_measures,
        fig_q2_threshold_scan,
        fig_q3_overall_ci,
        fig_q3_latency_distance,
        fig_q4_radius_context,
        fig_q4_responders_distance,
        fig_q4_scenario_grid,
        fig_q4_sensitivity_pi,
    ):
        fn()
    print("[fig] all supplementary figures written to figures/")


if __name__ == "__main__":
    main()
