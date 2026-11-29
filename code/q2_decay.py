"""Q2 - sound-signal propagation degradation and effective communication range.

Pipeline
--------
1. Load 9 correlation matrices (3 call types x 3 acoustic metrics), each
   300 trials x 7 propagation distances (4..256 m), relative to a 1 m call.
2. Fuse the three correlations into one acoustic-fidelity measure per
   trial/distance using configured weights (renormalised over available
   metrics), giving F in [0, 1].
3. Fit a stretched-exponential degradation model per call type::

       F(d) = a + (1 - a) * exp(-k * (d / scale)^shape)

   where ``a`` is the long-distance residual floor.
4. Design a tiered recognition-threshold scheme (potential / recognition /
   reliable) and invert the fitted model for the effective communication
   range under the two primary criteria, with trial-level bootstrap 95% CIs.
5. Sensitivity: sweep the recognition threshold and apply a uniform fidelity
   reduction at every distance; re-estimate effective ranges each time.

All thresholds, weights, bounds, paths and plotting constants come from
``config.yaml``; no magic numbers live in this module.

Only team number 26305945 is used for identity.

Usage::

    python code/q2_decay.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy.optimize import curve_fit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import CFG, path  # noqa: E402
from plot_utils import new_fig, save  # noqa: E402


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def parse_distances(columns: list[str], expected: list[int]) -> np.ndarray:
    """Parse distance columns like '4m' into metres, validating them.

    Args:
        columns: Raw column names from a correlation CSV.
        expected: Configured distances to match.

    Returns:
        Array of distances in metres, in the order given by ``expected``.

    Raises:
        ValueError: If a configured distance column is missing.
    """
    parsed = {c.strip().lower(): c for c in columns}
    out: list[float] = []
    for d in expected:
        key = f"{d}m"
        if key not in parsed:
            raise ValueError(f"missing distance column {key!r}; got {columns}")
        out.append(float(d))
    return np.asarray(out, dtype=float)


def load_metric_matrix(cls: str, metric: str) -> tuple[np.ndarray, np.ndarray]:
    """Load one class x metric correlation matrix.

    Args:
        cls: Call type key in config (flat / mod / tv).
        metric: Metric key (spectrogram / amplitude_spectrum / envelope).

    Returns:
        Tuple ``(distances, matrix)`` where matrix is trials x distances with
        non-numeric entries coerced to NaN.

    Raises:
        ValueError: If the trial count differs from the configured expectation.
    """
    rel = getattr(getattr(CFG.q2.data_files, cls), metric)
    frame = pd.read_csv(ROOT / rel)
    distances = parse_distances(list(frame.columns), list(CFG.q2.distances_m))
    matrix = frame.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if matrix.shape[0] != CFG.q2.n_trials_expected:
        raise ValueError(
            f"{rel}: expected {CFG.q2.n_trials_expected} trials, got {matrix.shape[0]}"
        )
    return distances, matrix


def load_all() -> tuple[np.ndarray, dict[str, dict[str, np.ndarray]]]:
    """Load all 9 matrices and confirm a common distance grid.

    Returns:
        Tuple ``(distances, data)`` with ``data[cls][metric]`` matrices.
    """
    data: dict[str, dict[str, np.ndarray]] = {}
    grid: np.ndarray | None = None
    for cls in CFG.q2.classes:
        data[cls] = {}
        for metric in CFG.q2.metrics:
            d, matrix = load_metric_matrix(cls, metric)
            if grid is None:
                grid = d
            elif not np.array_equal(grid, d):
                raise ValueError(f"distance grid mismatch for {cls}/{metric}")
            data[cls][metric] = matrix
    assert grid is not None
    return grid, data


# ---------------------------------------------------------------------------
# Acoustic fidelity
# ---------------------------------------------------------------------------
def fuse_fidelity(matrices: dict[str, np.ndarray]) -> np.ndarray:
    """Fuse three correlations into one fidelity measure per trial/distance.

    Weights are renormalised over the metrics that are actually available at
    each cell, so a single missing metric does not discard a trial.

    Args:
        matrices: ``metric -> (n_trials, n_distances)`` arrays.

    Returns:
        Fidelity array of shape ``n_trials x n_distances`` in [0, 1]; cells
        with no available metric remain NaN.
    """
    metrics = list(CFG.q2.metrics)
    weights = np.array(
        [float(getattr(CFG.q2.fidelity.weights, m)) for m in metrics], dtype=float
    )
    stacked = np.stack([matrices[m] for m in metrics], axis=0)  # metrics x trials x dist
    valid = np.isfinite(stacked)
    wv = np.where(valid, weights[:, None, None], 0.0)
    denom = wv.sum(axis=0)
    numer = (np.where(valid, stacked, 0.0) * wv).sum(axis=0)
    fused = np.full(numer.shape, np.nan, dtype=float)
    usable = (valid.sum(axis=0) >= CFG.q2.fidelity.min_available) & (denom > 0)
    fused[usable] = numer[usable] / denom[usable]
    return fused


def fidelity_descriptive(
    cls: str, matrices: dict[str, np.ndarray], fused: np.ndarray, distances: np.ndarray
) -> pd.DataFrame:
    """Summarise each metric and the fused fidelity by distance for one class.

    Args:
        cls: Call-type key, written into the ``class`` column.
        matrices: Metric arrays for the class.
        fused: Fused fidelity array for the same class.
        distances: Distance grid.

    Returns:
        Long-format dataframe with class / measure / mean / sd / n / missing.
    """
    rows: list[dict[str, object]] = []
    measures = {m: matrices[m] for m in CFG.q2.metrics}
    measures["fidelity"] = fused
    for measure, arr in measures.items():
        for j, dist in enumerate(distances):
            col = arr[:, j]
            ok = np.isfinite(col)
            vals = col[ok]
            rows.append(
                {
                    "class": cls,
                    "measure": measure,
                    "distance_m": int(dist),
                    "n": int(ok.sum()),
                    "n_missing": int((~ok).sum()),
                    "mean": round(float(vals.mean()), 6) if vals.size else np.nan,
                    "sd": round(float(vals.std(ddof=1)), 6) if vals.size > 1 else np.nan,
                    "median": round(float(np.median(vals)), 6) if vals.size else np.nan,
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Degradation model
# ---------------------------------------------------------------------------
def degradation_curve(
    d: np.ndarray, asymptote: float, rate: float, shape: float
) -> np.ndarray:
    """Stretched-exponential fidelity decay.

    Args:
        d: Distance(s) in metres.
        asymptote: Long-distance residual fidelity floor.
        rate: Decay rate coefficient.
        shape: Stretch exponent (<1 fast early decay, >1 slow-then-fast).

    Returns:
        Predicted fidelity values.
    """
    scale = CFG.q2.degradation.scale_m
    return asymptote + (1.0 - asymptote) * np.exp(-rate * (np.asarray(d) / scale) ** shape)


def fit_degradation(distances: np.ndarray, fidelity: np.ndarray) -> np.ndarray:
    """Fit the degradation model to all finite trial-level fidelity points.

    Args:
        distances: Distance grid (n_dist,).
        fidelity: Trial x distance fidelity array.

    Returns:
        Fitted parameter vector ``[asymptote, rate, shape]``.

    Raises:
        RuntimeError: If too few finite points are available to fit.
    """
    x_map = np.broadcast_to(distances, fidelity.shape).ravel()
    y = fidelity.ravel()
    ok = np.isfinite(y)
    x_fit, y_fit = x_map[ok], y[ok]
    if y_fit.size < CFG.q2.degradation.min_points:
        raise RuntimeError(f"too few finite fidelity points: {y_fit.size}")

    cfg = CFG.q2.degradation
    lower = [cfg.asymptote_bounds[0], cfg.rate_bounds[0], cfg.shape_bounds[0]]
    upper = [cfg.asymptote_bounds[1], cfg.rate_bounds[1], cfg.shape_bounds[1]]
    popt, _ = curve_fit(
        degradation_curve,
        x_fit,
        y_fit,
        p0=list(cfg.initial_guess),
        bounds=(lower, upper),
        maxfev=cfg.maxfev,
    )
    return np.asarray(popt, dtype=float)


def goodness_of_fit(
    distances: np.ndarray, fidelity: np.ndarray, params: np.ndarray
) -> dict[str, float]:
    """Compute RMSE and R^2 against trial-level fidelity points.

    Args:
        distances: Distance grid.
        fidelity: Trial x distance array.
        params: Fitted parameters.

    Returns:
        Dict with ``rmse``, ``r2`` and ``n_points``.
    """
    x_map = np.broadcast_to(distances, fidelity.shape).ravel()
    y = fidelity.ravel()
    ok = np.isfinite(y)
    pred = degradation_curve(x_map[ok], *params)
    obs = y[ok]
    residual = obs - pred
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((obs - obs.mean()) ** 2))
    return {
        "rmse": round(float(np.sqrt(ss_res / obs.size)), 6),
        "r2": round(1.0 - ss_res / ss_tot, 6),
        "n_points": int(obs.size),
    }


def effective_distance(params: np.ndarray, threshold: float, reduction: float = 0.0) -> float:
    """Invert the fitted curve for the distance where fidelity hits threshold.

    With a uniform multiplicative fidelity reduction ``r`` (so observed
    fidelity is ``(1-r) * F(d)``), the target on the underlying curve becomes
    ``tau / (1-r)``. Solves ``a + (1-a) exp(-k (d/scale)^shape) = target``::

        d = scale * [ -ln((target-a)/(1-a)) / k ]^(1/shape)

    Args:
        params: ``[asymptote, rate, shape]``.
        threshold: Recognition correlation threshold tau.
        reduction: Uniform fidelity reduction fraction (sensitivity only).

    Returns:
        Effective distance in metres. ``inf`` when the curve floor stays
        above the target (never degrades below it); ``0.0`` when the target
        is at or above the extrapolation at 0 m.
    """
    asymptote, rate, shape = params
    scale = CFG.q2.degradation.scale_m
    target = threshold / (1.0 - reduction)
    if target <= asymptote:
        return float("inf")
    if target >= 1.0:
        return 0.0
    ratio = (target - asymptote) / (1.0 - asymptote)
    inner = -np.log(ratio) / rate
    return float(scale * inner ** (1.0 / shape))


def bootstrap_params(
    distances: np.ndarray,
    fidelity: np.ndarray,
    n_boot: int,
    seed: int,
) -> np.ndarray:
    """Trial-level bootstrap of fitted parameters.

    Args:
        distances: Distance grid.
        fidelity: Trial x distance array.
        n_boot: Number of bootstrap resamples.
        seed: RNG seed (from config).

    Returns:
        Array of shape ``(n_boot, 3)`` with resampled parameters. Failed fits
        are dropped.
    """
    rng = np.random.default_rng(seed)
    n_trials = fidelity.shape[0]
    collected: list[np.ndarray] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n_trials, size=n_trials)
        try:
            collected.append(fit_degradation(distances, fidelity[idx]))
        except (RuntimeError, ValueError, FloatingPointError):
            continue
    return np.asarray(collected, dtype=float)


def bootstrap_effective(boot_params: np.ndarray, threshold: float) -> tuple[float, float]:
    """Percentile CI of effective distance from bootstrap parameters.

    Args:
        boot_params: Bootstrap parameter samples.
        threshold: Recognition threshold.

    Returns:
        Tuple ``(lower, upper)`` at the configured confidence level. Infinite
        draws (floor above threshold) make the interval unbounded.
    """
    values = np.array([effective_distance(p, threshold) for p in boot_params])
    tail = (1.0 - CFG.q2.bootstrap.ci) / 2.0
    inf_share = float(np.mean(np.isinf(values)))
    if inf_share > 0.5:
        return float("inf"), float("inf")
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return float("nan"), float("nan")
    return (
        round(float(np.quantile(finite, tail)), 3),
        round(float(np.quantile(finite, 1.0 - tail)), 3),
    )


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_fidelity(
    distances: np.ndarray,
    fused: dict[str, np.ndarray],
) -> None:
    """Plot fused fidelity for the three classes with +/- 1 sd bands."""
    cfg = CFG.q2
    fig, ax = new_fig(figsize=(cfg.plot_fig_scale[0], cfg.plot_fig_scale[1]))
    style = cfg.style
    for cls in cfg.classes:
        arr = fused[cls]
        means = np.nanmean(arr, axis=0)
        sds = np.nanstd(arr, axis=0, ddof=1)
        ax.plot(
            distances, means, marker="o", linewidth=style.line_width,
            markersize=style.marker_size / 8, label=f"{cls} (fused)",
        )
        ax.fill_between(
            distances,
            np.maximum(0, means - style.n_bins_ci * sds),
            np.minimum(1, means + style.n_bins_ci * sds),
            alpha=style.band_alpha,
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks(distances)
    ax.set_xticklabels([str(int(d)) for d in distances])
    ax.set_ylim(0, 1)
    ax.set_xlabel("Propagation distance (m)")
    ax.set_ylabel("Acoustic fidelity (correlation with 1 m call)")
    ax.set_title("Q2 acoustic fidelity vs distance (three metrics fused)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", fontsize=8)
    paths = save(fig, cfg.outputs.fidelity_figure)
    print(f"[figure] {[str(p) for p in paths]}")


def plot_degradation(
    distances: np.ndarray,
    fused: dict[str, np.ndarray],
    fits: dict[str, np.ndarray],
) -> None:
    """Plot fitted degradation curves with observed means and threshold lines."""
    cfg = CFG.q2
    fig, ax = new_fig(figsize=(cfg.plot_fig_scale[0], cfg.plot_fig_scale[1]))
    style = cfg.style
    pad = cfg.degradation.x_padding_m
    dense = np.linspace(distances[0], distances[-1] * pad, cfg.degradation.n_grid)
    for name in ("potential", "recognition", "reliable"):
        val = float(getattr(cfg.thresholds, name))
        ax.axhline(
            val, linestyle=getattr(style.threshold_linestyles, name),
            color="gray", linewidth=1.0,
        )
        ax.text(distances[0] * 1.05, val + style.text_offset,
                f"{name} {val:.2f}", fontsize=8, color="gray")
    for cls in cfg.classes:
        means = np.nanmean(fused[cls], axis=0)
        ax.plot(distances, means, "o", markersize=style.marker_size / 8,
                label=f"{cls} observed")
        ax.plot(dense, degradation_curve(dense, *fits[cls]),
                linewidth=style.line_width, label=f"{cls} fitted")
    ax.set_xscale("log", base=2)
    ax.set_xticks(distances)
    ax.set_xticklabels([str(int(d)) for d in distances])
    ax.set_ylim(0, 1)
    ax.set_xlabel("Propagation distance (m)")
    ax.set_ylabel("Acoustic fidelity")
    ax.set_title("Q2 stretched-exponential degradation by call type")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", fontsize=8)
    paths = save(fig, cfg.outputs.degradation_figure)
    print(f"[figure] {[str(p) for p in paths]}")


def plot_effective(eff_rows: list[dict[str, object]]) -> None:
    """Bar chart of effective range by class and criterion with bootstrap CI."""
    cfg = CFG.q2
    fig, ax = new_fig(figsize=(cfg.plot_fig_scale[0], cfg.plot_fig_scale[1]))
    frame = pd.DataFrame(eff_rows)
    criteria = list(cfg.primary_criteria)
    classes = list(cfg.classes)
    width = cfg.bar_group_width / len(criteria)
    x = np.arange(len(classes))
    for k, criterion in enumerate(criteria):
        sub = frame[frame["criterion"] == criterion]
        vals: list[float] = []
        errs: list[float] = []
        for cls in classes:
            row = sub[sub["class"] == cls].iloc[0]
            point = float(row["effective_m"])
            lower = float(row["ci_low"])
            upper = float(row["ci_high"])
            if np.isfinite(point) and np.isfinite(lower) and np.isfinite(upper):
                vals.append(point)
                errs.append(max(0.0, point - lower, upper - point))
            else:
                vals.append(0.0)
                errs.append(0.0)
        offset = (k - (len(criteria) - 1) / 2) * width
        ax.bar(x + offset, vals, width=width, color=cfg.bar_colors[k % len(cfg.bar_colors)],
               yerr=errs, capsize=cfg.capsize, label=criterion)
    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.set_ylabel("Effective communication range (m)")
    ax.set_title("Q2 effective range by call type (bootstrap 95% CI)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend()
    paths = save(fig, cfg.outputs.effective_figure)
    print(f"[figure] {[str(p) for p in paths]}")


def plot_sensitivity(sens_rows: list[dict[str, object]]) -> None:
    """Plot threshold sweep and uniform-reduction sweep in two panels."""
    cfg = CFG.q2
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=cfg.plot_fig_wide)
    frame = pd.DataFrame(sens_rows)
    for cls in cfg.classes:
        # left panel: threshold sweep (one point per threshold)
        sub1 = frame[(frame["class"] == cls) & (frame["analysis"] == "threshold")]
        if not sub1.empty:
            ax1.plot(sub1["threshold"].astype(float), sub1["effective_m"].astype(float),
                     marker="o", markersize=cfg.sens_marker_size,
                     linewidth=cfg.sens_line_width, label=cls)
        # right panel: reduction sweep, restricted to the primary criterion
        # so each x has exactly one point (no zig-zag from mixed criteria).
        sub2 = frame[(frame["class"] == cls) &
                     (frame["analysis"] == "reduction") &
                     (frame["criterion"] == cfg.sens_reduction_criterion)]
        if not sub2.empty:
            ax2.plot(sub2["reduction"].astype(float), sub2["effective_m"].astype(float),
                     marker="o", markersize=cfg.sens_marker_size,
                     linewidth=cfg.sens_line_width, label=cls)
    ax1.set_xlabel("Recognition threshold (correlation)")
    ax1.set_ylabel("Effective range (m)")
    ax1.set_title("Threshold sensitivity")
    ax2.set_xlabel("Uniform fidelity reduction (fraction)")
    ax2.set_title(f"Reduction sensitivity ({cfg.sens_reduction_criterion} criterion)")
    for ax in (ax1, ax2):
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)
    paths = save(fig, cfg.outputs.sensitivity_figure)
    print(f"[figure] {[str(p) for p in paths]}")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    """Run the full Q2 pipeline and write all figures and tables."""
    np.random.seed(CFG.seed)
    distances, data = load_all()
    print(f"[data] classes={list(CFG.q2.classes)} metrics={list(CFG.q2.metrics)}")
    print(f"[data] distances={[int(d) for d in distances]} trials={CFG.q2.n_trials_expected}")

    out = CFG.q2.outputs
    desc_frames: list[pd.DataFrame] = []
    fused: dict[str, np.ndarray] = {}
    fits: dict[str, np.ndarray] = {}
    model_rows: list[dict[str, object]] = []
    boot: dict[str, np.ndarray] = {}

    for cls in CFG.q2.classes:
        fused[cls] = fuse_fidelity(data[cls])
        desc_frames.append(fidelity_descriptive(cls, data[cls], fused[cls], distances))
        params = fit_degradation(distances, fused[cls])
        fits[cls] = params
        gof = goodness_of_fit(distances, fused[cls], params)
        boot[cls] = bootstrap_params(
            distances, fused[cls], CFG.q2.bootstrap.n, CFG.q2.bootstrap.seed
        )
        model_rows.append(
            {
                "class": cls,
                "asymptote": round(float(params[0]), 6),
                "rate": round(float(params[1]), 6),
                "shape": round(float(params[2]), 6),
                "scale_m": CFG.q2.degradation.scale_m,
                "rmse": gof["rmse"],
                "r2": gof["r2"],
                "n_points": gof["n_points"],
                "n_bootstrap": int(boot[cls].shape[0]),
            }
        )
        print(
            f"[model] {cls}: a={params[0]:.4f} k={params[1]:.4f} "
            f"shape={params[2]:.4f} r2={gof['r2']:.4f}"
        )

    # ---- fidelity descriptive table ----
    desc = pd.concat(desc_frames, ignore_index=True)
    desc_path = path("tables_dir") / out.fidelity_table
    desc.to_csv(desc_path, index=False, encoding="utf-8-sig")
    print(f"[table] {desc_path}")

    # ---- degradation model table ----
    models = pd.DataFrame(model_rows)
    model_path = path("tables_dir") / out.model_table
    models.to_csv(model_path, index=False, encoding="utf-8-sig")
    print(f"[table] {model_path}")

    # ---- tiered effective ranges ----
    eff_rows: list[dict[str, object]] = []
    max_measured = float(distances[-1])
    for cls in CFG.q2.classes:
        for name in ("potential", "recognition", "reliable"):
            tau = float(getattr(CFG.q2.thresholds, name))
            point = effective_distance(fits[cls], tau)
            lower, upper = bootstrap_effective(boot[cls], tau)
            eff_rows.append(
                {
                    "class": cls,
                    "criterion": name,
                    "threshold": tau,
                    "effective_m": round(point, 3) if np.isfinite(point) else "inf",
                    "ci_low": lower if np.isfinite(lower) else "inf",
                    "ci_high": upper if np.isfinite(upper) else "inf",
                    "beyond_data": bool(np.isfinite(point) and point > max_measured),
                    "bootstrap_n": int(boot[cls].shape[0]),
                }
            )
    eff = pd.DataFrame(eff_rows)
    eff_path = path("tables_dir") / out.effective_table
    eff.to_csv(eff_path, index=False, encoding="utf-8-sig")
    print(f"[table] {eff_path}")

    # ---- sensitivity analyses ----
    sens_rows: list[dict[str, object]] = []
    for cls in CFG.q2.classes:
        for tau in CFG.q2.sensitivity.threshold_grid:
            d_tau = effective_distance(fits[cls], float(tau))
            sens_rows.append(
                {
                    "class": cls,
                    "analysis": "threshold",
                    "threshold": float(tau),
                    "reduction": 0.0,
                    "effective_m": round(d_tau, 3) if np.isfinite(d_tau) else "inf",
                }
            )
        for reduction in CFG.q2.sensitivity.reduction_grid:
            for criterion in CFG.q2.primary_criteria:
                tau = float(getattr(CFG.q2.thresholds, criterion))
                d_red = effective_distance(fits[cls], tau, float(reduction))
                sens_rows.append(
                    {
                        "class": cls,
                        "analysis": "reduction",
                        "threshold": tau,
                        "reduction": float(reduction),
                        "criterion": criterion,
                        "effective_m": round(d_red, 3) if np.isfinite(d_red) else "inf",
                    }
                )
    sens = pd.DataFrame(sens_rows)
    sens_path = path("tables_dir") / out.sensitivity_table
    sens.to_csv(sens_path, index=False, encoding="utf-8-sig")
    print(f"[table] {sens_path}")

    # ---- figures ----
    plot_fidelity(distances, fused)
    plot_degradation(distances, fused, fits)
    plot_effective(eff_rows)
    plot_sensitivity(sens_rows)

    # ---- console summary ----
    print("\n=== Degradation models ===")
    print(models.to_string(index=False))
    print("\n=== Effective ranges (tiered thresholds) ===")
    print(eff.to_string(index=False))
    print("\n=== Sensitivity: reliable criterion under reduction ===")
    rel = sens[(sens["analysis"] == "reduction") & (sens["criterion"] == "reliable")]
    print(rel.to_string(index=False))


if __name__ == "__main__":
    main()
