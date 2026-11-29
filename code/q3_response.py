"""Q3 - behavioural responses in marine playback experiments.

Pipeline
--------
1. Load the paired playback trials (one natural-call and one control trial
   per experiment) from Data02.
2. Descriptive response rates with Wilson intervals, split by context, call
   type, playback distance and observed group size.
3. Encode the eight head-up / vocal / approach response combinations and
   compare natural-call vs control distributions with a chi-square test and
   a label-permutation test.
4. Fit one common ridge-penalised logistic model (IRLS) to the overall
   response, each behaviour and each combination, with Context, CallType,
   Distance and Npenguins as predictors; report odds ratios and fit stats.
5. Two-part latency model per behaviour: the logistic gate decides whether
   a response occurs, then a log-linear latency model (adjusted for the
   corresponding response-intensity measure) predicts time-to-response with
   Duan smearing and bootstrap intervals.  Representative conditions are
   Npenguins = median and Distance = 50 / 100 / 150 m.
6. Write four figures and seven tables.

Every threshold, weight, path and plotting constant lives in config.yaml.
Only team number 26305945 is used for identity.

Usage::

    python code/q3_response.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import CFG, path  # noqa: E402
from plot_utils import save  # noqa: E402

Q = CFG.q3
BEHAVIORS = vars(Q.behaviors)
COLORS = vars(Q.plots.colors)
COMBO_LABELS = vars(Q.combo_labels)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic transform."""
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def wilson(events: int, n: int) -> tuple[float, float, float]:
    """Wilson score interval for one binomial proportion."""
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    z = float(Q.stats.wilson_z)
    p = events / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / den
    half = z * np.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / den
    return p, max(0.0, centre - half), min(1.0, centre + half)


def chi2_stat(type_code: np.ndarray, combo_code: np.ndarray, k: int) -> float:
    """Pearson chi-square of a 2 x k contingency table, computed directly."""
    counts = np.bincount(type_code * k + combo_code, minlength=2 * k).reshape(2, k).astype(float)
    row = counts.sum(axis=1, keepdims=True)
    col = counts.sum(axis=0, keepdims=True)
    expected = row * col / counts.sum()
    mask = expected > 0
    return float((((counts[mask] - expected[mask]) ** 2) / expected[mask]).sum())


def combo_series(frame: pd.DataFrame) -> np.ndarray:
    """Encode the three binary behaviours into one of eight combinations."""
    h = frame[Q.behaviors.head_up.flag].to_numpy(dtype=int)
    v = frame[Q.behaviors.vocal.flag].to_numpy(dtype=int)
    a = frame[Q.behaviors.approach.flag].to_numpy(dtype=int)
    letters = np.where(h == 1, "H", "") + np.where(v == 1, "V", "") + np.where(a == 1, "A", "")
    return np.where(letters == "", "none", letters)


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def load_data() -> pd.DataFrame:
    """Read the playback data, validate it and attach derived columns."""
    frame = pd.read_csv(ROOT / Q.data)
    if len(frame) != Q.n_rows_expected:
        raise ValueError(f"expected {Q.n_rows_expected} rows, got {len(frame)}")
    if frame[Q.columns.experiment].nunique() != Q.n_experiments_expected:
        raise ValueError("unexpected number of playback experiments")
    frame["combo"] = combo_series(frame)
    unknown = set(frame["combo"].unique()) - set(Q.combo_order)
    if unknown:
        raise ValueError(f"unexpected response combinations: {unknown}")
    edges = list(Q.factor_bins.distance_edges_m)
    labels = list(Q.factor_bins.distance_labels)
    frame["distance_bin"] = pd.cut(
        frame[Q.columns.distance], bins=edges, labels=labels, include_lowest=True
    ).astype(str)
    median = float(frame[Q.columns.group_size].median())
    frame["group_size_bin"] = np.where(
        frame[Q.columns.group_size].to_numpy(dtype=float) <= median,
        f"<={median:g}",
        f">{median:g}",
    )
    return frame


def design(
    frame: pd.DataFrame, interaction: bool = True, intensity_col: str | None = None
) -> tuple[np.ndarray, list[str]]:
    """Build the common model matrix (intercept + call type + context + ...).

    Args:
        frame: Rows to encode (training data or representative conditions).
        interaction: Include configured Context x CallType interaction terms.
        intensity_col: Optional response-intensity column appended (log1p).

    Returns:
        Tuple ``(matrix, term names)``.
    """
    cols: list[np.ndarray] = []
    names: list[str] = []
    cols.append(np.ones(len(frame), dtype=float))
    names.append("intercept")
    call = frame[Q.columns.call_type].to_numpy()
    context = frame[Q.columns.context].to_numpy()
    for ct in Q.call_types:
        cols.append((call == ct).astype(float))
        names.append(f"calltype_{ct}")
    for cx in list(Q.contexts)[1:]:
        cols.append((context == cx).astype(float))
        names.append(f"context_{cx}")
    if interaction and Q.model.interaction == "context_x_calltype":
        for cx in list(Q.contexts)[1:]:
            for ct in Q.call_types:
                cols.append(((context == cx) & (call == ct)).astype(float))
                names.append(f"{ct}_x_{cx}")
    distance = frame[Q.columns.distance].to_numpy(dtype=float)
    if Q.model.distance_transform == "log":
        distance = np.log(distance)
    cols.append(distance)
    names.append("log_distance")
    cols.append(frame[Q.columns.group_size].to_numpy(dtype=float) / Q.model.group_size_scale)
    names.append("group_size_scaled")
    if intensity_col is not None:
        value = frame[intensity_col].to_numpy(dtype=float)
        if Q.latency.intensity_transform == "log1p":
            value = np.log1p(np.maximum(value, 0.0))
        cols.append(value)
        names.append(f"log1p_{intensity_col}")
    return np.column_stack(cols), names


def targets(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """Binary outcomes for the common modelling framework."""
    out: dict[str, np.ndarray] = {"response": frame[Q.columns.response].to_numpy(dtype=int)}
    for name, b in BEHAVIORS.items():
        out[name] = frame[b.flag].to_numpy(dtype=int)
    combo = frame["combo"].to_numpy()
    for c in Q.combo_order:
        out[f"combo_{c}"] = (combo == c).astype(int)
    return out


# ---------------------------------------------------------------------------
# inference
# ---------------------------------------------------------------------------
def fit_logistic(X: np.ndarray, y: np.ndarray) -> dict:
    """Ridge-penalised logistic regression via iteratively reweighted LS."""
    reg = np.eye(X.shape[1]) / float(Q.model.C)
    reg[0, 0] = 0.0  # never penalise the intercept
    beta = np.zeros(X.shape[1], dtype=float)
    converged = False
    for _ in range(int(Q.model.max_iter)):
        p = sigmoid(X @ beta)
        w = np.clip(p * (1.0 - p), 1e-10, None)
        hessian = X.T @ (w[:, None] * X) + reg
        grad = X.T @ (y - p) - reg @ beta
        try:
            step = np.linalg.solve(hessian, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(hessian, grad, rcond=None)[0]
        beta = beta + step
        if float(np.max(np.abs(step))) < float(Q.model.tolerance):
            converged = True
            break
    p = sigmoid(X @ beta)
    w = np.clip(p * (1.0 - p), 1e-10, None)
    cov = np.linalg.pinv(X.T @ (w[:, None] * X) + reg)
    se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    eps = 1e-12
    ll = float(np.sum(y * np.log(np.clip(p, eps, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - p, eps, 1.0))))
    p0 = float(np.clip(y.mean(), eps, 1.0 - eps))
    ll0 = float(np.sum(y * np.log(p0) + (1.0 - y) * np.log(1.0 - p0)))
    k = X.shape[1]
    lr = max(0.0, 2.0 * (ll - ll0))
    return {
        "beta": beta,
        "se": se,
        "ll": ll,
        "ll0": ll0,
        "aic": 2.0 * k - 2.0 * ll,
        "lr": lr,
        "lr_p": float(stats.chi2.sf(lr, k - 1)),
        "r2": float(1.0 - ll / ll0) if ll0 != 0 else float("nan"),
        "converged": converged,
    }


def fit_latency(X: np.ndarray, y_log: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Ridge-stabilised Gaussian log-linear latency model with smearing."""
    reg = np.eye(X.shape[1]) * float(Q.latency.ridge)
    reg[0, 0] = 0.0
    beta = np.linalg.solve(X.T @ X + reg, X.T @ y_log)
    resid = y_log - X @ beta
    smear = float(np.exp(resid.mean())) if Q.latency.smearing else 1.0
    ss_res = float(resid @ resid)
    ss_tot = float(((y_log - y_log.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return beta, smear, r2


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------
def descriptive_tables(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Overall response rates and rates split by the four requested factors."""
    overall_rows = []
    metrics = {"response": Q.columns.response}
    metrics.update({name: b.flag for name, b in BEHAVIORS.items()})
    for typ in [Q.type_call, Q.type_control]:
        sub = frame[frame[Q.columns.type] == typ]
        for metric, col in metrics.items():
            events = int(sub[col].sum())
            rate, lo, hi = wilson(events, len(sub))
            overall_rows.append(
                dict(metric=metric, group=typ, n=len(sub), events=events,
                     rate=rate, ci_low=lo, ci_high=hi)
            )
    overall = pd.DataFrame(overall_rows)

    specs = [
        ("context", Q.columns.context),
        ("call_type", Q.columns.call_type),
        ("distance_bin", "distance_bin"),
        ("group_size_bin", "group_size_bin"),
        ("type", Q.columns.type),
    ]
    factor_rows = []
    for factor, col in specs:
        for level, sub in frame.groupby(col, sort=False, observed=True):
            for typ in [Q.type_call, Q.type_control]:
                g = sub[sub[Q.columns.type] == typ]
                if len(g) == 0:
                    continue
                events = int(g[Q.columns.response].sum())
                rate, lo, hi = wilson(events, len(g))
                factor_rows.append(
                    dict(factor=factor, level=str(level), type=typ, n=len(g),
                         events=events, rate=rate, ci_low=lo, ci_high=hi)
                )
    return overall, pd.DataFrame(factor_rows)


def combo_table(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Response-combination distribution and call-vs-control tests."""
    table = pd.crosstab(frame[Q.columns.type], frame["combo"])
    table = table.reindex(index=[Q.type_call, Q.type_control], columns=list(Q.combo_order), fill_value=0)
    chi2, chi2_p, dof, expected = stats.chi2_contingency(table.to_numpy(), correction=False)
    codes = pd.Categorical(frame["combo"], categories=list(Q.combo_order)).codes
    if np.any(codes < 0):
        raise ValueError("unmapped response combination")
    type_code = (frame[Q.columns.type].to_numpy() == Q.type_call).astype(int)
    k = len(Q.combo_order)
    observed = chi2_stat(type_code, codes, k)
    rng = np.random.default_rng(CFG.seed)
    n_perm = int(Q.stats.permutation_n)
    exceed = 0
    for _ in range(n_perm):
        shuffled = rng.permutation(type_code)
        if chi2_stat(shuffled, codes, k) >= observed - 1e-12:
            exceed += 1
    perm_p = (exceed + 1) / (n_perm + 1)
    min_expected = float(expected.min())

    rows = []
    for typ in [Q.type_call, Q.type_control]:
        n = int(table.loc[typ].sum())
        for c in Q.combo_order:
            events = int(table.loc[typ, c])
            rate, lo, hi = wilson(events, n)
            rows.append(
                dict(type=typ, combo=c, label=COMBO_LABELS[c], n=n, events=events,
                     proportion=rate, ci_low=lo, ci_high=hi,
                     chi2=float(chi2), chi2_p=float(chi2_p), dof=int(dof),
                     permutation_p=float(perm_p), min_expected_count=min_expected,
                     chi2_low_expected_warning=bool(min_expected < Q.stats.chi2_min_expected))
            )
    return pd.DataFrame(rows), dict(chi2=float(chi2), chi2_p=float(chi2_p),
                                    permutation_p=float(perm_p), dof=int(dof),
                                    min_expected=min_expected)


def model_tables(
    outcomes: dict[str, np.ndarray], fits: dict[str, dict], names: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Odds ratios for every term/target, plus goodness-of-fit rows."""
    effect_rows = []
    fit_rows = []
    z = float(Q.stats.wilson_z)
    for target, y in outcomes.items():
        fit = fits[target]
        for i, term in enumerate(names):
            coef = float(fit["beta"][i])
            se = float(fit["se"][i])
            with np.errstate(divide="ignore", invalid="ignore"):
                wald = coef / se if se > 0 else float("inf")
                p_value = float(2.0 * stats.norm.sf(abs(wald))) if np.isfinite(wald) else 0.0
            effect_rows.append(
                dict(target=target, term=term, coef=coef, se=se,
                     odds_ratio=float(np.exp(coef)),
                     or_ci_low=float(np.exp(coef - z * se)),
                     or_ci_high=float(np.exp(coef + z * se)),
                     wald_p=p_value, n_events=int(y.sum()))
            )
        fit_rows.append(
            dict(target=target, n=len(y), n_events=int(y.sum()),
                 loglik=fit["ll"], null_loglik=fit["ll0"], aic=fit["aic"],
                 lr_chi2=fit["lr"], df=len(names) - 1, lr_p=fit["lr_p"],
                 mcfadden_r2=fit["r2"], converged=bool(fit["converged"]))
        )
    return pd.DataFrame(effect_rows), pd.DataFrame(fit_rows)


def representative_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Representative condition grid (context x call type x distance)."""
    if Q.representative.group_size == "median":
        med = float(frame[Q.columns.group_size].median())
    else:
        med = float(Q.representative.group_size)
    rows = []
    for cx in Q.representative.contexts:
        for ct in Q.classes:
            for d in Q.representative.distances_m:
                rows.append(
                    {Q.columns.context: cx, Q.columns.call_type: ct,
                     Q.columns.distance: float(d), Q.columns.group_size: med}
                )
    return pd.DataFrame(rows), med


def latency_analysis(
    frame: pd.DataFrame, fits: dict[str, dict]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Two-part latency models and the required prediction table."""
    reps, med = representative_frame(frame)
    X_prob, _ = design(reps, interaction=True)
    rng = np.random.default_rng(CFG.seed)
    pred_rows: list[dict] = []
    model_rows: list[dict] = []

    for name, b in BEHAVIORS.items():
        p_response = sigmoid(X_prob @ fits[name]["beta"])
        # A call type with no observed instances of this behaviour cannot yield
        # a latency prediction ("no response" in the problem statement).
        seen_by_call_type = {
            ct: int(frame.loc[frame[Q.columns.call_type] == ct, b.flag].sum()) > 0
            for ct in Q.classes
        }
        mask = frame[b.flag].to_numpy(dtype=int) == 1
        mask &= frame[b.latency].notna().to_numpy()
        sub = frame.loc[mask].copy()
        y_log = np.log(np.maximum(sub[b.latency].to_numpy(dtype=float), float(Q.latency.epsilon_s)))
        intensity_median = float(np.median(sub[b.intensity].to_numpy(dtype=float)))
        reps_i = reps.copy()
        reps_i[b.intensity] = intensity_median
        X_lat, names_lat = design(sub, interaction=False, intensity_col=b.intensity)
        X_lat_rep, _ = design(reps_i, interaction=False, intensity_col=b.intensity)
        beta, smear, r2 = fit_latency(X_lat, y_log)
        point = np.exp(X_lat_rep @ beta) * smear

        n_boot = int(Q.latency.bootstrap_n)
        boot_pred = np.empty((n_boot, len(point)))
        boot_beta = np.empty((n_boot, len(beta)))
        for j in range(n_boot):
            idx = rng.integers(0, len(y_log), len(y_log))
            bb, sm, _ = fit_latency(X_lat[idx], y_log[idx])
            boot_pred[j] = np.exp(X_lat_rep @ bb) * sm
            boot_beta[j] = bb
        lo = np.quantile(boot_pred, float(Q.stats.alpha) / 2.0, axis=0)
        hi = np.quantile(boot_pred, 1.0 - float(Q.stats.alpha) / 2.0, axis=0)
        beta_lo = np.quantile(boot_beta, float(Q.stats.alpha) / 2.0, axis=0)
        beta_hi = np.quantile(boot_beta, 1.0 - float(Q.stats.alpha) / 2.0, axis=0)
        for i, term in enumerate(names_lat):
            model_rows.append(
                dict(behavior=name, term=term, coef=float(beta[i]),
                     ci_low=float(beta_lo[i]), ci_high=float(beta_hi[i]),
                     n=len(y_log), smearing=smear, r2=r2,
                     intensity_median=intensity_median)
            )

        for i, row in reps.iterrows():
            ct = row[Q.columns.call_type]
            d = int(row[Q.columns.distance])
            cell = frame[(frame[Q.columns.call_type] == ct) & (frame[Q.columns.distance] == d)]
            observed_any = int(cell[Q.columns.response].sum()) > 0
            usable = len(y_log) >= int(Q.latency.min_obs)
            # "No response" is an observed outcome under the condition, not a
            # model probability below a threshold; p_response is reported
            # separately together with the configured gate indicator.
            ok = observed_any and seen_by_call_type[ct] and usable
            gate_passed = bool(p_response[i] >= float(Q.model.probability_gate))
            pred_rows.append(
                dict(context=row[Q.columns.context], call_type=ct, distance_m=d,
                     npenguins=med, behavior=name, p_response=float(p_response[i]),
                     predicted_latency_s=float(point[i]) if ok else float("nan"),
                     ci_low=float(lo[i]) if ok else float("nan"),
                     ci_high=float(hi[i]) if ok else float("nan"),
                     intensity_value=intensity_median, gate_passed=gate_passed,
                     status="predicted" if ok else Q.latency.no_response_label)
            )

    preds = pd.DataFrame(pred_rows)
    marginal = []
    keys = ["call_type", "distance_m", "behavior"]
    for key, g in preds.groupby(keys, sort=False):
        valid = g[g["status"] == "predicted"]
        if len(valid) == 0:
            latency = lo = hi = float("nan")
            status = Q.latency.no_response_label
        else:
            latency = float(valid["predicted_latency_s"].mean())
            lo = float(valid["ci_low"].mean())
            hi = float(valid["ci_high"].mean())
            status = "predicted"
        marginal.append(
            dict(context=Q.representative.marginal_context, call_type=key[0],
                 distance_m=int(key[1]), npenguins=med, behavior=key[2],
                 p_response=float(g["p_response"].mean()),
                 predicted_latency_s=latency, ci_low=lo, ci_high=hi,
                 intensity_value=float(g["intensity_value"].iloc[0]),
                 gate_passed=bool(g["p_response"].mean() >= float(Q.model.probability_gate)),
                 status=status)
        )
    preds = pd.concat([preds, pd.DataFrame(marginal)], ignore_index=True)
    return preds, pd.DataFrame(model_rows)


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------
def figure_rates(overall: pd.DataFrame, by_factor: pd.DataFrame) -> None:
    """Overall behaviour rates and context-specific response rates."""
    fig, axes = plt.subplots(1, 2, figsize=tuple(Q.plots.fig_wide))
    left = overall[overall["metric"].isin(["response", *BEHAVIORS.keys()])]
    metrics = ["response", *BEHAVIORS.keys()]
    x = np.arange(len(metrics))
    for offset, typ in enumerate([Q.type_call, Q.type_control]):
        sub = left[left["group"] == typ].set_index("metric").reindex(metrics)
        shift = (offset - 0.5) * float(Q.plots.bar_width)
        axes[0].bar(x + shift, sub["rate"], width=Q.plots.bar_width,
                    yerr=[sub["rate"] - sub["ci_low"], sub["ci_high"] - sub["rate"]],
                    capsize=Q.plots.capsize, label=typ, color=COLORS.get(typ, "#888888"),
                    alpha=Q.plots.alpha)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metrics)
    axes[0].set_ylabel("proportion of trials")
    axes[0].set_title("Response rates: natural calls vs control")
    axes[0].legend(frameon=False)

    ctx = by_factor[by_factor["factor"] == "context"]
    levels = list(Q.contexts)
    x2 = np.arange(len(levels))
    for offset, typ in enumerate([Q.type_call, Q.type_control]):
        sub = ctx[ctx["type"] == typ].set_index("level").reindex(levels)
        shift = (offset - 0.5) * float(Q.plots.bar_width)
        axes[1].bar(x2 + shift, sub["rate"], width=Q.plots.bar_width,
                    yerr=[sub["rate"] - sub["ci_low"], sub["ci_high"] - sub["rate"]],
                    capsize=Q.plots.capsize, label=typ, color=COLORS.get(typ, "#888888"),
                    alpha=Q.plots.alpha)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(levels)
    axes[1].set_ylabel("response probability")
    axes[1].set_title("Response rate by behavioural context")
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.set_ylim(0.0, 1.0)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save(fig, Q.outputs.rates_figure)


def figure_combinations(combos: pd.DataFrame, info: dict) -> None:
    """Distribution of the eight response-behaviour combinations."""
    fig, ax = plt.subplots(figsize=tuple(Q.plots.fig_wide))
    order = list(Q.combo_order)
    x = np.arange(len(order))
    for offset, typ in enumerate([Q.type_call, Q.type_control]):
        sub = combos[combos["type"] == typ].set_index("combo").reindex(order)
        shift = (offset - 0.5) * float(Q.plots.bar_width)
        ax.bar(x + shift, sub["proportion"], width=Q.plots.bar_width,
               yerr=[sub["proportion"] - sub["ci_low"], sub["ci_high"] - sub["proportion"]],
               capsize=Q.plots.capsize, label=typ, color=COLORS.get(typ, "#888888"),
               alpha=Q.plots.alpha)
    ax.set_xticks(x)
    ax.set_xticklabels(order)
    ax.set_ylabel("probability of combination")
    ax.set_title(f"Response-combination distribution (permutation p = {info['permutation_p']:.4g})")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save(fig, Q.outputs.combo_figure)


def figure_latency(preds: pd.DataFrame) -> None:
    """Predicted response latency under representative conditions."""
    fig, axes = plt.subplots(1, len(BEHAVIORS), figsize=tuple(Q.plots.fig_wide), sharey=True)
    marginal = preds[preds["context"] == Q.representative.marginal_context]
    distances = [int(d) for d in Q.representative.distances_m]
    for ax, (name, _) in zip(axes, BEHAVIORS.items()):
        for ct in Q.classes:
            sub = marginal[(marginal["behavior"] == name) & (marginal["call_type"] == ct)]
            sub = sub.set_index("distance_m").reindex(distances)
            valid = sub["status"] == "predicted"
            if valid.any():
                ax.errorbar(sub.index[valid], sub["predicted_latency_s"][valid],
                            yerr=[(sub["predicted_latency_s"] - sub["ci_low"])[valid],
                                  (sub["ci_high"] - sub["predicted_latency_s"])[valid]],
                            marker="o", capsize=Q.plots.capsize, label=ct,
                            color=COLORS.get(ct, "#888888"))
            ax.scatter(sub.index[~valid], np.full(int((~valid).sum()), 0.0),
                       marker="x", color=COLORS.get(ct, "#888888"),
                       s=Q.plots.marker_size)
        ax.set_title(name)
        ax.set_xlabel("playback distance (m)")
        ax.set_xticks(distances)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("predicted response latency (s)")
    from matplotlib.lines import Line2D

    handles = [
        Line2D([0], [0], marker="o", linestyle="", color=COLORS.get(ct, "#888888"), label=ct)
        for ct in Q.classes
    ]
    handles.append(Line2D([0], [0], marker="x", linestyle="", color="#666666", label="no response"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles),
               frameon=False, fontsize="small")
    fig.suptitle("Latency by call type (x = no response under that condition)")
    fig.tight_layout(rect=[0.0, 0.08, 1.0, 0.95])
    save(fig, Q.outputs.latency_figure)


def figure_effects(effects: pd.DataFrame) -> None:
    """Odds-ratio forest plot for the three natural call types vs control."""
    focus = ["response", "head_up", "vocal", "approach", "combo_HVA"]
    focus = [f for f in focus if f in set(effects["target"])]
    terms = [f"calltype_{ct}" for ct in Q.call_types]
    rows = effects[effects["target"].isin(focus) & effects["term"].isin(terms)]
    fig, ax = plt.subplots(figsize=tuple(Q.plots.fig_tall))
    y = np.arange(len(rows))
    for i, (_, r) in enumerate(rows.iterrows()):
        ct = r["term"].replace("calltype_", "")
        ax.errorbar(r["odds_ratio"], i,
                    xerr=[[r["odds_ratio"] - r["or_ci_low"]], [r["or_ci_high"] - r["odds_ratio"]]],
                    fmt="o", color=COLORS.get(ct, "#888888"), capsize=Q.plots.capsize)
    ax.axvline(1.0, linestyle="--", color="#666666", linewidth=1.0)
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r.target} / {r.term.replace('calltype_', '')}" for _, r in rows.iterrows()])
    ax.set_xlabel("odds ratio vs control (log scale)")
    ax.set_title("Common logistic framework: call-type effects")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    save(fig, Q.outputs.effects_figure)


# ---------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------
def write_table(frame: pd.DataFrame, key: str) -> None:
    target = path("tables_dir") / getattr(Q.outputs, key)
    frame.to_csv(target, index=False, float_format="%.6f")
    print(f"[table] {target.name}: {len(frame)} rows")


def main() -> None:
    frame = load_data()
    overall, by_factor = descriptive_tables(frame)
    combos, combo_info = combo_table(frame)
    X, names = design(frame, interaction=True)
    outcomes = targets(frame)
    fits = {target: fit_logistic(X, y) for target, y in outcomes.items()}
    effects, fit = model_tables(outcomes, fits, names)
    preds, latency_models = latency_analysis(frame, fits)

    write_table(overall, "overall_table")
    write_table(by_factor, "factor_table")
    write_table(combos, "combo_table")
    write_table(effects, "effects_table")
    write_table(fit, "fit_table")
    write_table(latency_models, "latency_model_table")
    write_table(preds, "prediction_table")

    figure_rates(overall, by_factor)
    figure_combinations(combos, combo_info)
    figure_latency(preds)
    figure_effects(effects)

    call_rate = float(overall[(overall.metric == "response") & (overall.group == Q.type_call)]["rate"].iloc[0])
    ctrl_rate = float(overall[(overall.metric == "response") & (overall.group == Q.type_control)]["rate"].iloc[0])
    print("=== Q3 summary ===")
    print(f"trials: {len(frame)} / experiments: {frame[Q.columns.experiment].nunique()}")
    print(f"overall response: call {call_rate:.4f} vs control {ctrl_rate:.4f}")
    print(f"combination distribution: chi2 p={combo_info['chi2_p']:.4g}, "
          f"permutation p={combo_info['permutation_p']:.4g}")
    print(f"representative predictions: {len(preds)} rows "
          f"({int((preds.status == 'predicted').sum())} predicted, "
          f"{int((preds.status == Q.latency.no_response_label).sum())} no response)")
    print("figures:", ", ".join(
        [Q.outputs.rates_figure, Q.outputs.combo_figure, Q.outputs.latency_figure, Q.outputs.effects_figure]
    ))


if __name__ == "__main__":
    main()
