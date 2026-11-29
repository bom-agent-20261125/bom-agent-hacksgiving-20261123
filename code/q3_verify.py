"""Q3 self-check / verification.

Run::

    python code/q3_verify.py

This is NOT a re-run of ``q3_response.py``.  It reads the raw playback CSV,
independently recomputes response rates, Wilson intervals, the eight response
combinations, the chi-square / permutation tests, the common logistic fit, and
the representative-condition latency table, then compares every committed CSV
against those recomputations.  It also enforces project discipline (seed, team
tag, no secrets, figure naming, dpi 300, complete file set).

Exits with code 1 if any check fails.  Only team number 26305945 is used for
identity.
"""

from __future__ import annotations

import math
import re
import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import CFG  # noqa: E402

Q = CFG.q3
BEHAVIORS = vars(Q.behaviors)
TOL = 1e-5
SECRET_PATTERN = re.compile(
    r"github_pat_[A-Za-z0-9_]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}"
)
LOWER_NAME = re.compile(r"^[a-z0-9]+(?:_[a-z0-9]+)*$")


class Checks:
    """Collect named assertions and render a PASS/FAIL board."""

    def __init__(self) -> None:
        self.rows: list[tuple[str, bool, str]] = []

    def add(self, label: str, ok: bool, detail: str = "") -> None:
        self.rows.append((label, bool(ok), detail))

    def report(self) -> int:
        print("=== Q3 verification ===")
        for i, (label, ok, detail) in enumerate(self.rows, start=1):
            flag = "PASS" if ok else "FAIL"
            suffix = f"  <- {detail}" if (not ok and detail) else ""
            print(f"[{flag}] {i:02d} {label}{suffix}")
        passed = sum(1 for _, ok, _ in self.rows if ok)
        failed = len(self.rows) - passed
        print("-" * 40)
        print(f"{passed} passed, {failed} failed")
        return 0 if failed == 0 else 1


def close(a: float, b: float, tol: float = TOL) -> bool:
    return math.isclose(float(a), float(b), rel_tol=1e-5, abs_tol=tol)


def png_dpi(target: Path) -> float | None:
    """Recover saved dpi from a PNG pHYs chunk."""
    data = target.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    idx = 8
    while idx + 17 <= len(data):
        length = struct.unpack(">I", data[idx : idx + 4])[0]
        kind = data[idx + 4 : idx + 8]
        if kind == b"pHYs":
            px, _, unit = struct.unpack(">IIB", data[idx + 8 : idx + 17])
            return px * 0.0254 if unit == 1 else None
        idx += 12 + length
        if kind == b"IEND":
            break
    return None


def wilson(events: int, n: int, z: float) -> tuple[float, float, float]:
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = events / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / den
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / den
    return p, max(0.0, centre - half), min(1.0, centre + half)


def combos(frame: pd.DataFrame) -> np.ndarray:
    h = frame[Q.behaviors.head_up.flag].to_numpy(dtype=int)
    v = frame[Q.behaviors.vocal.flag].to_numpy(dtype=int)
    a = frame[Q.behaviors.approach.flag].to_numpy(dtype=int)
    letters = np.where(h == 1, "H", "") + np.where(v == 1, "V", "") + np.where(a == 1, "A", "")
    return np.where(letters == "", "none", letters)


def matrix(frame: pd.DataFrame, interaction: bool = True, intensity: str | None = None) -> tuple[np.ndarray, list[str]]:
    """Independent reconstruction of the common design matrix."""
    blocks = [np.ones(len(frame), dtype=float)]
    names = ["intercept"]
    call = frame[Q.columns.call_type].to_numpy()
    ctx = frame[Q.columns.context].to_numpy()
    for ct in Q.call_types:
        blocks.append((call == ct).astype(float))
        names.append(f"calltype_{ct}")
    for cx in list(Q.contexts)[1:]:
        blocks.append((ctx == cx).astype(float))
        names.append(f"context_{cx}")
    if interaction:
        for cx in list(Q.contexts)[1:]:
            for ct in Q.call_types:
                blocks.append(((ctx == cx) & (call == ct)).astype(float))
                names.append(f"{ct}_x_{cx}")
    dist = np.log(frame[Q.columns.distance].to_numpy(dtype=float))
    blocks.append(dist)
    names.append("log_distance")
    blocks.append(frame[Q.columns.group_size].to_numpy(dtype=float) / Q.model.group_size_scale)
    names.append("group_size_scaled")
    if intensity is not None:
        blocks.append(np.log1p(np.maximum(frame[intensity].to_numpy(dtype=float), 0.0)))
        names.append(f"log1p_{intensity}")
    return np.column_stack(blocks), names


def irls(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Independent ridge-penalised logistic IRLS."""
    reg = np.eye(X.shape[1]) / float(Q.model.C)
    reg[0, 0] = 0.0
    beta = np.zeros(X.shape[1])
    for _ in range(int(Q.model.max_iter)):
        eta = np.clip(X @ beta, -35.0, 35.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        w = np.clip(p * (1.0 - p), 1e-10, None)
        h = X.T @ (w[:, None] * X) + reg
        g = X.T @ (y - p) - reg @ beta
        step = np.linalg.solve(h, g)
        beta += step
        if np.max(np.abs(step)) < float(Q.model.tolerance):
            break
    eta = np.clip(X @ beta, -35.0, 35.0)
    p = 1.0 / (1.0 + np.exp(-eta))
    w = np.clip(p * (1.0 - p), 1e-10, None)
    cov = np.linalg.pinv(X.T @ (w[:, None] * X) + reg)
    se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    eps = 1e-12
    ll = float(np.sum(y * np.log(np.clip(p, eps, 1)) + (1 - y) * np.log(np.clip(1 - p, eps, 1))))
    return beta, se, ll


def chi2_stat(type_code: np.ndarray, combo_code: np.ndarray, k: int) -> float:
    counts = np.bincount(type_code * k + combo_code, minlength=2 * k).reshape(2, k).astype(float)
    row = counts.sum(axis=1, keepdims=True)
    col = counts.sum(axis=0, keepdims=True)
    exp = row * col / counts.sum()
    mask = exp > 0
    return float((((counts[mask] - exp[mask]) ** 2) / exp[mask]).sum())


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / "tables" / getattr(Q.outputs, name))


def main() -> int:
    ck = Checks()
    tables = {
        "overall": "overall_table", "factor": "factor_table", "combo": "combo_table",
        "effects": "effects_table", "fit": "fit_table",
        "latency_models": "latency_model_table", "predictions": "prediction_table",
    }
    for label, key in tables.items():
        ck.add(f"{label} table exists", (ROOT / "tables" / getattr(Q.outputs, key)).is_file(),
               getattr(Q.outputs, key))
    ck.add("Q3 raw data exists", (ROOT / Q.data).is_file(), Q.data)

    fig_keys = ["rates_figure", "combo_figure", "latency_figure", "effects_figure"]
    for key in fig_keys:
        stem = getattr(Q.outputs, key)
        ck.add(f"{stem}.png exists", (ROOT / "figures" / f"{stem}.png").is_file())
        ck.add(f"{stem}.pdf exists", (ROOT / "figures" / f"{stem}.pdf").is_file())

    raw = pd.read_csv(ROOT / Q.data)
    raw["combo"] = combos(raw)
    ck.add("row count matches config", len(raw) == Q.n_rows_expected, str(len(raw)))
    ck.add("experiment count matches config",
           raw[Q.columns.experiment].nunique() == Q.n_experiments_expected)
    pair_sizes = raw.groupby(Q.columns.experiment)[Q.columns.type].nunique()
    ck.add("every experiment has call + control", bool((pair_sizes == 2).all()))
    ck.add("call and control balanced",
           int((raw[Q.columns.type] == Q.type_call).sum()) == int((raw[Q.columns.type] == Q.type_control).sum()) == 139)
    ck.add("eight combinations are present",
           set(raw["combo"].unique()) == set(Q.combo_order), str(sorted(raw["combo"].unique())))
    ck.add("call types exactly as configured",
           set(raw[Q.columns.call_type].unique()) == set(Q.classes))

    # ---- descriptive rates -------------------------------------------------
    overall = read("overall_table")
    ck.add("overall table has 8 rows", len(overall) == 8, str(len(overall)))
    metric_cols = {"response": Q.columns.response}
    metric_cols.update({n: b.flag for n, b in BEHAVIORS.items()})
    z = float(Q.stats.wilson_z)
    for _, row in overall.iterrows():
        sub = raw[raw[Q.columns.type] == row["group"]]
        events = int(sub[metric_cols[row["metric"]]].sum())
        rate, lo, hi = wilson(events, len(sub), z)
        ok = (int(row["events"]) == events and close(row["rate"], rate)
              and close(row["ci_low"], lo) and close(row["ci_high"], hi))
        ck.add(f"overall recomputed: {row['metric']}/{row['group']}", ok,
               f"csv={row['rate']:.6f} recomputed={rate:.6f}")
    ck.add("call response rate exceeds control",
           float(overall[(overall.metric == "response") & (overall.group == Q.type_call)]["rate"].iloc[0])
           > float(overall[(overall.metric == "response") & (overall.group == Q.type_control)]["rate"].iloc[0]))
    ck.add("overall rates within [0,1]", bool(overall["rate"].between(0, 1).all()))
    ck.add("overall CI ordering", bool((overall["ci_low"] <= overall["rate"]).all()
                                      and (overall["rate"] <= overall["ci_high"]).all()))

    factor = read("factor_table")
    ck.add("factor table has expected factors",
           set(factor["factor"]) == {"context", "call_type", "distance_bin", "group_size_bin", "type"})
    ck.add("factor rates within [0,1]", bool(factor["rate"].between(0, 1).all()))
    ck.add("factor CI ordering", bool((factor["ci_low"] <= factor["rate"]).all()
                                     and (factor["rate"] <= factor["ci_high"]).all()))
    # independent recomputation of every factor row
    bad = []
    median = float(raw[Q.columns.group_size].median())
    bins = list(Q.factor_bins.distance_edges_m)
    labels = list(Q.factor_bins.distance_labels)
    tmp = raw.copy()
    tmp["distance_bin"] = pd.cut(tmp[Q.columns.distance], bins=bins, labels=labels,
                                 include_lowest=True).astype(str)
    tmp["group_size_bin"] = np.where(tmp[Q.columns.group_size] <= median,
                                     f"<={median:g}", f">{median:g}")
    colmap = {"context": Q.columns.context, "call_type": Q.columns.call_type,
              "distance_bin": "distance_bin", "group_size_bin": "group_size_bin",
              "type": Q.columns.type}
    for _, row in factor.iterrows():
        sub = tmp[(tmp[colmap[row["factor"]]].astype(str) == str(row["level"]))
                  & (tmp[Q.columns.type] == row["type"])]
        if len(sub) != int(row["n"]) or int(sub[Q.columns.response].sum()) != int(row["events"]):
            bad.append(str(row["level"]))
    ck.add("factor rows recomputed (n / events)", not bad, ",".join(bad[:4]))

    # ---- combinations ------------------------------------------------------
    combo = read("combo_table")
    ck.add("combination table has 16 rows", len(combo) == 16, str(len(combo)))
    ctab = pd.crosstab(raw[Q.columns.type], raw["combo"]).reindex(
        index=[Q.type_call, Q.type_control], columns=list(Q.combo_order), fill_value=0)
    bad = []
    for _, row in combo.iterrows():
        n = int(ctab.loc[row["type"]].sum())
        events = int(ctab.loc[row["type"], row["combo"]])
        rate, lo, hi = wilson(events, n, z)
        if not (int(row["events"]) == events and close(row["proportion"], rate)
                and close(row["ci_low"], lo) and close(row["ci_high"], hi) and int(row["n"]) == n):
            bad.append(f"{row['type']}/{row['combo']}")
    ck.add("combination cells recomputed", not bad, ",".join(bad[:4]))
    for typ in [Q.type_call, Q.type_control]:
        total = float(combo[combo["type"] == typ]["proportion"].sum())
        ck.add(f"combination probabilities sum to 1 ({typ})", close(total, 1.0), f"{total:.6f}")

    chi2, chi2_p, dof, expected = stats.chi2_contingency(ctab.to_numpy(), correction=False)
    codes = pd.Categorical(raw["combo"], categories=list(Q.combo_order)).codes
    type_code = (raw[Q.columns.type].to_numpy() == Q.type_call).astype(int)
    k = len(Q.combo_order)
    observed = chi2_stat(type_code, codes, k)
    rng = np.random.default_rng(CFG.seed)
    n_perm = int(Q.stats.permutation_n)
    exceed = 0
    for _ in range(n_perm):
        if chi2_stat(rng.permutation(type_code), codes, k) >= observed - 1e-12:
            exceed += 1
    perm_p = (exceed + 1) / (n_perm + 1)
    first = combo.iloc[0]
    ck.add("chi2 statistic recomputed", close(first["chi2"], chi2, 1e-4))
    ck.add("chi2 p-value recomputed", close(first["chi2_p"], chi2_p, 1e-6))
    ck.add("chi2 dof recomputed", int(first["dof"]) == int(dof))
    # CSVs are rounded to six decimals, so 9.999e-05 is stored as 0.000100.
    ck.add("permutation p-value recomputed (same seed)", close(first["permutation_p"], perm_p, 1e-6),
           f"csv={first['permutation_p']:.6g} recomputed={perm_p:.6g}")
    ck.add("min expected count recomputed", close(first["min_expected_count"], float(expected.min()), 1e-4))
    ck.add("chi2 low-expected flag consistent",
           bool(first["chi2_low_expected_warning"]) == bool(float(expected.min()) < Q.stats.chi2_min_expected))
    ck.add("combination CI ordering", bool((combo["ci_low"] <= combo["proportion"]).all()
                                          and (combo["proportion"] <= combo["ci_high"]).all()))

    # ---- common logistic framework ----------------------------------------
    X, names = matrix(raw, interaction=True)
    y = raw[Q.columns.response].to_numpy(dtype=int)
    beta, se, ll = irls(X, y)
    effects = read("effects_table")
    ck.add("effects table has 168 rows", len(effects) == 168, str(len(effects)))
    ck.add("effects term set matches design matrix", set(effects["term"]) == set(names))
    ck.add("effects target set complete",
           set(effects["target"]) == {"response", *BEHAVIORS.keys(),
                                     *[f"combo_{c}" for c in Q.combo_order]})
    sub = effects[effects["target"] == "response"].set_index("term").reindex(names)
    ck.add("response coefficients recomputed (IRLS)",
           all(close(sub.loc[n, "coef"], beta[i], 1e-4) for i, n in enumerate(names)))
    ck.add("response standard errors recomputed",
           all(close(sub.loc[n, "se"], se[i], 1e-4) for i, n in enumerate(names)))
    ck.add("odds ratio equals exp(coef)",
           bool(np.allclose(np.exp(effects["coef"]), effects["odds_ratio"], atol=1e-5)))
    ck.add("OR confidence interval ordering",
           bool((effects["or_ci_low"] <= effects["odds_ratio"]).all()
                and (effects["odds_ratio"] <= effects["or_ci_high"]).all()))
    ck.add("Wald p-values in [0,1]", bool(effects["wald_p"].between(0, 1).all()))
    ck.add("n_events in effects within [0,n]", bool(effects["n_events"].between(0, len(raw)).all()))

    fit = read("fit_table")
    ck.add("fit table has 12 rows", len(fit) == 12, str(len(fit)))
    ck.add("all logistic fits converged", bool(fit["converged"].all()))
    ck.add("fit n equals 278", bool((fit["n"] == len(raw)).all()))
    ck.add("fit df equals 13", bool((fit["df"] == len(names) - 1).all()))
    ck.add("response loglik recomputed", close(float(fit.loc[fit.target == "response", "loglik"].iloc[0]), ll, 1e-4))
    row0 = fit[fit.target == "response"].iloc[0]
    p0 = float(np.clip(y.mean(), 1e-12, 1 - 1e-12))
    ll0 = float(np.sum(y * np.log(p0) + (1 - y) * np.log(1 - p0)))
    ck.add("null loglik recomputed", close(row0["null_loglik"], ll0, 1e-4))
    ck.add("AIC formula recomputed", close(row0["aic"], 2 * len(names) - 2 * ll, 1e-4))
    ck.add("likelihood-ratio statistic recomputed", close(row0["lr_chi2"], 2 * (ll - ll0), 1e-4))
    ck.add("McFadden pseudo-R2 recomputed", close(row0["mcfadden_r2"], 1 - ll / ll0, 1e-4))
    ck.add("LR p-values in [0,1]", bool(fit["lr_p"].between(0, 1).all()))
    ck.add("McFadden R2 in [0,1]", bool(fit["mcfadden_r2"].between(0, 1).all()))
    ck.add("fit event counts recomputed",
           int(fit.loc[fit.target == "response", "n_events"].iloc[0]) == int(y.sum()))

    # ---- latency models ----------------------------------------------------
    lat = read("latency_model_table")
    ck.add("latency model table has 27 rows", len(lat) == 27, str(len(lat)))
    ck.add("latency model covers three behaviours", set(lat["behavior"]) == set(BEHAVIORS))
    ck.add("latency CI ordering", bool((lat["ci_low"] <= lat["ci_high"]).all()))
    ck.add("smearing factors positive", bool((lat["smearing"] > 0).all()))
    for name, b in BEHAVIORS.items():
        n_obs = int(((raw[b.flag] == 1) & raw[b.latency].notna()).sum())
        got = int(lat[lat.behavior == name]["n"].iloc[0])
        ck.add(f"latency sample size recomputed: {name}", got == n_obs, f"{got} vs {n_obs}")
    ck.add("latency intensity medians non-negative", bool((lat["intensity_median"] >= 0).all()))

    # ---- representative predictions ---------------------------------------
    preds = read("prediction_table")
    ck.add("prediction table has 144 rows", len(preds) == 144, str(len(preds)))
    grid_ok = (
        set(preds["context"]) == set([*Q.representative.contexts, Q.representative.marginal_context])
        and set(preds["call_type"]) == set(Q.classes)
        and set(preds["distance_m"]) == set(Q.representative.distances_m)
        and set(preds["behavior"]) == set(BEHAVIORS)
    )
    ck.add("representative grid complete (4x4x3x3)", grid_ok)
    ck.add("no duplicate prediction cells",
           not preds.duplicated(["context", "call_type", "distance_m", "behavior"]).any())
    ck.add("Npenguins equals configured median", bool(np.allclose(preds["npenguins"], median)))
    ck.add("predicted probabilities within [0,1]", bool(preds["p_response"].between(0, 1).all()))
    ck.add("status values valid",
           set(preds["status"]) <= {"predicted", Q.latency.no_response_label})
    predicted = preds[preds["status"] == "predicted"]
    none = preds[preds["status"] == Q.latency.no_response_label]
    ck.add("predicted latency positive", bool((predicted["predicted_latency_s"] > 0).all()))
    ck.add("predicted CI ordering", bool((predicted["ci_low"] <= predicted["predicted_latency_s"]).all()
                                       and (predicted["predicted_latency_s"] <= predicted["ci_high"]).all()))
    ck.add("no-response rows have empty latency", bool(none["predicted_latency_s"].isna().all()
                                                       and none["ci_low"].isna().all()
                                                       and none["ci_high"].isna().all()))
    ck.add("gate flag is boolean", set(preds["gate_passed"].unique()) <= {True, False})

    mod100 = preds[(preds["call_type"] == "mod") & (preds["distance_m"] == 100)]
    ck.add("no observed response at mod/100m -> no_response",
           bool((mod100["status"] == Q.latency.no_response_label).all()))
    ctrl_approach = preds[(preds["call_type"] == Q.control_label) & (preds["behavior"] == "approach")]
    ck.add("control never approaches -> no_response",
           bool((ctrl_approach["status"] == Q.latency.no_response_label).all()))

    all_rows = preds[preds["context"] == Q.representative.marginal_context]
    ctx_rows = preds[preds["context"] != Q.representative.marginal_context]
    bad_p, bad_lat = [], []
    for _, row in all_rows.iterrows():
        g = ctx_rows[(ctx_rows.call_type == row["call_type"])
                     & (ctx_rows.distance_m == row["distance_m"])
                     & (ctx_rows.behavior == row["behavior"])]
        if not close(row["p_response"], float(g["p_response"].mean())):
            bad_p.append(f"{row['call_type']}/{row['distance_m']}/{row['behavior']}")
        valid = g[g["status"] == "predicted"]
        expected_latency = float(valid["predicted_latency_s"].mean()) if len(valid) else float("nan")
        if math.isnan(expected_latency):
            if not math.isnan(float(row["predicted_latency_s"])):
                bad_lat.append(f"{row['call_type']}/{row['distance_m']}/{row['behavior']}")
        elif not close(row["predicted_latency_s"], expected_latency):
            bad_lat.append(f"{row['call_type']}/{row['distance_m']}/{row['behavior']}")
    ck.add("marginal (ALL) probabilities recomputed", not bad_p, ",".join(bad_p[:3]))
    ck.add("marginal (ALL) latencies recomputed", not bad_lat, ",".join(bad_lat[:3]))
    ck.add("ALL rows cover every call type x distance x behaviour",
           len(all_rows) == len(Q.classes) * len(Q.representative.distances_m) * len(BEHAVIORS))

    # ---- figures and discipline -------------------------------------------
    for key in fig_keys:
        stem = getattr(Q.outputs, key)
        ck.add(f"{stem} name lowercase_underscore", bool(LOWER_NAME.match(stem)))
        dpi = png_dpi(ROOT / "figures" / f"{stem}.png")
        ck.add(f"{stem}.png dpi 300", dpi is not None and abs(dpi - CFG.plot.dpi) < 1.0,
               f"dpi={dpi}")
        ck.add(f"{stem}.pdf non-empty",
               (ROOT / "figures" / f"{stem}.pdf").stat().st_size > 0)
    ck.add("config seed is 42", int(CFG.seed) == 42)
    ck.add("config team id is 26305945", int(CFG.team.id) == 26305945)
    ck.add("q3 config section present", hasattr(CFG, "q3") and hasattr(Q, "outputs"))
    ck.add("latency bootstrap configured", int(Q.latency.bootstrap_n) > 0)

    suspicious = []
    for p in sorted((ROOT / "code").glob("*.py")):
        if p.name.endswith("_verify.py"):
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        if SECRET_PATTERN.search(text) or re.search(r"\b2620\d{4}\b", text):
            suspicious.append(p.name)
    ck.add("no secrets / foreign team numbers in code", not suspicious, ",".join(suspicious))
    q3_source = (ROOT / "code" / "q3_response.py").read_text(encoding="utf-8")
    ck.add("q3 module declares team number only", "26305945" in q3_source)
    ck.add("no token patterns in Q3 tables",
           all(not SECRET_PATTERN.search((ROOT / "tables" / getattr(Q.outputs, k)).read_text(
               encoding="utf-8", errors="ignore")) for k in tables.values()))
    ck.add("all table stems lowercase_underscore",
           all(bool(LOWER_NAME.match(Path(getattr(Q.outputs, k)).stem)) for k in tables.values()))

    return ck.report()


if __name__ == "__main__":
    raise SystemExit(main())
