"""Q4 self-check / verification.

Run::

    python code/q4_verify.py

This is NOT a re-run of ``q4_scenario.py``.  It reads config.yaml with a plain
YAML loader, the Q2 / Q3 products and the raw playback CSV, then independently
recomputes every Q4 component (fidelity curve, combination / context / group
factors, ACE index, analytic radius, bootstrap-CI propagation, scenarios,
sensitivities and sample diagnostics) and compares each committed CSV column
by column.  It also enforces project discipline: seed, team tag, no secrets,
lowercase file names, dpi 300, fixed PDF metadata and monotone scenario logic.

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
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

with (ROOT / "config.yaml").open("r", encoding="utf-8") as _fh:
    CFG = yaml.safe_load(_fh)

Q4 = CFG["q4"]
Q2 = CFG["q2"]
Q3 = CFG["q3"]
TABLES = ROOT / CFG["paths"]["tables_dir"]
FIGURES = ROOT / CFG["paths"]["figures_dir"]
TOL = 2e-6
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
        print("=== Q4 verification ===")
        for i, (label, ok, detail) in enumerate(self.rows, start=1):
            flag = "PASS" if ok else "FAIL"
            suffix = f"  <- {detail}" if (not ok and detail) else ""
            print(f"[{flag}] {i:03d} {label}{suffix}")
        passed = sum(1 for _, ok, _ in self.rows if ok)
        failed = len(self.rows) - passed
        print("-" * 40)
        print(f"{passed} passed, {failed} failed")
        return 0 if failed == 0 else 1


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


def r6(value: float) -> float:
    return round(float(value), 6)


# ---------------------------------------------------------------------------
# independent reference model
# ---------------------------------------------------------------------------
class Reference:
    """Rebuild every empirical constant and index value from source files."""

    def __init__(self) -> None:
        self.models = pd.read_csv(TABLES / Q4["inputs"]["q2_models_table"])
        self.effective = pd.read_csv(TABLES / Q4["inputs"]["q2_effective_table"])
        self.overall = pd.read_csv(TABLES / Q4["inputs"]["q3_overall_table"])
        self.combos = pd.read_csv(TABLES / Q4["inputs"]["q3_combinations_table"])
        self.playback = pd.read_csv(ROOT / Q4["inputs"]["playback_data"])

        self.params = {
            str(row["class"]): (float(row["asymptote"]), float(row["rate"]),
                                float(row["shape"]))
            for _, row in self.models.iterrows()
        }
        self.scale = float(Q2["degradation"]["scale_m"])
        self.max_d = float(max(Q2["distances_m"]))
        self.low = float(Q2["thresholds"]["potential"])
        self.high = float(Q2["thresholds"]["reliable"])
        self.theta_rec = float(Q2["thresholds"]["recognition"])
        self.min_index = float(Q4["index"]["min_index"])
        self.weights = {k: float(v) for k, v in Q4["index"]["weights"].items()}
        self.schemes = {"baseline": self.weights}
        for name, w in Q4["index"]["weight_alternatives"].items():
            self.schemes[name] = {k: float(v) for k, v in w.items()}

        self.rec_ci = {}
        self.q2_beyond = set()
        for _, row in self.effective.iterrows():
            cls = str(row["class"])
            if row["criterion"] == "recognition":
                self.rec_ci[cls] = (float(row["ci_low"]), float(row["ci_high"]))
            if str(row["beyond_data"]).strip().lower() == "true":
                self.q2_beyond.add(cls)

        call_combos = self.combos[self.combos["type"] == Q3["type_call"]]
        self.min_expected = float(call_combos["min_expected_count"].min())
        self.low_expected = bool(
            call_combos["chi2_low_expected_warning"].astype(str)
            .str.lower().eq("true").any()
        )
        self.call_rate = float(
            self.overall.loc[
                (self.overall["metric"] == "response")
                & (self.overall["group"] == Q3["type_call"]), "rate"
            ].iloc[0]
        )

        frame = self.playback
        cols = Q3["columns"]
        self.call = frame[frame[cols["type"]] == Q3["type_call"]].copy()
        self.call["combo"] = self.combo_labels(self.call)
        self.cols = cols

        counts = Q4["index"]["combo_behavior_count"]
        self.n_max = float(max(counts.values()))
        self.order = list(Q4["index"]["combo_order"])
        self.prior = float(Q4["index"]["context_prior_strength"])
        self.combo = {}
        self.context = {}
        self.ctx_n = {}
        self.ctx_events = {}
        self.ctx_raw = {}
        for cls in Q4["classes"]:
            sub = self.call[self.call[cols["call_type"]] == cls]
            probs = {c: float((sub["combo"] == c).mean()) for c in self.order}
            self.combo[cls] = sum(counts[c] * p for c, p in probs.items()) / self.n_max
            num = den = 0.0
            for ctx in Q4["contexts"]:
                cell = sub[sub[cols["context"]] == ctx]
                n = int(len(cell))
                ev = int(cell[cols["response"]].sum())
                smoothed = (ev + self.prior * self.call_rate) / (n + self.prior)
                self.context[(cls, ctx)] = smoothed
                self.ctx_n[(cls, ctx)] = n
                self.ctx_events[(cls, ctx)] = ev
                self.ctx_raw[(cls, ctx)] = float(ev / n) if n else 0.0
                num += n * smoothed
                den += n
            self.context[(cls, Q4["marginal_context"])] = num / den
            self.ctx_n[(cls, Q4["marginal_context"])] = int(den)

        sizes = frame
        if Q4["group"]["deduplicate_by_experiment"]:
            sizes = frame.groupby(Q4["group"]["experiment_column"], as_index=False).first()
        observed = sizes[Q4["group"]["group_size_column"]].to_numpy(dtype=float)
        self.n_groups = int(len(observed))
        self.typical_n = int(round(float(np.quantile(observed, Q4["group"]["typical_quantile"]))))
        self.size_grid = sorted(
            {int(round(float(np.quantile(observed, q))))
             for q in Q4["group"]["size_quantiles"]}
        )
        distances = sorted({float(d) for d in frame[cols["distance"]]})
        self.min_obs_d = float(min(distances))
        self.max_obs_d = float(max(distances))
        self.n_distance_points = len(distances)

    @staticmethod
    def combo_labels(frame: pd.DataFrame) -> pd.Series:
        letters = Q4["index"]["combo_letters"]
        behaviors = Q3["behaviors"]
        parts = None
        for behavior, letter in letters.items():
            flag = behaviors[behavior]["flag"]
            column = np.where(frame[flag].to_numpy(dtype=int) == 1, letter, "")
            parts = column if parts is None else np.char.add(parts, column)
        return pd.Series(np.where(parts == "", "none", parts), index=frame.index)

    def grid(self) -> np.ndarray:
        step = float(Q4["signal"]["distance_grid_step_m"])
        base = np.arange(1.0, self.max_d + step, step)
        extra = np.asarray(
            [*Q2["distances_m"], *Q4["representative_distances_m"]], dtype=float
        )
        merged = np.unique(np.concatenate([base, extra]))
        return merged[merged <= self.max_d]

    def fidelity(self, d, cls: str, reduction: float = 0.0):
        a, k, shape = self.params[cls]
        x = np.asarray(d, dtype=float)
        return (1.0 - reduction) * (
            a + (1.0 - a) * np.exp(-k * (x / self.scale) ** shape)
        )

    def inverse(self, target: float, params, reduction: float) -> float:
        a, k, shape = params
        inner = target / (1.0 - reduction)
        if inner >= 1.0:
            return 0.0
        if inner <= a:
            return float("inf")
        ratio = (inner - a) / (1.0 - a)
        return float(self.scale * (-math.log(ratio) / k) ** (1.0 / shape))

    def evaluate(self, d, cls, ctx, theta, reduction, p, n, w):
        f = self.fidelity(d, cls, reduction)
        a_signal = np.clip((f - self.low) / (self.high - self.low), 0.0, 1.0)
        b_combo = self.combo[cls]
        b_ctx = self.context[(cls, ctx)]
        g = 1.0 - (1.0 - p) ** n
        kernel = b_combo ** w["combination"] * b_ctx ** w["context"] * g ** w["group"]
        base = a_signal ** w["signal"] * b_combo ** w["combination"] * b_ctx ** w["context"]
        recognisable = np.asarray(f) >= theta
        ace = np.where(recognisable, a_signal ** w["signal"] * kernel, 0.0)
        p_resp = np.where(recognisable, p * base, 0.0)
        return dict(f=f, a=a_signal, b_combo=b_combo, b_ctx=b_ctx, g=g,
                    kernel=kernel, recognisable=recognisable, ace=ace,
                    p_resp=p_resp, expected=n * p_resp)

    def index_distance(self, kernel: float, w, params, reduction: float) -> tuple[float, bool]:
        if kernel <= 0.0:
            return 0.0, True
        a_star = (self.min_index / kernel) ** (1.0 / w["signal"])
        if a_star > 1.0:
            return 0.0, True
        f_star = self.low + a_star * (self.high - self.low)
        return self.inverse(f_star, params, reduction), False

    def radius(self, cls, ctx, theta, reduction, p, n, w) -> dict:
        a, k, shape = self.params[cls]
        g = 1.0 - (1.0 - p) ** n
        kernel = (self.combo[cls] ** w["combination"]
                  * self.context[(cls, ctx)] ** w["context"]
                  * g ** w["group"])
        d_index, unreachable = self.index_distance(
            kernel, w, self.params[cls], reduction
        )
        d_rec = self.inverse(theta, self.params[cls], reduction)
        raw = min(d_index, d_rec)
        beyond = bool(raw > self.max_d) if np.isfinite(raw) else True
        cap = lambda v: (float(min(v, self.max_d)) if np.isfinite(v) else self.max_d)
        ci_low, ci_high = self.rec_ci[cls]
        log_term = -math.log((self.theta_rec - a) / (1.0 - a))

        def perturbed(distance_ci: float):
            rate_ci = log_term / (distance_ci / self.scale) ** shape
            return (a, rate_ci, shape)

        fast, slow = perturbed(ci_low), perturbed(ci_high)
        d_fast = min(
            self.index_distance(kernel, w, fast, reduction)[0],
            self.inverse(theta, fast, reduction),
        )
        d_slow = min(
            self.index_distance(kernel, w, slow, reduction)[0],
            self.inverse(theta, slow, reduction),
        )
        return dict(
            index_radius_m=r6(cap(d_index)),
            recognition_radius_m=r6(cap(d_rec)),
            recognition_ci_low_m=r6(ci_low),
            recognition_ci_high_m=r6(ci_high),
            effective_radius_m=r6(cap(raw)),
            radius_ci_low_m=r6(cap(d_fast)),
            radius_ci_high_m=r6(cap(d_slow)),
            beyond_data=beyond,
            index_unreachable=unreachable,
        )


# ---------------------------------------------------------------------------
# reference tables
# ---------------------------------------------------------------------------
def ref_weights(ref: Reference) -> pd.DataFrame:
    interpretations = Q4["index"]["component_interpretation"]
    rows = [
        dict(scheme=scheme, component=component, weight=r6(weight),
             functional_form=Q4["index"]["form"],
             ecological_interpretation=interpretations[component])
        for scheme, weights in ref.schemes.items()
        for component, weight in weights.items()
    ]
    return pd.DataFrame(rows)


def ref_components(ref: Reference) -> pd.DataFrame:
    w = ref.weights
    p = float(Q4["group"]["individual_response_prob"])
    n = ref.typical_n
    theta = float(Q4["signal"]["recognition_threshold"])
    grid = ref.grid()
    rows = []
    for cls in Q4["classes"]:
        for ctx in [*Q4["contexts"], Q4["marginal_context"]]:
            out = ref.evaluate(grid, cls, ctx, theta, 0.0, p, n, w)
            for i, d in enumerate(grid):
                rows.append(dict(
                    call_type=cls, context=ctx, distance_m=r6(d),
                    fidelity=r6(out["f"][i]),
                    signal_component=r6(out["a"][i]),
                    combo_component=r6(out["b_combo"]),
                    context_component=r6(out["b_ctx"]),
                    group_component=r6(out["g"]),
                    ace_index=r6(out["ace"][i]),
                    recognisable=bool(out["recognisable"][i]),
                    response_probability=r6(out["p_resp"][i]),
                    expected_responders=r6(out["expected"][i]),
                ))
    return pd.DataFrame(rows)


def ref_radius(ref: Reference) -> pd.DataFrame:
    w = ref.weights
    p = float(Q4["group"]["individual_response_prob"])
    n = ref.typical_n
    theta = float(Q4["signal"]["recognition_threshold"])
    rows = []
    for cls in Q4["classes"]:
        for ctx in [*Q4["contexts"], Q4["marginal_context"]]:
            rows.append(dict(
                call_type=cls, context=ctx,
                n_trials=ref.ctx_n.get((cls, ctx), 0), n_penguins=n,
                p_individual=p, min_index=ref.min_index,
                **ref.radius(cls, ctx, theta, 0.0, p, n, w),
            ))
    return pd.DataFrame(rows)


def ref_responders(ref: Reference) -> pd.DataFrame:
    w = ref.weights
    p = float(Q4["group"]["individual_response_prob"])
    n = ref.typical_n
    theta = float(Q4["signal"]["recognition_threshold"])
    grid = np.asarray(Q4["representative_distances_m"], dtype=float)
    rows = []
    for cls in Q4["classes"]:
        for ctx in [*Q4["contexts"], Q4["marginal_context"]]:
            out = ref.evaluate(grid, cls, ctx, theta, 0.0, p, n, w)
            for i, d in enumerate(grid):
                rows.append(dict(
                    call_type=cls, context=ctx, distance_m=r6(d),
                    n_penguins=n, p_individual=p,
                    signal_component=r6(out["a"][i]),
                    ace_index=r6(out["ace"][i]),
                    recognisable=bool(out["recognisable"][i]),
                    response_probability=r6(out["p_resp"][i]),
                    expected_responders=r6(out["expected"][i]),
                ))
    return pd.DataFrame(rows)


def ref_scenarios(ref: Reference) -> pd.DataFrame:
    w = ref.weights
    p = float(Q4["group"]["individual_response_prob"])
    n = ref.typical_n
    ctx = Q4["marginal_context"]
    d_ref = float(Q4["reference_distance_m"])
    theta0 = float(Q4["scenarios"]["baseline_threshold"])
    r0 = float(Q4["scenarios"]["baseline_reduction"])
    baseline = {}
    for cls in Q4["classes"]:
        baseline[cls] = (
            ref.radius(cls, ctx, theta0, r0, p, n, w)["effective_radius_m"],
            float(ref.evaluate(np.asarray([d_ref]), cls, ctx, theta0, r0,
                               p, n, w)["p_resp"][0]),
        )
    rows = []
    for cls in Q4["classes"]:
        for theta in Q4["scenarios"]["recognition_thresholds"]:
            for reduction in Q4["scenarios"]["fidelity_reductions"]:
                rad = ref.radius(cls, ctx, float(theta), float(reduction), p, n, w)
                out = ref.evaluate(np.asarray([d_ref]), cls, ctx, float(theta),
                                   float(reduction), p, n, w)
                p_resp = float(out["p_resp"][0])
                base_r, base_p = baseline[cls]
                rows.append(dict(
                    call_type=cls, context=ctx,
                    recognition_threshold=r6(theta),
                    fidelity_reduction=r6(reduction),
                    index_radius_m=rad["index_radius_m"],
                    recognition_radius_m=rad["recognition_radius_m"],
                    effective_radius_m=rad["effective_radius_m"],
                    radius_change_pct=r6(
                        100.0 * (rad["effective_radius_m"] / base_r - 1.0)
                        if base_r > 0 else 0.0),
                    ace_at_reference_m=r6(float(out["ace"][0])),
                    response_probability_at_reference_m=r6(p_resp),
                    expected_responders_at_reference_m=r6(float(out["expected"][0])),
                    response_probability_change_pct=r6(
                        100.0 * (p_resp / base_p - 1.0) if base_p > 0 else 0.0),
                    beyond_data=rad["beyond_data"],
                    index_unreachable=rad["index_unreachable"],
                ))
    return pd.DataFrame(rows)


def ref_sensitivity(ref: Reference) -> pd.DataFrame:
    w = ref.weights
    p0 = float(Q4["group"]["individual_response_prob"])
    n0 = ref.typical_n
    theta = float(Q4["signal"]["recognition_threshold"])
    ctx = Q4["marginal_context"]
    d_ref = float(Q4["reference_distance_m"])
    rows = []

    def add(analysis, cls, parameter, value, p, n, weights):
        rad = ref.radius(cls, ctx, theta, 0.0, p, n, weights)
        out = ref.evaluate(np.asarray([d_ref]), cls, ctx, theta, 0.0, p, n, weights)
        rows.append(dict(
            analysis=analysis, call_type=cls, parameter=parameter, value=value,
            n_penguins=n, p_individual=r6(p),
            group_component=r6(out["g"]),
            effective_radius_m=rad["effective_radius_m"],
            ace_at_reference_m=r6(float(out["ace"][0])),
            response_probability_at_reference_m=r6(float(out["p_resp"][0])),
            expected_responders_at_reference_m=r6(float(out["expected"][0])),
            beyond_data=rad["beyond_data"],
            index_unreachable=rad["index_unreachable"],
        ))

    for cls in Q4["classes"]:
        for p in Q4["group"]["probability_grid"]:
            add("individual_response_prob", cls, "p_individual", r6(p),
                float(p), n0, w)
        for n in ref.size_grid:
            add("group_size", cls, "n_penguins", int(n), p0, int(n), w)
        for scheme, weights in ref.schemes.items():
            add("weight_scheme", cls, "scheme", scheme, p0, n0, weights)
    return pd.DataFrame(rows)


def ref_diagnostics(ref: Reference) -> pd.DataFrame:
    z = float(Q4["sample_limits"]["wilson_z"])
    target = float(Q4["sample_limits"]["target_ci_half_width"])
    floor = float(Q4["sample_limits"]["variance_floor"])
    cols = ref.cols
    call = ref.call
    rows = []

    def append(scope, cls, ctx, n, events, raw_rate):
        den = 1.0 + z * z / n if n else 1.0
        half = (z / den * math.sqrt(
            raw_rate * (1.0 - raw_rate) / n + z * z / (4.0 * n * n)
        )) if n else float("nan")
        required = int(math.ceil(
            z * z * max(raw_rate * (1.0 - raw_rate), floor) / target ** 2
        )) if n else 0
        rows.append(dict(
            scope=scope, call_type=cls, context=ctx,
            n_trials=n, n_events=events, response_rate=r6(raw_rate),
            smoothed_response_rate=r6(ref.context.get((cls, ctx), raw_rate)),
            wilson_ci_half_width=r6(half), target_ci_half_width=target,
            required_n_for_target=required,
            min_expected_combo_count=r6(ref.min_expected),
            combo_low_expected_warning=ref.low_expected,
            min_observed_distance_m=ref.min_obs_d,
            max_observed_distance_m=ref.max_obs_d,
            n_distance_points=ref.n_distance_points,
            q2_max_distance_m=ref.max_d,
            q2_beyond_data_classes=len(ref.q2_beyond),
        ))

    for cls in Q4["classes"]:
        for ctx in Q4["contexts"]:
            cell = call[(call[cols["call_type"]] == cls) &
                        (call[cols["context"]] == ctx)]
            n = int(len(cell))
            events = int(cell[cols["response"]].sum())
            append("cell", cls, ctx, n, events, float(events / n) if n else 0.0)
        sub = call[call[cols["call_type"]] == cls]
        append("marginal", cls, Q4["marginal_context"], int(len(sub)),
               int(sub[cols["response"]].sum()),
               float(sub[cols["response"]].mean()))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# comparison machinery
# ---------------------------------------------------------------------------
def compare(ck: Checks, label: str, actual: pd.DataFrame,
            expected: pd.DataFrame, keys: list[str]) -> None:
    """Assert the committed CSV equals the independent recomputation."""
    ck.add(f"{label}: row count", len(actual) == len(expected),
           f"actual={len(actual)} expected={len(expected)}")
    ck.add(f"{label}: columns", list(actual.columns) == list(expected.columns),
           f"{list(actual.columns)} vs {list(expected.columns)}")
    a, e = actual.copy(), expected.copy()
    for col in keys:
        a[col] = a[col].astype(str)
        e[col] = e[col].astype(str)
    merged = a.merge(e, on=keys, how="inner", suffixes=("_actual", "_expected"))
    ck.add(f"{label}: all keys matched", len(merged) == len(a) == len(e),
           f"merged={len(merged)}")
    for col in e.columns:
        if col in keys:
            continue
        left, right = merged[f"{col}_actual"], merged[f"{col}_expected"]
        if pd.api.types.is_bool_dtype(right):
            ok = (left.astype(str).str.lower() == right.astype(str).str.lower()).all()
        elif pd.api.types.is_numeric_dtype(right):
            ok = bool(np.allclose(left.astype(float), right.astype(float),
                                  atol=TOL, rtol=0.0, equal_nan=True))
        else:
            ok = (left.astype(str) == right.astype(str)).all()
        ck.add(f"{label}: column {col}", ok)


def discipline(ck: Checks, ref: Reference) -> None:
    """Project-wide rules and cross-table logical consistency."""
    ck.add("config seed is 42", int(CFG["seed"]) == 42)
    ck.add("team id is 26305945", int(CFG["team"]["id"]) == 26305945)
    ck.add("q4 recognition threshold matches q2",
           abs(float(Q4["signal"]["recognition_threshold"])
               - float(Q2["thresholds"]["recognition"])) < 1e-9)
    ck.add("index weights sum to 1 (baseline)",
           abs(sum(ref.weights.values()) - 1.0) < 1e-9)
    for name, weights in ref.schemes.items():
        ck.add(f"index weights sum to 1 ({name})",
               abs(sum(weights.values()) - 1.0) < 1e-9)
    ck.add("min_index in (0, 1)", 0.0 < ref.min_index < 1.0)
    ck.add("all combo components in [0, 1]",
           all(0.0 <= v <= 1.0 for v in ref.combo.values()))
    ck.add("all context components in [0, 1]",
           all(0.0 <= v <= 1.0 for v in ref.context.values()))
    ck.add("playback group count matches Q3 expectation",
           ref.n_groups == int(Q3["n_experiments_expected"]))
    ck.add("typical group size is a positive integer", ref.typical_n > 0)

    stems = [Q4["outputs"][k] for k in
             ["index_figure", "radius_figure", "responders_figure",
              "sensitivity_figure"]]
    ck.add("all figure stems lowercase_underscore",
           all(LOWER_NAME.match(s) for s in stems))
    table_names = [Q4["outputs"][k] for k in
                   ["weights_table", "components_table", "radius_table",
                    "responders_table", "scenarios_table", "sensitivity_table",
                    "diagnostics_table"]]
    ck.add("all table stems lowercase_underscore",
           all(LOWER_NAME.match(Path(s).stem) for s in table_names))
    for stem in stems:
        png, pdf = FIGURES / f"{stem}.png", FIGURES / f"{stem}.pdf"
        ck.add(f"{stem}.png exists and non-empty",
               png.is_file() and png.stat().st_size > 1000)
        ck.add(f"{stem}.pdf exists and non-empty",
               pdf.is_file() and pdf.stat().st_size > 1000)
        ck.add(f"{stem}.png dpi == 300",
               png_dpi(png) is not None and abs(png_dpi(png) - 300.0) < 1.0)
        stamp = str(CFG["plot"]["pdf_creation_date"])
        expected_stamp = ("D:" + stamp[:4] + stamp[5:7] + stamp[8:10]
                          + stamp[11:13] + stamp[14:16] + stamp[17:19] + "Z")
        ck.add(f"{stem}.pdf has fixed CreationDate",
               expected_stamp.encode() in pdf.read_bytes())

    q4_tables = [TABLES / name for name in table_names]
    ck.add("no NaN in any Q4 table",
           all(pd.read_csv(p).isna().sum().sum() == 0 for p in q4_tables))
    script = (ROOT / "code" / "q4_scenario.py").read_text(encoding="utf-8")
    ck.add("no token patterns in Q4 script",
           not SECRET_PATTERN.search(script))
    ck.add("no token patterns in Q4 tables",
           all(not SECRET_PATTERN.search(p.read_text(encoding="utf-8", errors="ignore"))
               for p in q4_tables))
    other_ids = [x for x in re.findall(r"\b\d{8}\b", script)
                 if x != "26305945"]
    ck.add("only team id 26305945 in Q4 script", not other_ids)

    radius = pd.read_csv(TABLES / Q4["outputs"]["radius_table"])
    scenarios = pd.read_csv(TABLES / Q4["outputs"]["scenarios_table"])
    sensitivity = pd.read_csv(TABLES / Q4["outputs"]["sensitivity_table"])
    ck.add("ACE radius never exceeds recognition radius",
           bool((radius["effective_radius_m"] <=
                 radius["recognition_radius_m"] + TOL).all()))
    ck.add("radius CI brackets point estimate",
           bool((radius["radius_ci_low_m"] <= radius["effective_radius_m"] + TOL).all()
                and (radius["radius_ci_high_m"] >=
                     radius["effective_radius_m"] - TOL).all()))
    ck.add("Q2 bootstrap CI brackets recognition radius",
           bool((radius["recognition_ci_low_m"] <=
                 radius["recognition_radius_m"] + TOL).all()
                and (radius["recognition_ci_high_m"] >=
                     radius["recognition_radius_m"] - TOL).all()))
    for cls in Q4["classes"]:
        sub = scenarios[(scenarios["call_type"] == cls) &
                        (scenarios["recognition_threshold"] ==
                         float(Q4["scenarios"]["baseline_threshold"]))]
        vals = sub.sort_values("fidelity_reduction")["effective_radius_m"].to_numpy()
        ck.add(f"{cls}: radius non-increasing with fidelity loss",
               bool(np.all(np.diff(vals) <= TOL)))
        share = sensitivity[(sensitivity["analysis"] == "individual_response_prob") &
                            (sensitivity["call_type"] == cls)]
        pv = share.sort_values("value")["effective_radius_m"].to_numpy()
        ck.add(f"{cls}: radius non-decreasing with response share",
               bool(np.all(np.diff(pv) >= -TOL)))
    theta_hi = float(max(Q4["scenarios"]["recognition_thresholds"]))
    theta_lo = float(Q4["scenarios"]["baseline_threshold"])
    ck.add("raised recognition threshold never increases radius",
           all(
               float(scenarios[(scenarios["call_type"] == cls) &
                               (scenarios["recognition_threshold"] == theta_hi) &
                               (scenarios["fidelity_reduction"] == 0.0)]
                     ["effective_radius_m"].iloc[0])
               <= float(scenarios[(scenarios["call_type"] == cls) &
                                  (scenarios["recognition_threshold"] == theta_lo) &
                                  (scenarios["fidelity_reduction"] == 0.0)]
                        ["effective_radius_m"].iloc[0]) + TOL
               for cls in Q4["classes"]
           ))
    ck.add("all weight schemes present in sensitivity table",
           sensitivity[sensitivity["analysis"] == "weight_scheme"]["value"].nunique()
           == len(ref.schemes))
    ck.add("noise scenarios cover 5%-20% fidelity loss",
           set(scenarios["fidelity_reduction"].unique()) ==
           set(float(x) for x in Q4["scenarios"]["fidelity_reductions"]))
    diag = pd.read_csv(TABLES / Q4["outputs"]["diagnostics_table"])
    ck.add("diagnostics flag low expected combo counts",
           bool(diag["combo_low_expected_warning"].astype(str).str.lower().eq("true").all()))
    ck.add("required sample size exceeds observed cells",
           bool((diag["required_n_for_target"] > diag["n_trials"]).all()))


def main() -> int:
    ck = Checks()
    ref = Reference()
    discipline(ck, ref)

    specs = [
        ("weights", Q4["outputs"]["weights_table"], ref_weights(ref),
         ["scheme", "component"]),
        ("components", Q4["outputs"]["components_table"], ref_components(ref),
         ["call_type", "context", "distance_m"]),
        ("radius", Q4["outputs"]["radius_table"], ref_radius(ref),
         ["call_type", "context"]),
        ("responders", Q4["outputs"]["responders_table"], ref_responders(ref),
         ["call_type", "context", "distance_m"]),
        ("scenarios", Q4["outputs"]["scenarios_table"], ref_scenarios(ref),
         ["call_type", "context", "recognition_threshold", "fidelity_reduction"]),
        ("sensitivity", Q4["outputs"]["sensitivity_table"], ref_sensitivity(ref),
         ["analysis", "call_type", "parameter", "value"]),
        ("diagnostics", Q4["outputs"]["diagnostics_table"], ref_diagnostics(ref),
         ["scope", "call_type", "context"]),
    ]
    for label, name, expected, keys in specs:
        actual = pd.read_csv(TABLES / name)
        compare(ck, label, actual, expected, keys)
    return ck.report()


if __name__ == "__main__":
    raise SystemExit(main())
