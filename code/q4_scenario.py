"""Q4 - acoustic communication effectiveness index and conservation scenarios.

The model integrates three empirical layers produced by Q2 / Q3:

* ``tab_q2_models.csv``          -> fidelity curve F(d) for each call type,
* ``tab_q3_*.csv`` + Data02      -> response-combination probabilities and
                                    context-specific response rates,
* ``Data02`` group sizes        -> typical group size N and its quantiles.

Communication effectiveness is a **weighted geometric mean** of four unit
components (each in [0, 1], so any failed dimension collapses the index)::

    ACE(d, c, x; theta, r, p, N)
        = 1{F_r(d) >= theta}
        * A(d)^w_signal
        * B_combo(c)^w_combination
        * B_context(c, x)^w_context
        * G(N, p)^w_group

    A(d)       = clip((F_r(d) - tau_pot) / (tau_rel - tau_pot), 0, 1)
    B_combo(c) = sum_k n_k * P_k(c) / n_max       (n_k = number of behaviours)
    B_context  = Beta-smoothed response rate of call type c in context x
    G(N, p)    = 1 - (1 - p)^N                    (>= 1 responding individual)
    F_r(d)     = (1 - r) * F(d)                   (uniform fidelity loss)

``theta`` is the recognition threshold; ``r`` the uniform fidelity reduction
caused by ambient noise / adverse sea state. The effective communication
radius is the largest d where both ``F_r(d) >= theta`` and ``ACE >= min_index``;
because every component is monotone in d it is solved analytically by inverting
the Q2 stretched-exponential curve instead of using a numerical root finder.

The expected number of responders to one playback is
``E(d) = N * p * A(d)^w_signal * B_combo^w_combination * B_context^w_context``
(the group component is intentionally excluded to avoid counting p twice).

All thresholds, weights, grids and paths come from ``config.yaml``. This
module writes only figures/ and tables/; prose belongs to Overleaf.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import CFG, path  # noqa: E402
from plot_utils import save  # noqa: E402

Q4 = CFG.q4
Q2 = CFG.q2
Q3 = CFG.q3
TABLES = path("tables_dir")


def _as_dict(namespace) -> dict:
    """Return a plain dict view of a config SimpleNamespace."""
    return dict(vars(namespace))


def _r(value: float) -> float:
    """Round a finite value for stable CSV output."""
    return round(float(value), 6)


def _clip_distance(value: float, max_d: float) -> tuple[float, bool]:
    """Cap a solved distance at the measured range and flag extrapolation."""
    if not np.isfinite(value):
        return float(max_d), True
    return float(min(value, max_d)), bool(value > max_d)


# ---------------------------------------------------------------------------
# empirical inputs
# ---------------------------------------------------------------------------
def load_inputs() -> dict:
    """Read Q2 / Q3 products and the playback data used by the index."""
    models = pd.read_csv(TABLES / Q4.inputs.q2_models_table)
    effective = pd.read_csv(TABLES / Q4.inputs.q2_effective_table)
    overall = pd.read_csv(TABLES / Q4.inputs.q3_overall_table)
    combos = pd.read_csv(TABLES / Q4.inputs.q3_combinations_table)
    playback = pd.read_csv(ROOT / Q4.inputs.playback_data)

    params = {}
    for _, row in models.iterrows():
        cls = str(row["class"])
        params[cls] = np.array(
            [float(row["asymptote"]), float(row["rate"]), float(row["shape"])]
        )
        if abs(float(row["scale_m"]) - float(Q2.degradation.scale_m)) > 1e-9:
            raise ValueError("q2 model scale_m disagrees with config.yaml")

    classes = list(Q4.classes)
    if sorted(params) != sorted(classes):
        raise ValueError("q2 model classes do not match q4.classes")

    call_rate = float(
        overall.loc[
            (overall["metric"] == "response")
            & (overall["group"] == Q3.type_call),
            "rate",
        ].iloc[0]
    )

    recognition_ci = {}
    q2_beyond = set()
    for _, row in effective.iterrows():
        cls = str(row["class"])
        if row["criterion"] == "recognition":
            recognition_ci[cls] = (float(row["ci_low"]), float(row["ci_high"]))
        if str(row["beyond_data"]).strip().lower() == "true":
            q2_beyond.add(cls)

    call_combos = combos[combos["type"] == Q3.type_call]
    min_expected = float(call_combos["min_expected_count"].min())
    low_expected_warning = bool(
        call_combos["chi2_low_expected_warning"].astype(str)
        .str.lower().eq("true").any()
    )

    return dict(
        params=params,
        overall=overall,
        combos=combos,
        playback=playback,
        call_rate=call_rate,
        recognition_ci=recognition_ci,
        q2_beyond=q2_beyond,
        min_expected=min_expected,
        low_expected_warning=low_expected_warning,
    )


def combo_label(frame: pd.DataFrame) -> pd.Series:
    """Reproduce the Q3 eight-category response-combination label."""
    letters = _as_dict(Q4.index.combo_letters)
    flags = _as_dict(Q3.behaviors)
    pieces = None
    for behavior, letter in letters.items():
        flag = getattr(flags[behavior], "flag")
        column = np.where(frame[flag].to_numpy(dtype=int) == 1, letter, "")
        pieces = column if pieces is None else np.char.add(pieces, column)
    return pd.Series(np.where(pieces == "", "none", pieces), index=frame.index)


def empirical_components(data: dict) -> dict:
    """Compute every context / combination / group constant used by ACE."""
    frame = data["playback"]
    cols = Q3.columns
    call = frame[frame[cols.type] == Q3.type_call].copy()
    call["combo"] = combo_label(call)

    behavior_count = _as_dict(Q4.index.combo_behavior_count)
    n_max = float(max(behavior_count.values()))
    order = list(Q4.index.combo_order)
    prior = float(Q4.index.context_prior_strength)
    p_global = data["call_rate"]

    combo_component: dict[str, float] = {}
    combo_probabilities: dict[str, dict[str, float]] = {}
    context_component: dict[tuple[str, str], float] = {}
    context_n: dict[tuple[str, str], int] = {}
    context_events: dict[tuple[str, str], int] = {}
    context_rate: dict[tuple[str, str], float] = {}

    for cls in Q4.classes:
        sub = call[call[cols.call_type] == cls]
        probabilities = {
            combo: float((sub["combo"] == combo).mean()) for combo in order
        }
        combo_probabilities[cls] = probabilities
        combo_component[cls] = float(
            sum(behavior_count[k] * v for k, v in probabilities.items()) / n_max
        )
        weighted_num = 0.0
        weighted_den = 0.0
        for ctx in Q4.contexts:
            cell = sub[sub[cols.context] == ctx]
            n = int(len(cell))
            events = int(cell[cols.response].sum())
            smoothed = (events + prior * p_global) / (n + prior)
            context_component[(cls, ctx)] = smoothed
            context_n[(cls, ctx)] = n
            context_events[(cls, ctx)] = events
            context_rate[(cls, ctx)] = float(events / n) if n else 0.0
            weighted_num += n * smoothed
            weighted_den += n
        context_component[(cls, Q4.marginal_context)] = float(
            weighted_num / weighted_den
        )
        context_n[(cls, Q4.marginal_context)] = int(weighted_den)

    sizes = frame
    if Q4.group.deduplicate_by_experiment:
        sizes = frame.groupby(Q4.group.experiment_column, as_index=False).first()
    observed_sizes = sizes[Q4.group.group_size_column].to_numpy(dtype=float)
    typical_n = int(round(float(np.quantile(observed_sizes, Q4.group.typical_quantile))))
    size_grid = sorted(
        {
            int(round(float(np.quantile(observed_sizes, q))))
            for q in Q4.group.size_quantiles
        }
    )
    distances = sorted({float(d) for d in frame[cols.distance]})

    return dict(
        combo=combo_component,
        combo_probabilities=combo_probabilities,
        context=context_component,
        context_n=context_n,
        context_events=context_events,
        context_rate=context_rate,
        typical_n=typical_n,
        size_grid=size_grid,
        n_groups=int(len(observed_sizes)),
        observed_min_distance_m=float(min(distances)),
        observed_max_distance_m=float(max(distances)),
        n_distance_points=len(distances),
    )


def weight_schemes() -> dict[str, dict[str, float]]:
    """Baseline plus the configured alternative weight allocations."""
    schemes = {"baseline": _as_dict(Q4.index.weights)}
    for name, weights in _as_dict(Q4.index.weight_alternatives).items():
        schemes[name] = {k: float(v) for k, v in _as_dict(weights).items()}
    for name, weights in schemes.items():
        total = sum(float(v) for v in weights.values())
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"weights of scheme {name} sum to {total}, not 1")
    return {k: {w: float(v) for w, v in vv.items()} for k, vv in schemes.items()}


# ---------------------------------------------------------------------------
# index algebra
# ---------------------------------------------------------------------------
def fidelity(distance, params: np.ndarray, reduction: float = 0.0):
    """Q2 fitted fidelity, optionally scaled by a uniform loss r."""
    asymptote, rate, shape = params
    scale = float(Q2.degradation.scale_m)
    x = np.asarray(distance, dtype=float)
    return (1.0 - reduction) * (
        asymptote + (1.0 - asymptote) * np.exp(-rate * (x / scale) ** shape)
    )


def inverse_fidelity(target: float, params: np.ndarray, reduction: float) -> float:
    """Analytic inverse of ``(1-r) F(d) = target`` (Q2 equation)."""
    asymptote, rate, shape = params
    scale = float(Q2.degradation.scale_m)
    inner_target = target / (1.0 - reduction)
    if inner_target >= 1.0:
        return 0.0
    if inner_target <= asymptote:
        return float("inf")
    ratio = (inner_target - asymptote) / (1.0 - asymptote)
    return float(scale * (-math.log(ratio) / rate) ** (1.0 / shape))


def group_component(n: int, p: float) -> float:
    """Probability that at least one of N penguins responds."""
    return 1.0 - (1.0 - p) ** n


def distance_grid() -> np.ndarray:
    """Dense distance grid plus every measured / representative distance."""
    max_d = float(max(Q2.distances_m))
    step = float(Q4.signal.distance_grid_step_m)
    base = np.arange(1.0, max_d + step, step)
    extra = np.asarray(
        [*Q2.distances_m, *Q4.representative_distances_m], dtype=float
    )
    grid = np.unique(np.concatenate([base, extra]))
    return grid[grid <= max_d]


def signal_component(
    distance, params: np.ndarray, reduction: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return (fidelity, normalised recognisability A) at distance d."""
    f = fidelity(distance, params, reduction)
    low = float(Q2.thresholds.potential)
    high = float(Q2.thresholds.reliable)
    return f, np.clip((f - low) / (high - low), 0.0, 1.0)


def evaluate(
    distance,
    cls: str,
    context: str,
    theta: float,
    reduction: float,
    p: float,
    n: int,
    weights: dict[str, float],
    const: dict,
    inputs: dict,
) -> dict:
    """Evaluate all index components at one or many distances."""
    params = inputs["params"][cls]
    f, a = signal_component(distance, params, reduction)
    w_s = weights["signal"]
    w_c = weights["combination"]
    w_x = weights["context"]
    w_g = weights["group"]
    b_combo = const["combo"][cls]
    b_context = const["context"][(cls, context)]
    g = group_component(n, p)
    k = b_combo**w_c * b_context**w_x * g**w_g
    base = a**w_s * b_combo**w_c * b_context**w_x
    recognisable = np.asarray(f) >= theta
    ace = np.where(recognisable, a**w_s * k, 0.0)
    response_probability = np.where(recognisable, p * base, 0.0)
    return dict(
        fidelity=np.asarray(f, dtype=float),
        signal_component=np.asarray(a, dtype=float),
        combo_component=float(b_combo),
        context_component=float(b_context),
        group_component=float(g),
        ace_index=np.asarray(ace, dtype=float),
        recognisable=np.asarray(recognisable, dtype=bool),
        response_probability=np.asarray(response_probability, dtype=float),
        expected_responders=np.asarray(n * response_probability, dtype=float),
        kernel=float(k),
    )


def effective_radius(
    cls: str,
    context: str,
    theta: float,
    reduction: float,
    p: float,
    n: int,
    weights: dict[str, float],
    const: dict,
    inputs: dict,
) -> dict:
    """Solve the ACE radius analytically and propagate Q2 bootstrap CI."""
    max_d = float(max(Q2.distances_m))
    w_s = weights["signal"]
    k = (
        const["combo"][cls] ** weights["combination"]
        * const["context"][(cls, context)] ** weights["context"]
        * group_component(n, p) ** weights["group"]
    )
    params = inputs["params"][cls]
    unreachable = False

    def solve_index(params_: np.ndarray) -> float:
        """ACE-constrained distance for one (possibly perturbed) fidelity curve."""
        nonlocal unreachable
        if k <= 0.0:
            unreachable = True
            return 0.0
        a_star = (float(Q4.index.min_index) / k) ** (1.0 / w_s)
        if a_star > 1.0:
            unreachable = True
            return 0.0
        low = float(Q2.thresholds.potential)
        high = float(Q2.thresholds.reliable)
        f_star = low + a_star * (high - low)
        return inverse_fidelity(f_star, params_, reduction)

    d_index_raw = solve_index(params)
    d_rec_raw = inverse_fidelity(theta, params, reduction)
    raw = min(d_index_raw, d_rec_raw)
    radius, beyond = _clip_distance(raw, max_d)
    index_radius, _ = _clip_distance(d_index_raw, max_d)
    recognition_radius, _ = _clip_distance(d_rec_raw, max_d)

    # Propagate Q2's bootstrap CI on the recognition distance by converting
    # its endpoints into equivalent decay rates, then re-solving both branches.
    ci_low, ci_high = inputs["recognition_ci"].get(cls, (radius, radius))
    asymptote, _, shape = params
    scale = float(Q2.degradation.scale_m)
    theta_rec = float(Q2.thresholds.recognition)
    log_term = -math.log((theta_rec - asymptote) / (1.0 - asymptote))

    def params_at(distance_ci: float) -> np.ndarray:
        rate_ci = log_term / (distance_ci / scale) ** shape
        return np.array([asymptote, rate_ci, shape])

    params_fast = params_at(ci_low)     # shorter range -> steeper decay
    params_slow = params_at(ci_high)    # longer range  -> shallower decay
    low_raw = min(solve_index(params_fast),
                  inverse_fidelity(theta, params_fast, reduction))
    high_raw = min(solve_index(params_slow),
                   inverse_fidelity(theta, params_slow, reduction))
    radius_ci_low, _ = _clip_distance(low_raw, max_d)
    radius_ci_high, _ = _clip_distance(high_raw, max_d)

    return dict(
        index_radius_m=_r(index_radius),
        recognition_radius_m=_r(recognition_radius),
        recognition_ci_low_m=_r(ci_low),
        recognition_ci_high_m=_r(ci_high),
        effective_radius_m=_r(radius),
        radius_ci_low_m=_r(radius_ci_low),
        radius_ci_high_m=_r(radius_ci_high),
        beyond_data=beyond,
        index_unreachable=unreachable,
    )


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------
def write_weights_table(schemes: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Document the index function and the ecological meaning of weights."""
    interpretations = _as_dict(Q4.index.component_interpretation)
    rows = []
    for scheme, weights in schemes.items():
        for component, weight in weights.items():
            rows.append(
                dict(
                    scheme=scheme,
                    component=component,
                    weight=_r(weight),
                    functional_form=Q4.index.form,
                    ecological_interpretation=interpretations[component],
                )
            )
    return pd.DataFrame(rows)


def write_components_table(
    schemes: dict, const: dict, inputs: dict
) -> pd.DataFrame:
    """Baseline ACE components over the configured distance grid."""
    weights = schemes["baseline"]
    p = float(Q4.group.individual_response_prob)
    n = const["typical_n"]
    theta = float(Q4.signal.recognition_threshold)
    rows = []
    for cls in Q4.classes:
        for context in [*Q4.contexts, Q4.marginal_context]:
            grid = distance_grid()
            out = evaluate(grid, cls, context, theta, 0.0, p, n, weights, const, inputs)
            for i, d in enumerate(grid):
                rows.append(
                    dict(
                        call_type=cls,
                        context=context,
                        distance_m=_r(d),
                        fidelity=_r(out["fidelity"][i]),
                        signal_component=_r(out["signal_component"][i]),
                        combo_component=_r(out["combo_component"]),
                        context_component=_r(out["context_component"]),
                        group_component=_r(out["group_component"]),
                        ace_index=_r(out["ace_index"][i]),
                        recognisable=bool(out["recognisable"][i]),
                        response_probability=_r(out["response_probability"][i]),
                        expected_responders=_r(out["expected_responders"][i]),
                    )
                )
    return pd.DataFrame(rows)


def write_radius_table(schemes: dict, const: dict, inputs: dict) -> pd.DataFrame:
    """Baseline ACE radius per call type and context, with Q2 CI propagation."""
    weights = schemes["baseline"]
    p = float(Q4.group.individual_response_prob)
    n = const["typical_n"]
    theta = float(Q4.signal.recognition_threshold)
    rows = []
    for cls in Q4.classes:
        for context in [*Q4.contexts, Q4.marginal_context]:
            radius = effective_radius(
                cls, context, theta, 0.0, p, n, weights, const, inputs
            )
            rows.append(
                dict(
                    call_type=cls,
                    context=context,
                    n_trials=const["context_n"].get((cls, context), 0),
                    n_penguins=n,
                    p_individual=p,
                    min_index=float(Q4.index.min_index),
                    **{k: _r(v) if isinstance(v, float) else v
                       for k, v in radius.items()},
                )
            )
    return pd.DataFrame(rows)


def write_responders_table(
    schemes: dict, const: dict, inputs: dict
) -> pd.DataFrame:
    """Expected responders to one playback at the Q3 representative distances."""
    weights = schemes["baseline"]
    p = float(Q4.group.individual_response_prob)
    n = const["typical_n"]
    theta = float(Q4.signal.recognition_threshold)
    rows = []
    for cls in Q4.classes:
        for context in [*Q4.contexts, Q4.marginal_context]:
            grid = np.asarray(Q4.representative_distances_m, dtype=float)
            out = evaluate(grid, cls, context, theta, 0.0, p, n, weights, const, inputs)
            for i, d in enumerate(grid):
                rows.append(
                    dict(
                        call_type=cls,
                        context=context,
                        distance_m=_r(d),
                        n_penguins=n,
                        p_individual=p,
                        signal_component=_r(out["signal_component"][i]),
                        ace_index=_r(out["ace_index"][i]),
                        recognisable=bool(out["recognisable"][i]),
                        response_probability=_r(out["response_probability"][i]),
                        expected_responders=_r(out["expected_responders"][i]),
                    )
                )
    return pd.DataFrame(rows)


def write_scenarios_table(schemes: dict, const: dict, inputs: dict) -> pd.DataFrame:
    """Noise / recognition-threshold scenarios for radius and response chance."""
    weights = schemes["baseline"]
    p = float(Q4.group.individual_response_prob)
    n = const["typical_n"]
    context = Q4.marginal_context
    ref_d = float(Q4.reference_distance_m)
    base_theta = float(Q4.scenarios.baseline_threshold)
    base_reduction = float(Q4.scenarios.baseline_reduction)
    baseline = {}
    for cls in Q4.classes:
        radius = effective_radius(
            cls, context, base_theta, base_reduction, p, n, weights, const, inputs
        )
        out = evaluate(
            np.asarray([ref_d]), cls, context, base_theta, base_reduction,
            p, n, weights, const, inputs,
        )
        baseline[cls] = dict(
            radius=radius["effective_radius_m"],
            p_response=float(out["response_probability"][0]),
        )

    rows = []
    for cls in Q4.classes:
        for theta in Q4.scenarios.recognition_thresholds:
            for reduction in Q4.scenarios.fidelity_reductions:
                radius = effective_radius(
                    cls, context, float(theta), float(reduction), p, n,
                    weights, const, inputs,
                )
                out = evaluate(
                    np.asarray([ref_d]), cls, context, float(theta),
                    float(reduction), p, n, weights, const, inputs,
                )
                p_response = float(out["response_probability"][0])
                expected = float(out["expected_responders"][0])
                ace = float(out["ace_index"][0])
                r0 = baseline[cls]["radius"]
                p0 = baseline[cls]["p_response"]
                rows.append(
                    dict(
                        call_type=cls,
                        context=context,
                        recognition_threshold=_r(theta),
                        fidelity_reduction=_r(reduction),
                        index_radius_m=_r(radius["index_radius_m"]),
                        recognition_radius_m=_r(radius["recognition_radius_m"]),
                        effective_radius_m=_r(radius["effective_radius_m"]),
                        radius_change_pct=_r(
                            100.0 * (radius["effective_radius_m"] / r0 - 1.0)
                            if r0 > 0 else 0.0
                        ),
                        ace_at_reference_m=_r(ace),
                        response_probability_at_reference_m=_r(p_response),
                        expected_responders_at_reference_m=_r(expected),
                        response_probability_change_pct=_r(
                            100.0 * (p_response / p0 - 1.0) if p0 > 0 else 0.0
                        ),
                        beyond_data=radius["beyond_data"],
                        index_unreachable=radius["index_unreachable"],
                    )
                )
    return pd.DataFrame(rows)


def write_sensitivity_table(
    schemes: dict, const: dict, inputs: dict
) -> pd.DataFrame:
    """Response-share, group-size and index-weight sensitivity analyses."""
    weights = schemes["baseline"]
    p0 = float(Q4.group.individual_response_prob)
    n0 = const["typical_n"]
    theta = float(Q4.signal.recognition_threshold)
    ref_d = float(Q4.reference_distance_m)
    context = Q4.marginal_context
    rows = []

    def add(analysis, cls, parameter, value, p, n, weights_used):
        radius = effective_radius(
            cls, context, theta, 0.0, p, n, weights_used, const, inputs
        )
        out = evaluate(
            np.asarray([ref_d]), cls, context, theta, 0.0, p, n,
            weights_used, const, inputs,
        )
        rows.append(
            dict(
                analysis=analysis,
                call_type=cls,
                parameter=parameter,
                value=value,
                n_penguins=n,
                p_individual=_r(p),
                group_component=_r(out["group_component"]),
                effective_radius_m=_r(radius["effective_radius_m"]),
                ace_at_reference_m=_r(float(out["ace_index"][0])),
                response_probability_at_reference_m=_r(
                    float(out["response_probability"][0])
                ),
                expected_responders_at_reference_m=_r(
                    float(out["expected_responders"][0])
                ),
                beyond_data=radius["beyond_data"],
                index_unreachable=radius["index_unreachable"],
            )
        )

    for cls in Q4.classes:
        for p in Q4.group.probability_grid:
            add("individual_response_prob", cls, "p_individual",
                _r(p), float(p), n0, weights)
        for n in const["size_grid"]:
            add("group_size", cls, "n_penguins", int(n), p0, int(n), weights)
        for scheme, w in schemes.items():
            add("weight_scheme", cls, "scheme", scheme, p0, n0, w)
    return pd.DataFrame(rows)


def write_diagnostics_table(const: dict, inputs: dict) -> pd.DataFrame:
    """Quantified sample limitations and design diagnostics (no prose)."""
    z = float(Q4.sample_limits.wilson_z)
    target = float(Q4.sample_limits.target_ci_half_width)
    floor = float(Q4.sample_limits.variance_floor)
    cols = Q3.columns
    rows = []

    def append_row(scope, cls, context, n, events, raw_rate):
        if n > 0:
            den = 1.0 + z * z / n
            half = z / den * math.sqrt(
                raw_rate * (1.0 - raw_rate) / n + z * z / (4.0 * n * n)
            )
            required = int(
                math.ceil(z * z * max(raw_rate * (1.0 - raw_rate), floor) / target**2)
            )
        else:
            half, required = float("nan"), 0
        rows.append(
            dict(
                scope=scope,
                call_type=cls,
                context=context,
                n_trials=n,
                n_events=events,
                response_rate=_r(raw_rate),
                smoothed_response_rate=_r(
                    const["context"].get((cls, context), raw_rate)
                ),
                wilson_ci_half_width=_r(half),
                target_ci_half_width=target,
                required_n_for_target=required,
                min_expected_combo_count=_r(inputs["min_expected"]),
                combo_low_expected_warning=inputs["low_expected_warning"],
                min_observed_distance_m=const["observed_min_distance_m"],
                max_observed_distance_m=const["observed_max_distance_m"],
                n_distance_points=const["n_distance_points"],
                q2_max_distance_m=float(max(Q2.distances_m)),
                q2_beyond_data_classes=len(inputs["q2_beyond"]),
            )
        )

    frame = inputs["playback"]
    call = frame[frame[cols.type] == Q3.type_call]
    for cls in Q4.classes:
        for context in Q4.contexts:
            cell = call[
                (call[cols.call_type] == cls) & (call[cols.context] == context)
            ]
            n = int(len(cell))
            events = int(cell[cols.response].sum())
            append_row("cell", cls, context, n, events,
                       float(events / n) if n else 0.0)
        append_row("marginal", cls, Q4.marginal_context,
                   int(len(call[call[cols.call_type] == cls])),
                   int(call.loc[call[cols.call_type] == cls, cols.response].sum()),
                   float(call.loc[call[cols.call_type] == cls, cols.response].mean()))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------
def figure_index(components: pd.DataFrame, radius: pd.DataFrame) -> None:
    """ACE curves and the underlying fidelity curves."""
    colors = _as_dict(Q4.plots.colors)
    fig, axes = plt.subplots(1, 2, figsize=tuple(Q4.plots.fig_wide))
    marginal = components[components["context"] == Q4.marginal_context]
    for cls in Q4.classes:
        sub = marginal[marginal["call_type"] == cls].sort_values("distance_m")
        axes[0].plot(sub["distance_m"], sub["ace_index"], label=cls,
                     color=colors[cls], linewidth=float(Q4.plots.line_width))
        axes[1].plot(sub["distance_m"], sub["fidelity"], label=cls,
                     color=colors[cls], linewidth=float(Q4.plots.line_width))
        hit = radius[
            (radius["call_type"] == cls)
            & (radius["context"] == Q4.marginal_context)
        ]
        if len(hit):
            axes[0].axvline(float(hit["effective_radius_m"].iloc[0]),
                            color=colors[cls], linestyle=":", alpha=0.7)
    axes[0].axhline(float(Q4.index.min_index), color="black", linestyle="--",
                    label="min_index")
    axes[1].axhline(float(Q4.signal.recognition_threshold), color="black",
                    linestyle="--", label="recognition threshold")
    axes[0].set(xlabel="distance (m)", ylabel="ACE index",
                title="Communication effectiveness index")
    axes[1].set(xlabel="distance (m)", ylabel="fused fidelity",
                title="Q2 fidelity curves")
    axes[0].legend(frameon=False, fontsize="small")
    axes[1].legend(frameon=False, fontsize="small")
    fig.tight_layout()
    save(fig, Q4.outputs.index_figure)


def figure_radius(radius: pd.DataFrame, scenarios: pd.DataFrame) -> None:
    """Baseline radii by context and their shrinkage under noise scenarios."""
    colors = _as_dict(Q4.plots.colors)
    fig, axes = plt.subplots(1, 2, figsize=tuple(Q4.plots.fig_wide))
    contexts = [*Q4.contexts, Q4.marginal_context]
    x = np.arange(len(Q4.classes), dtype=float)
    width = float(Q4.plots.bar_width) / len(contexts)
    for j, context in enumerate(contexts):
        values = [
            float(
                radius[
                    (radius["call_type"] == cls) & (radius["context"] == context)
                ]["effective_radius_m"].iloc[0]
            )
            for cls in Q4.classes
        ]
        axes[0].bar(x + (j - (len(contexts) - 1) / 2.0) * width, values,
                    width=width, label=context, alpha=float(Q4.plots.alpha))
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(list(Q4.classes))
    axes[0].set(ylabel="effective radius (m)", title="Baseline radius by context")
    axes[0].legend(frameon=False, fontsize="small", ncol=2)

    plot_thetas = [
        float(Q4.scenarios.baseline_threshold),
        float(max(Q4.scenarios.recognition_thresholds)),
    ]
    for cls in Q4.classes:
        sub = scenarios[scenarios["call_type"] == cls]
        for theta in plot_thetas:
            line = sub[
                np.isclose(sub["recognition_threshold"], float(theta))
            ].sort_values("fidelity_reduction")
            axes[1].plot(
                line["fidelity_reduction"], line["effective_radius_m"],
                color=colors[cls], label=f"{cls} theta={theta:g}",
                linestyle="-" if float(theta) == float(Q4.scenarios.baseline_threshold)
                else "--",
                linewidth=float(Q4.plots.line_width),
                marker="o", markersize=3,
            )
    axes[1].set(xlabel="uniform fidelity reduction", ylabel="effective radius (m)",
                title="Noise / raised-threshold scenarios (solid: baseline theta)")
    axes[1].legend(frameon=False, fontsize="x-small", ncol=2)
    fig.tight_layout()
    save(fig, Q4.outputs.radius_figure)


def figure_responders(
    components: pd.DataFrame, sensitivity: pd.DataFrame
) -> None:
    """Expected responders versus distance and versus response share."""
    colors = _as_dict(Q4.plots.colors)
    fig, axes = plt.subplots(1, 2, figsize=tuple(Q4.plots.fig_wide))
    marginal = components[components["context"] == Q4.marginal_context]
    for cls in Q4.classes:
        sub = marginal[marginal["call_type"] == cls].sort_values("distance_m")
        axes[0].plot(sub["distance_m"], sub["expected_responders"], label=cls,
                     color=colors[cls], linewidth=float(Q4.plots.line_width))
        for d in Q4.representative_distances_m:
            axes[0].scatter([d], [float(
                sub[np.isclose(sub["distance_m"], float(d))]["expected_responders"].iloc[0]
            )], color=colors[cls], s=float(Q4.plots.marker_size), zorder=3)
        share = sensitivity[
            (sensitivity["analysis"] == "individual_response_prob")
            & (sensitivity["call_type"] == cls)
        ].sort_values("value")
        axes[1].plot(share["value"], share["expected_responders_at_reference_m"],
                     color=colors[cls], label=cls,
                     linewidth=float(Q4.plots.line_width))
    axes[0].set(xlabel="distance (m)", ylabel="expected responders",
                title="One playback, typical group size")
    axes[1].set(xlabel="share of responding individuals (p)",
                ylabel=f"expected responders at {Q4.reference_distance_m:g} m",
                title="Response-share sensitivity")
    axes[0].legend(frameon=False, fontsize="small")
    axes[1].legend(frameon=False, fontsize="small")
    fig.tight_layout()
    save(fig, Q4.outputs.responders_figure)


def figure_sensitivity(sensitivity: pd.DataFrame) -> None:
    """Radius sensitivity to group size, response share and weights."""
    colors = _as_dict(Q4.plots.colors)
    fig, axes = plt.subplots(1, 2, figsize=tuple(Q4.plots.fig_wide))
    for cls in Q4.classes:
        for analysis, ax, xlabel in [
            ("group_size", axes[0], "observed group size N"),
            ("individual_response_prob", axes[1], "share responding p"),
        ]:
            sub = sensitivity[
                (sensitivity["analysis"] == analysis)
                & (sensitivity["call_type"] == cls)
            ].sort_values("value")
            ax.plot(sub["value"], sub["effective_radius_m"], color=colors[cls],
                    label=cls, marker="o", markersize=3,
                    linewidth=float(Q4.plots.line_width))
            ax.set_xlabel(xlabel)
    axes[0].set(ylabel="effective radius (m)", title="Group-size sensitivity")
    axes[1].set(ylabel="effective radius (m)", title="Response-share sensitivity")
    axes[0].legend(frameon=False, fontsize="small")
    axes[1].legend(frameon=False, fontsize="small")
    fig.tight_layout()
    save(fig, Q4.outputs.sensitivity_figure)


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------
def main() -> None:
    """Generate every Q4 table and figure, then print a compact summary."""
    if abs(float(Q4.signal.recognition_threshold)
           - float(Q2.thresholds.recognition)) > 1e-9:
        raise ValueError("q4 recognition threshold disagrees with q2.thresholds")
    inputs = load_inputs()
    const = empirical_components(inputs)
    schemes = weight_schemes()

    tables = {
        "weights_table": write_weights_table(schemes),
        "components_table": write_components_table(schemes, const, inputs),
        "radius_table": write_radius_table(schemes, const, inputs),
        "responders_table": write_responders_table(schemes, const, inputs),
        "scenarios_table": write_scenarios_table(schemes, const, inputs),
        "sensitivity_table": write_sensitivity_table(schemes, const, inputs),
        "diagnostics_table": write_diagnostics_table(const, inputs),
    }
    for key, frame in tables.items():
        target = TABLES / getattr(Q4.outputs, key)
        frame.to_csv(target, index=False)
        print(f"[table] {target.name}: {len(frame)} rows")

    figure_index(tables["components_table"], tables["radius_table"])
    figure_radius(tables["radius_table"], tables["scenarios_table"])
    figure_responders(tables["components_table"], tables["sensitivity_table"])
    figure_sensitivity(tables["sensitivity_table"])

    baseline = tables["radius_table"]
    marginal = baseline[baseline["context"] == Q4.marginal_context]
    scenarios = tables["scenarios_table"]
    worst = scenarios[
        np.isclose(scenarios["fidelity_reduction"],
                   max(Q4.scenarios.fidelity_reductions))
        & np.isclose(scenarios["recognition_threshold"],
                     float(Q4.scenarios.baseline_threshold))
    ]
    print("\n=== Q4 summary ===")
    print(f"typical group size N = {const['typical_n']} "
          f"(from {const['n_groups']} playbacks), p = {Q4.group.individual_response_prob}")
    print(f"index weights = {schemes['baseline']}, min_index = {Q4.index.min_index}")
    for row in marginal.itertuples(index=False):
        print(f"  {row.call_type:5s} ACE radius = {row.effective_radius_m:8.3f} m "
              f"(CI {row.radius_ci_low_m:.3f}-{row.radius_ci_high_m:.3f})")
    print("noise-only scenario (r = %.2f):" % max(Q4.scenarios.fidelity_reductions))
    for row in worst.itertuples(index=False):
        print(f"  {row.call_type:5s} radius = {row.effective_radius_m:8.3f} m "
              f"({row.radius_change_pct:+.2f}%), "
              f"response probability at {Q4.reference_distance_m:g} m "
              f"= {row.response_probability_at_reference_m:.4f} "
              f"({row.response_probability_change_pct:+.2f}%)")
    print("figures: " + ", ".join(
        str(getattr(Q4.outputs, key)) for key in
        ["index_figure", "radius_figure", "responders_figure", "sensitivity_figure"]
    ))


if __name__ == "__main__":
    main()
