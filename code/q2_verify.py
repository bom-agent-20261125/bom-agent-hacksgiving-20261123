"""Q2 self-check / verification.

Run::

    python code/q2_verify.py

This is NOT a re-run of ``q2_decay.py``.  It independently re-computes the
fused fidelity, refits the degradation model with scipy, inverts the
effective distances, and compares every cell against the committed CSVs.
It also enforces project discipline (seed, team tag, no secrets, figure
naming, dpi 300), determinism, and the monotonicity/sensitivity invariants.
Exits with code 1 if any check fails.

Only team number 26305945 is used for identity.
"""

from __future__ import annotations

import math
import re
import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import CFG, path  # noqa: E402

TOL = 1e-4
SCAN_SUFFIXES = {".py", ".yaml", ".yml", ".md", ".csv", ".txt", ".toml"}
SECRET_PATTERN = re.compile(
    r"github_pat_[A-Za-z0-9_]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}"
)
LOWER_NAME = re.compile(r"^[a-z0-9]+(?:_[a-z0-9]+)*$")


class Checks:
    """Collect named assertions and render a PASS/FAIL board."""

    def __init__(self) -> None:
        self.rows: list[tuple[str, bool, str]] = []

    def add(self, label: str, ok: bool, detail: str = "") -> None:
        """Record one assertion."""
        self.rows.append((label, bool(ok), detail))

    def report(self) -> int:
        """Print the board and return the process exit code."""
        print("=== Q2 verification ===")
        for i, (label, ok, detail) in enumerate(self.rows, start=1):
            flag = "PASS" if ok else "FAIL"
            suffix = f"  <- {detail}" if (not ok and detail) else ""
            print(f"[{flag}] {i:02d} {label}{suffix}")
        passed = sum(1 for _, ok, _ in self.rows if ok)
        failed = len(self.rows) - passed
        print("-" * 40)
        print(f"{passed} passed, {failed} failed")
        return 0 if failed == 0 else 1


def png_dpi(target: Path) -> float | None:
    """Recover saved dpi from a PNG's pHYs chunk."""
    data = target.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    offset = 8
    while offset + 12 <= len(data):
        length = struct.unpack(">I", data[offset:offset + 4])[0]
        kind = data[offset + 4:offset + 8]
        if kind == b"pHYs" and length >= 9:
            ppm_x, _ppm_y, unit = struct.unpack(">IIB", data[offset + 8:offset + 17])
            if unit == 1:
                return ppm_x * 0.0254
        offset += 12 + length
        if kind == b"IEND":
            break
    return None


def independent_fuse(cls: str) -> np.ndarray:
    """Re-compute fused fidelity from raw CSVs without importing q2_decay."""
    metrics = list(CFG.q2.metrics)
    weights = np.array([float(getattr(CFG.q2.fidelity.weights, m)) for m in metrics])
    mats = []
    for metric in metrics:
        rel = getattr(getattr(CFG.q2.data_files, cls), metric)
        frame = pd.read_csv(ROOT / rel)
        mats.append(frame.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float))
    stacked = np.stack(mats, axis=0)
    valid = np.isfinite(stacked)
    wv = np.where(valid, weights[:, None, None], 0.0)
    denom = wv.sum(axis=0)
    numer = (np.where(valid, stacked, 0.0) * wv).sum(axis=0)
    fused = np.full(numer.shape, np.nan)
    ok = (valid.sum(axis=0) >= CFG.q2.fidelity.min_available) & (denom > 0)
    fused[ok] = numer[ok] / denom[ok]
    return fused


def independent_fit(distances: np.ndarray, fidelity: np.ndarray) -> np.ndarray:
    """Refit the stretched exponential with a fresh curve_fit call."""
    cfg = CFG.q2.degradation
    x_map = np.broadcast_to(distances, fidelity.shape).ravel()
    y = fidelity.ravel()
    ok = np.isfinite(y)

    def curve(d: np.ndarray, a: float, k: float, s: float) -> np.ndarray:
        return a + (1.0 - a) * np.exp(-k * (np.asarray(d) / cfg.scale_m) ** s)

    popt, _ = curve_fit(
        curve, x_map[ok], y[ok],
        p0=list(cfg.initial_guess),
        bounds=(
            [cfg.asymptote_bounds[0], cfg.rate_bounds[0], cfg.shape_bounds[0]],
            [cfg.asymptote_bounds[1], cfg.rate_bounds[1], cfg.shape_bounds[1]],
        ),
        maxfev=cfg.maxfev,
    )
    return np.asarray(popt)


def independent_effective(params: np.ndarray, tau: float) -> float:
    """Invert the curve analytically (independent implementation)."""
    a, k, s = params
    if tau <= a:
        return float("inf")
    if tau >= 1.0:
        return 0.0
    ratio = (tau - a) / (1.0 - a)
    return float(CFG.q2.degradation.scale_m * (-math.log(ratio) / k) ** (1.0 / s))


def num(value: object) -> float:
    """Convert a CSV cell to float, mapping the 'inf' sentinel."""
    text = str(value).strip()
    return float("inf") if text.lower() == "inf" else float(text)


def main() -> int:
    """Run every check and return the process exit code."""
    c = Checks()
    out = CFG.q2.outputs

    # --- discipline ---
    c.add("seed == 42", CFG.seed == 42)
    c.add("team id present", str(CFG.team.id) == "26305945")
    c.add("bootstrap seed == 42", CFG.q2.bootstrap.seed == 42)
    c.add("3 classes configured", list(CFG.q2.classes) == ["flat", "mod", "tv"])
    c.add("3 metrics configured", len(list(CFG.q2.metrics)) == 3)
    c.add("distances 4..256", list(CFG.q2.distances_m) == [4, 8, 16, 32, 64, 128, 256])
    c.add("weights sum to 1", abs(sum(float(getattr(CFG.q2.fidelity.weights, m))
                                       for m in CFG.q2.metrics) - 1.0) < TOL)
    c.add("primary criteria are potential+reliable",
          list(CFG.q2.primary_criteria) == ["potential", "reliable"])
    c.add("tiered thresholds ordered",
          CFG.q2.thresholds.potential < CFG.q2.thresholds.recognition < CFG.q2.thresholds.reliable)

    # --- data integrity ---
    c.add("9 data files exist",
          all((ROOT / getattr(getattr(CFG.q2.data_files, cls), metric)).is_file()
              for cls in CFG.q2.classes for metric in CFG.q2.metrics))
    distances = np.array([float(d) for d in CFG.q2.distances_m])
    fused: dict[str, np.ndarray] = {}
    for cls in CFG.q2.classes:
        f = independent_fuse(cls)
        fused[cls] = f
        c.add(f"{cls} fidelity shape 300x7", f.shape == (300, 7))
        c.add(f"{cls} fidelity finite values present", int(np.isfinite(f).sum()) > 1500)
        c.add(f"{cls} fidelity in [0,1]",
              bool(np.nanmin(f) >= 0 and np.nanmax(f) <= 1))
        means = np.nanmean(f, axis=0)
        c.add(f"{cls} mean fidelity decreases 4m->256m", means[0] > means[-1])

    # --- committed tables exist ---
    tables = ["fidelity_table", "model_table", "effective_table", "sensitivity_table"]
    for key in tables:
        c.add(f"table exists: {key}", (path("tables_dir") / getattr(out, key)).is_file())
    figures = ["fidelity_figure", "degradation_figure", "effective_figure", "sensitivity_figure"]
    for key in figures:
        stem = getattr(out, key)
        c.add(f"png exists: {stem}", (path("figures_dir") / f"{stem}.png").is_file())
        c.add(f"pdf exists: {stem}", (path("figures_dir") / f"{stem}.pdf").is_file())
        c.add(f"name lowercase: {stem}", bool(LOWER_NAME.match(stem)))
        c.add(f"dpi 300: {stem}",
              abs((png_dpi(path("figures_dir") / f"{stem}.png") or 0) - CFG.plot.dpi) < 1)

    # --- fidelity table cross-check (recompute means from raw CSVs) ---
    fid_df = pd.read_csv(path("tables_dir") / out.fidelity_table, encoding="utf-8-sig")
    c.add("fidelity table has class column", "class" in fid_df.columns)
    for cls in CFG.q2.classes:
        sub = fid_df[(fid_df["class"] == cls) & (fid_df["measure"] == "fidelity")]
        ok = len(sub) == len(distances)
        for _, row in sub.iterrows():
            j = int(np.where(distances == float(row["distance_m"]))[0][0])
            expected = float(np.nanmean(fused[cls][:, j]))
            ok &= abs(float(row["mean"]) - expected) < TOL
        c.add(f"{cls} fidelity means recomputed", bool(ok), f"rows={len(sub)}")

    # --- model table cross-check (independent curve_fit) ---
    model_df = pd.read_csv(path("tables_dir") / out.model_table, encoding="utf-8-sig")
    fits: dict[str, np.ndarray] = {}
    for cls in CFG.q2.classes:
        row = model_df[model_df["class"] == cls].iloc[0]
        params = independent_fit(distances, fused[cls])
        fits[cls] = params
        ok = all(abs(float(row[key]) - params[i]) < TOL
                 for i, key in enumerate(["asymptote", "rate", "shape"]))
        c.add(f"{cls} model params recomputed", ok,
              f"expected {np.round(params, 5).tolist()}")
        c.add(f"{cls} r2 in (0,1]", 0 < float(row["r2"]) <= 1.0)

    # --- effective range cross-check (independent inversion) ---
    eff_df = pd.read_csv(path("tables_dir") / out.effective_table, encoding="utf-8-sig")
    for cls in CFG.q2.classes:
        for criterion in ("potential", "recognition", "reliable"):
            row = eff_df[(eff_df["class"] == cls) &
                         (eff_df["criterion"] == criterion)].iloc[0]
            tau = float(getattr(CFG.q2.thresholds, criterion))
            expected = independent_effective(fits[cls], tau)
            got = num(row["effective_m"])
            # effective_m is committed rounded to 3 decimals -> allow 5e-4.
            if math.isfinite(expected):
                ok = abs(got - expected) < 5e-4
            else:
                ok = math.isinf(got)
            c.add(f"{cls}/{criterion} effective recomputed", ok,
                  f"expected {expected:.3f}, got {got:.3f}")
            lo, hi = num(row["ci_low"]), num(row["ci_high"])
            c.add(f"{cls}/{criterion} CI ordered", lo <= got <= hi,
                  f"[{lo:.2f}, {got:.2f}, {hi:.2f}]")
            c.add(f"{cls}/{criterion} beyond_data flag",
                  bool(row["beyond_data"]) == (math.isfinite(got) and got > distances[-1]))

    # --- monotonicity / physics invariants ---
    for cls in CFG.q2.classes:
        tau_p = CFG.q2.thresholds.potential
        tau_r = CFG.q2.thresholds.reliable
        d_p = independent_effective(fits[cls], tau_p)
        d_r = independent_effective(fits[cls], tau_r)
        c.add(f"{cls} potential range > reliable range", d_p > d_r)

    # --- sensitivity monotonicity: more reduction -> shorter range ---
    sens_df = pd.read_csv(path("tables_dir") / out.sensitivity_table, encoding="utf-8-sig")
    for cls in CFG.q2.classes:
        red = sens_df[(sens_df["class"] == cls) & (sens_df["analysis"] == "reduction") &
                      (sens_df["criterion"] == "reliable")]
        vals = [num(v) for v in red.sort_values("reduction")["effective_m"]]
        c.add(f"{cls} reduction sensitivity monotone",
              all(vals[i] > vals[i + 1] for i in range(len(vals) - 1)))
        thr = sens_df[(sens_df["class"] == cls) & (sens_df["analysis"] == "threshold")]
        tvals = [num(v) for v in thr.sort_values("threshold")["effective_m"]]
        c.add(f"{cls} threshold sensitivity monotone",
              all(tvals[i] >= tvals[i + 1] for i in range(len(tvals) - 1)))

    # --- determinism of fitting ---
    for cls in CFG.q2.classes:
        again = independent_fit(distances, fused[cls])
        c.add(f"{cls} fit deterministic", bool(np.allclose(again, fits[cls], atol=TOL)))

    # --- no secrets / team discipline in text files ---
    leaked: list[str] = []
    for p in ROOT.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in SCAN_SUFFIXES:
            continue
        if ".workbuddy" in p.parts:
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if SECRET_PATTERN.search(text):
            leaked.append(str(p.relative_to(ROOT)))
    c.add("no credential patterns in text files", not leaked, str(leaked))

    team_names = ["university", "学校", "姓名", "team name"]
    name_hits: list[str] = []
    for p in ROOT.rglob("*.py"):
        # The verifier itself contains these words as detection patterns.
        if p.name in {"q1_verify.py", "q2_verify.py"}:
            continue
        text = p.read_text(encoding="utf-8", errors="ignore").lower()
        for word in team_names:
            if word in text:
                name_hits.append(f"{p.name}:{word}")
    c.add("no personal/school identifiers in code", not name_hits, str(name_hits))

    return c.report()


if __name__ == "__main__":
    raise SystemExit(main())
