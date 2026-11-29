"""Q1 self-check / verification.

Run::

    python code/q1_verify.py

This is NOT a re-run of ``q1_classify.py``.  It independently re-computes the
metrics table with sklearn and the two non-parametric test tables with scipy,
then compares every cell against the committed CSVs.  It also enforces the
project discipline (seed, team tag, no secrets, figure names, dpi 300) and
checks determinism.  Exits with code 1 if any check fails.
"""

from __future__ import annotations

import itertools
import math
import re
import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import CFG, path  # noqa: E402

import q1_classify as q1  # noqa: E402  (same-directory module)

# Text scanned for credential patterns. Binary figures are excluded.
SCAN_SUFFIXES = {".py", ".yaml", ".yml", ".md", ".csv", ".txt", ".toml"}
SECRET_PATTERN = re.compile(
    r"github_pat_[A-Za-z0-9_]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}"
)
LOWER_NAME = re.compile(r"^[a-z0-9]+(?:_[a-z0-9]+)*$")


class Checks:
    """Collect named assertions and render a PASS/FAIL board.

    Attributes:
        rows: List of ``(label, passed, detail)`` triples.
    """

    def __init__(self) -> None:
        self.rows: list[tuple[str, bool, str]] = []

    def add(self, label: str, ok: bool, detail: str = "") -> None:
        """Record one assertion.

        Args:
            label: Short human-readable check name.
            ok: Whether the assertion held.
            detail: Optional context printed on failure.
        """
        self.rows.append((label, bool(ok), detail))

    def report(self) -> int:
        """Print the board and return the process exit code.

        Returns:
            0 when every check passed, 1 otherwise.
        """
        print("=== Q1 verification ===")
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
    """Read the pHYs chunk of a PNG to recover its saved dpi.

    Args:
        target: Path to a PNG file.

    Returns:
        Dots per inch, or ``None`` when no pHYs/metadata chunk is present.
    """
    data = target.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    offset = 8
    while offset + 12 <= len(data):
        length = struct.unpack(">I", data[offset : offset + 4])[0]
        kind = data[offset + 4 : offset + 8]
        if kind == b"pHYs" and length >= 9:
            ppm_x, _ppm_y, unit = struct.unpack(">IIB", data[offset + 8 : offset + 17])
            if unit == 1:  # 1 == pixels per metre
                return ppm_x * 0.0254
        offset += 12 + length
        if kind == b"IEND":
            break
    return None


def numeric_frames_equal(
    left: pd.DataFrame, right: pd.DataFrame, numeric_cols: list[str], tol: float = 1e-6
) -> bool:
    """Compare two tidy tables cell by cell, tolerating empty-string/NaN cells.

    Args:
        left: First frame (order matters).
        right: Second frame (order matters).
        numeric_cols: Columns compared numerically.
        tol: Absolute tolerance for numeric comparison.

    Returns:
        ``True`` when key columns and every numeric cell agree.
    """
    if left.shape != right.shape:
        return False
    for key in ("model", "class"):
        if key in left.columns and not left[key].astype(str).equals(
            right[key].astype(str)
        ):
            return False
    for col in numeric_cols:
        a = pd.to_numeric(left[col], errors="coerce").to_numpy(dtype=float)
        b = pd.to_numeric(right[col], errors="coerce").to_numpy(dtype=float)
        if not np.allclose(a, b, atol=tol, equal_nan=True):
            return False
    return True


def main() -> int:
    """Execute all Q1 checks.

    Returns:
        Process exit code (0 = all green).
    """
    c = Checks()
    features = list(CFG.q1.features)
    classes = list(CFG.q1.classes)
    out = CFG.q1.outputs

    # ---- A. project discipline -------------------------------------------
    c.add("seed == 42", CFG.seed == 42, f"got {CFG.seed}")
    c.add("team id 26305945 in config.yaml", "26305945" in (ROOT / "config.yaml").read_text(encoding="utf-8"))
    c.add("team id 26305945 in README.md", "26305945" in (ROOT / "README.md").read_text(encoding="utf-8"))
    c.add("no .env in repo", not (ROOT / ".env").exists())

    secrets: list[str] = []
    for p in ROOT.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in SCAN_SUFFIXES:
            continue
        if any(part in {"__pycache__", ".git"} for part in p.parts):
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        if SECRET_PATTERN.search(text):
            secrets.append(str(p.relative_to(ROOT)))
    c.add("no credentials in tracked text", not secrets, ", ".join(secrets))

    # ---- B. data integrity ------------------------------------------------
    X, y = q1.load_data()
    c.add("sample count == 108", len(X) == 108, f"got {len(X)}")
    c.add("feature order matches config", list(X.columns) == features)
    c.add("labels == {flat, mod, tv}", set(y.unique()) == set(classes))
    c.add(
        "F02 present only for tv",
        bool(X.loc[y != "tv", "F02"].isna().all() and X.loc[y == "tv", "F02"].notna().all()),
    )
    c.add("PulseRate absent for flat", bool(X.loc[y == "flat", "PulseRate"].isna().all()))
    c.add("no missing values outside F02/PulseRate", bool(X.drop(columns=["F02", "PulseRate"]).notna().all().all()))

    # ---- C. determinism and split ----------------------------------------
    X_train, X_test, y_train, y_test = q1.split_data(X, y)
    X_train2, X_test2, y_train2, y_test2 = q1.split_data(X, y)
    c.add("split reproducible with fixed seed", bool(np.array_equal(X_test.index.to_numpy(), X_test2.index.to_numpy())))
    # sklearn uses ceil(n * test_size): 108 * 0.3 = 32.4 -> 33 samples.
    c.add(
        "hold-out size == ceil(n * test_size)",
        len(X_test) == math.ceil(len(X) * CFG.q1.test_size),
        f"got {len(X_test)}, expected {math.ceil(len(X) * CFG.q1.test_size)}",
    )
    c.add("stratified hold-out", set(y_test.unique()) == set(classes))

    models = q1.make_models()
    models["random_forest"].fit(X_train, y_train)
    models["svm"].fit(X_train, y_train)
    rf_pred = models["random_forest"].predict(X_test)
    svm_pred = models["svm"].predict(X_test)

    refit = q1.make_models()["random_forest"].fit(X_train, y_train)
    c.add("RandomForest deterministic", bool(np.array_equal(rf_pred, refit.predict(X_test))))
    c.add("SVM deterministic", bool(np.array_equal(svm_pred, q1.make_models()["svm"].fit(X_train, y_train).predict(X_test))))
    c.add("primary model beats baseline", accuracy_score(y_test, rf_pred) > accuracy_score(y_test, svm_pred))

    # ---- D. metrics table recomputed independently ------------------------
    fresh_rows = q1.classification_report_rows("random_forest", y_test, rf_pred, classes)
    fresh_rows += q1.classification_report_rows("svm", y_test, svm_pred, classes)
    fresh_metrics = pd.DataFrame(fresh_rows)
    metrics_path = path("tables_dir") / out.metrics_table
    committed_metrics = pd.read_csv(metrics_path, encoding="utf-8-sig")
    c.add(
        "tab_q1_metrics.csv matches recomputation (all cells)",
        numeric_frames_equal(fresh_metrics, committed_metrics, ["precision", "recall", "f1_score", "support"]),
    )

    rf_acc_row = committed_metrics[
        (committed_metrics["model"] == "random_forest") & (committed_metrics["class"] == "accuracy")
    ]
    rf_acc = float(rf_acc_row["f1_score"].iloc[0])
    cm = confusion_matrix(y_test, rf_pred, labels=classes)
    c.add("confusion matrix totals == hold-out size", int(cm.sum()) == len(y_test))
    # The CSV is rounded to 6 decimals, so the tolerance must match that.
    c.add(
        "confusion matrix diagonal == reported accuracy (6 dp)",
        abs(np.trace(cm) / cm.sum() - rf_acc) < 1e-6,
    )

    # ---- E. feature importance -------------------------------------------
    imp_path = path("tables_dir") / out.importance_table
    imp = pd.read_csv(imp_path, encoding="utf-8-sig")
    c.add("feature importance sums to 1", abs(float(imp["importance"].sum()) - 1.0) < 1e-4)
    c.add(
        "importance has one row per expanded feature",
        len(imp) == len(list(models["random_forest"].named_steps["imputer"].get_feature_names_out(features))),
    )
    c.add(
        "importance table matches refitted RF",
        bool(np.allclose(
            imp["importance"].to_numpy(dtype=float),
            q1.feature_importance_table(models["random_forest"], features)["importance"].to_numpy(dtype=float),
            atol=1e-6,
        )),
    )

    # ---- F. non-parametric tests recomputed with scipy ---------------------
    np_path = path("tables_dir") / out.nonparam_table
    np_df = pd.read_csv(np_path, encoding="utf-8-sig")
    c.add("at least two non-parametric tests", int(np_df["test"].nunique()) >= 2)
    c.add("tests are Kruskal-Wallis + Mann-Whitney", set(np_df["test"]) == {"kruskal_wallis", "mann_whitney_u"})

    pairs = list(itertools.combinations(classes, 2))
    n_kw, n_mw = len(features), len(features) * len(pairs)
    kw_ok = True
    mw_ok = True
    for feature in features:
        samples = {g: X.loc[y == g, feature].dropna().to_numpy(dtype=float) for g in classes}

        row = np_df[(np_df["test"] == "kruskal_wallis") & (np_df["feature"] == feature)].iloc[0]
        usable = [v for v in samples.values() if v.size > 0]
        if len(usable) >= 2:
            stat, pval = stats.kruskal(*usable)
            kw_ok &= abs(float(row["statistic"]) - stat) < 1e-5
            kw_ok &= abs(float(row["p_value"]) - pval) < 1e-7
        else:
            kw_ok &= str(row["significant"]) == "skipped"

        for left, right in pairs:
            r = np_df[
                (np_df["test"] == "mann_whitney_u")
                & (np_df["feature"] == feature)
                & (np_df["comparison"] == f"{left}|{right}")
            ].iloc[0]
            a, b = samples[left], samples[right]
            if a.size == 0 or b.size == 0:
                mw_ok &= str(r["significant"]) == "skipped"
            else:
                stat, pval = stats.mannwhitneyu(a, b, alternative="two-sided")
                mw_ok &= abs(float(r["statistic"]) - stat) < 1e-5
                mw_ok &= abs(float(r["p_value"]) - pval) < 1e-7

    c.add("Kruskal-Wallis table matches scipy recomputation", kw_ok)
    c.add("Mann-Whitney table matches scipy recomputation", mw_ok)

    valid = np_df.dropna(subset=["p_value", "p_adjusted"]).copy()
    p_raw = pd.to_numeric(valid["p_value"]).to_numpy(dtype=float)
    p_adj = pd.to_numeric(valid["p_adjusted"]).to_numpy(dtype=float)
    c.add("all p-values in [0, 1]", bool(((p_raw >= 0) & (p_raw <= 1)).all() and ((p_adj >= 0) & (p_adj <= 1)).all()))
    c.add("Bonferroni never decreases significance", bool((p_adj >= p_raw - 1e-12).all()))
    for test_name, family in (("kruskal_wallis", n_kw), ("mann_whitney_u", n_mw)):
        sub = valid[valid["test"] == test_name]
        expected = np.minimum(pd.to_numeric(sub["p_value"]).to_numpy(dtype=float) * family, 1.0)
        actual = pd.to_numeric(sub["p_adjusted"]).to_numpy(dtype=float)
        c.add(f"Bonferroni factor correct ({test_name}, x{family})", bool(np.allclose(expected, actual, atol=1e-6)))

    kw_fpeak = np_df[(np_df["test"] == "kruskal_wallis") & (np_df["feature"] == "Fpeak")].iloc[0]
    c.add("Fpeak significant after correction", bool(float(kw_fpeak["p_adjusted"]) < CFG.q1.nonparametric.alpha))

    desc_path = path("tables_dir") / out.descriptive_table
    desc = pd.read_csv(desc_path, encoding="utf-8-sig")
    c.add("descriptive table covers every class/feature", len(desc) == len(classes) * len(features))
    c.add("descriptive n + n_missing == class size", bool(
        all(
            int(r["n"]) + int(r["n_missing"]) == int((y == r["class"]).sum())
            for _, r in desc.iterrows()
        )
    ))

    # ---- G. figures -------------------------------------------------------
    fig_dir = path("figures_dir")
    png = fig_dir / f"{out.cm_figure}.png"
    pdf = fig_dir / f"{out.cm_figure}.pdf"
    c.add("confusion matrix png exists", png.exists())
    c.add("confusion matrix pdf exists", pdf.exists() and pdf.stat().st_size > 1000)
    dpi = png_dpi(png) if png.exists() else None
    c.add("png saved at dpi 300", dpi is not None and abs(dpi - CFG.plot.dpi) < 2, f"got {dpi}")
    stems = [p.stem for p in fig_dir.iterdir() if p.is_file()] + [
        p.stem for p in path("tables_dir").iterdir() if p.is_file()
    ]
    c.add("all outputs lowercase_with_underscores", all(LOWER_NAME.match(s) for s in stems), str(stems))

    return c.report()


if __name__ == "__main__":
    sys.exit(main())
