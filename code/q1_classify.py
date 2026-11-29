"""Q1 - Acoustic characteristics and classification of sea-surface calls.

Design notes
------------
* ``F02`` and ``PulseRate`` are *systematically* missing by call type (flat
  calls have almost no F02 / PulseRate).  ``SimpleImputer(add_indicator=True)``
  keeps a binary "was missing" flag so that this structure is not thrown away.
* RandomForest is the primary classifier; a linear-free RBF SVM is the
  baseline.  Both share the same imputation + scaling pipeline so the only
  difference that matters is the learner.
* Two non-parametric tests are run on the *raw* (non-imputed) values, because
  imputing before a rank test would fabricate ranks:
      1. Kruskal-Wallis H  - global 3-group comparison per feature
      2. Mann-Whitney U    - pairwise comparison, Bonferroni corrected
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Make project root importable when executed as `python code/q1_classify.py`.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import CFG, path  # noqa: E402
from plot_utils import new_fig, save  # noqa: E402


# ---------------------------------------------------------------------------
# Data loading / preparation
# ---------------------------------------------------------------------------
def load_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load Data01 and split into feature matrix and label vector.

    Returns:
        Tuple ``(X, y)``. ``X`` keeps raw NaNs; they are handled inside the
        model pipeline and dropped per-group for the rank tests.

    Raises:
        FileNotFoundError: If the configured CSV is missing.
        ValueError: If required columns are absent.
    """
    csv_path = path("q1_data")
    df = pd.read_csv(csv_path, na_values=CFG.q1.na_values, skipinitialspace=True)
    required = list(CFG.q1.features) + [CFG.q1.label]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns in {csv_path}: {missing}")

    df = df.dropna(subset=[CFG.q1.label]).copy()
    df[CFG.q1.label] = df[CFG.q1.label].str.strip()

    # Numeric coercion: guarantee the estimators see numbers, not strings.
    for col in CFG.q1.features:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    X = df[list(CFG.q1.features)]
    y = df[CFG.q1.label]
    return X, y


def split_data(
    X: pd.DataFrame, y: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified hold-out split driven purely by config.

    Args:
        X: Feature matrix.
        y: Label vector.

    Returns:
        ``X_train, X_test, y_train, y_test``.
    """
    return train_test_split(
        X,
        y,
        test_size=CFG.q1.test_size,
        random_state=CFG.seed,
        stratify=y,
    )


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def build_pipeline(estimator: object) -> Pipeline:
    """Wrap an estimator with the shared impute/scale preprocessing.

    Args:
        estimator: sklearn classifier instance.

    Returns:
        A ``Pipeline`` ending in ``('model', estimator)``.
    """
    steps: list[tuple[str, object]] = [
        (
            "imputer",
            SimpleImputer(
                strategy=CFG.q1.imputation.strategy,
                add_indicator=CFG.q1.imputation.add_indicator,
            ),
        )
    ]
    if CFG.q1.scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", estimator))
    return Pipeline(steps)


def make_models() -> dict[str, Pipeline]:
    """Instantiate the primary RandomForest and the SVM baseline.

    Returns:
        Mapping ``{model_name: pipeline}``.
    """
    rf = RandomForestClassifier(
        n_estimators=CFG.q1.random_forest.n_estimators,
        max_depth=CFG.q1.random_forest.max_depth,
        min_samples_leaf=CFG.q1.random_forest.min_samples_leaf,
        class_weight=CFG.q1.random_forest.class_weight,
        n_jobs=CFG.q1.random_forest.n_jobs,
        random_state=CFG.seed,
    )
    svm = SVC(
        C=CFG.q1.svm.C,
        gamma=CFG.q1.svm.gamma,
        kernel=CFG.q1.svm.kernel,
        class_weight=CFG.q1.svm.class_weight,
        random_state=CFG.seed,
    )
    return {"random_forest": build_pipeline(rf), "svm": build_pipeline(svm)}


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------
def classification_report_rows(
    name: str, y_true: pd.Series, y_pred: np.ndarray, labels: list[str]
) -> list[dict[str, object]]:
    """Flatten sklearn's classification report into tidy CSV rows.

    Args:
        name: Model name used as the first column.
        y_true: Ground-truth labels.
        y_pred: Predicted labels.
        labels: Ordered class labels.

    Returns:
        List of row dicts with columns model/class/precision/recall/f1/support.
    """
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    rows: list[dict[str, object]] = []
    for cls in labels:
        d = report[cls]
        rows.append(
            {
                "model": name,
                "class": cls,
                "precision": round(d["precision"], 6),
                "recall": round(d["recall"], 6),
                "f1_score": round(d["f1-score"], 6),
                "support": int(d["support"]),
            }
        )
    for avg in ("macro avg", "weighted avg"):
        d = report[avg]
        rows.append(
            {
                "model": name,
                "class": avg,
                "precision": round(d["precision"], 6),
                "recall": round(d["recall"], 6),
                "f1_score": round(d["f1-score"], 6),
                "support": int(d["support"]),
            }
        )
    # Accuracy is a scalar in the report, attach it as its own row.
    rows.append(
        {
            "model": name,
            "class": "accuracy",
            "precision": "",
            "recall": "",
            "f1_score": round(report["accuracy"], 6),
            "support": int(len(y_true)),
        }
    )
    return rows


def feature_importance_table(
    fitted: Pipeline, features: list[str]
) -> pd.DataFrame:
    """Extract RandomForest impurity-based importance with readable names.

    Args:
        fitted: Fitted RF pipeline.
        features: Original feature column names.

    Returns:
        DataFrame with columns ``feature`` and ``importance``, sorted desc.

    Raises:
        AttributeError: If the final estimator exposes no importances.
    """
    imputer = fitted.named_steps["imputer"]
    names = list(imputer.get_feature_names_out(features))
    values = fitted.named_steps["model"].feature_importances_
    table = pd.DataFrame({"feature": names, "importance": values})
    table["importance"] = table["importance"].round(6)
    return table.sort_values("importance", ascending=False).reset_index(drop=True)


def save_confusion_matrix(
    y_true: pd.Series, y_pred: np.ndarray, labels: list[str], name: str
) -> None:
    """Render and persist the RF confusion matrix (counts + percentages).

    Args:
        y_true: Ground-truth labels.
        y_pred: Predicted labels.
        labels: Ordered class labels.
        name: Output figure stem from config.
    """
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = new_fig()
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, cmap=CFG.plot.cmap, values_format="d", colorbar=False)
    cbar = fig.colorbar(disp.im_, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Number of samples")
    ax.set_title("Q1 RandomForest confusion matrix (hold-out)")
    fig.tight_layout()
    print(f"[figure] {[str(p) for p in save(fig, name)]}")


# ---------------------------------------------------------------------------
# Non-parametric tests
# ---------------------------------------------------------------------------
def nonparametric_tests(
    X: pd.DataFrame, y: pd.Series, features: list[str]
) -> pd.DataFrame:
    """Run Kruskal-Wallis and pairwise Mann-Whitney U on raw feature values.

    Both tests are rank based and therefore need no normality assumption.
    NaNs are removed within each group; a comparison with fewer than two
    usable groups is recorded as ``skipped`` rather than silently dropped.

    Args:
        X: Raw feature matrix (NaNs allowed).
        y: Group labels (the three call types).
        features: Features to test.

    Returns:
        Tidy DataFrame of test results with Bonferroni-adjusted p-values.
    """
    groups = list(CFG.q1.classes)
    alpha = CFG.q1.nonparametric.alpha
    correction = CFG.q1.nonparametric.correction
    rows: list[dict[str, object]] = []

    pairs = list(itertools.combinations(groups, 2))
    # Bonferroni family size per test type (not one global family).
    n_kw = len(features)
    n_mw = len(features) * len(pairs)

    for feature in features:
        samples = {
            g: X.loc[y == g, feature].dropna().to_numpy(dtype=float) for g in groups
        }

        # --- 1) Kruskal-Wallis H: do the 3 groups differ at all? ---
        usable = [v for v in samples.values() if v.size > 0]
        if len(usable) >= 2:
            stat, pval = stats.kruskal(*usable)
            padj = min(pval * n_kw, 1.0) if correction == "bonferroni" else pval
            rows.append(
                {
                    "feature": feature,
                    "test": "kruskal_wallis",
                    "comparison": "flat|mod|tv",
                    "statistic": round(float(stat), 6),
                    "p_value": round(float(pval), 8),
                    "p_adjusted": round(float(padj), 8),
                    "alpha": alpha,
                    "significant": bool(padj < alpha),
                }
            )
        else:
            rows.append(
                {
                    "feature": feature,
                    "test": "kruskal_wallis",
                    "comparison": "flat|mod|tv",
                    "statistic": "",
                    "p_value": "",
                    "p_adjusted": "",
                    "alpha": alpha,
                    "significant": "skipped",
                }
            )

        # --- 2) Mann-Whitney U: which pairs differ? ---
        for left, right in pairs:
            a, b = samples[left], samples[right]
            if a.size == 0 or b.size == 0:
                rows.append(
                    {
                        "feature": feature,
                        "test": "mann_whitney_u",
                        "comparison": f"{left}|{right}",
                        "statistic": "",
                        "p_value": "",
                        "p_adjusted": "",
                        "alpha": alpha,
                        "significant": "skipped",
                    }
                )
                continue
            stat, pval = stats.mannwhitneyu(a, b, alternative="two-sided")
            padj = min(pval * n_mw, 1.0) if correction == "bonferroni" else pval
            rows.append(
                {
                    "feature": feature,
                    "test": "mann_whitney_u",
                    "comparison": f"{left}|{right}",
                    "statistic": round(float(stat), 6),
                    "p_value": round(float(pval), 8),
                    "p_adjusted": round(float(padj), 8),
                    "alpha": alpha,
                    "significant": bool(padj < alpha),
                }
            )
    return pd.DataFrame(rows)


def descriptive_table(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Median / IQR summary per call type (robust to skew and missingness).

    Args:
        X: Raw feature matrix.
        y: Group labels.

    Returns:
        Long-format DataFrame with n, median, Q25 and Q75 per group/feature.
    """
    frame = X.copy()
    frame[CFG.q1.label] = y
    rows: list[dict[str, object]] = []
    for cls in CFG.q1.classes:
        sub = frame[frame[CFG.q1.label] == cls]
        for feature in CFG.q1.features:
            vals = sub[feature].dropna()
            rows.append(
                {
                    "class": cls,
                    "feature": feature,
                    "n": int(vals.size),
                    "n_missing": int(sub[feature].isna().sum()),
                    "median": round(float(vals.median()), 4) if vals.size else "",
                    "q25": round(float(vals.quantile(0.25)), 4) if vals.size else "",
                    "q75": round(float(vals.quantile(0.75)), 4) if vals.size else "",
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    """Run the complete Q1 pipeline and write every deliverable.

    Side effects:
        * figures/<cm_figure>.png and .pdf
        * tables/tab_q1_metrics.csv
        * tables/tab_q1_feature_importance.csv
        * tables/tab_q1_nonparametric.csv
        * tables/tab_q1_descriptive.csv
    """
    np.random.seed(CFG.seed)
    labels = list(CFG.q1.classes)

    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    print(f"[data] total={len(X)} train={len(X_train)} test={len(X_test)}")
    print(f"[data] class counts (all): {y.value_counts().to_dict()}")

    models = make_models()
    metric_rows: list[dict[str, object]] = []
    predictions: dict[str, np.ndarray] = {}

    for model_name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_test)
        predictions[model_name] = pred
        metric_rows.extend(classification_report_rows(model_name, y_test, pred, labels))
        print(
            f"[model] {model_name}: "
            f"accuracy={accuracy_score(y_test, pred):.4f} "
            f"balanced_accuracy={balanced_accuracy_score(y_test, pred):.4f} "
            f"macro_f1={f1_score(y_test, pred, average='macro', zero_division=0):.4f} "
            f"kappa={cohen_kappa_score(y_test, pred):.4f}"
        )

    out = CFG.q1.outputs
    metrics_df = pd.DataFrame(metric_rows)
    metrics_path = path("tables_dir") / out.metrics_table
    metrics_df.to_csv(metrics_path, index=False, encoding="utf-8-sig")
    print(f"[table] {metrics_path}")

    importance_df = feature_importance_table(
        models["random_forest"], list(CFG.q1.features)
    )
    importance_path = path("tables_dir") / out.importance_table
    importance_df.to_csv(importance_path, index=False, encoding="utf-8-sig")
    print(f"[table] {importance_path}")

    nonparam_df = nonparametric_tests(X, y, list(CFG.q1.features))
    nonparam_path = path("tables_dir") / out.nonparam_table
    nonparam_df.to_csv(nonparam_path, index=False, encoding="utf-8-sig")
    print(f"[table] {nonparam_path}")

    desc_df = descriptive_table(X, y)
    desc_path = path("tables_dir") / out.descriptive_table
    desc_df.to_csv(desc_path, index=False, encoding="utf-8-sig")
    print(f"[table] {desc_path}")

    save_confusion_matrix(
        y_test, predictions["random_forest"], labels, out.cm_figure
    )

    print("\n=== RF feature importance ===")
    print(importance_df.to_string(index=False))
    print("\n=== Kruskal-Wallis (raw p / adjusted p) ===")
    kw = nonparam_df[nonparam_df["test"] == "kruskal_wallis"]
    print(kw[["feature", "statistic", "p_value", "p_adjusted", "significant"]].to_string(index=False))
    print("\n=== Mann-Whitney U (significant pairs only) ===")
    mw = nonparam_df[nonparam_df["test"] == "mann_whitney_u"]
    sig = mw[mw["significant"] == True]  # noqa: E712
    print(sig[["feature", "comparison", "statistic", "p_value", "p_adjusted"]].to_string(index=False))


if __name__ == "__main__":
    main()
