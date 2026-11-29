"""Generate a self-contained Q1+Q2+Q3+Q4 result / file-location HTML report.

All numbers are read from ``tables/*.csv`` produced by q1_classify.py,
q2_decay.py, q3_response.py and q4_scenario.py -- the report script never
hard-codes a result. Paths, thresholds and the team id come from config.yaml.
Every PNG (Q1 confusion matrix, four Q2 figures, four Q3 figures and four Q4
figures) is embedded as base64 so the HTML stays self-contained and renders
after being moved to the Desktop mirror.

Usage::

    python code/make_q1_report.py
    python code/make_q1_report.py --mirror C:/path/to/second/copy
    python code/make_q1_report.py --out C:/path/to/report.html

Standard library only, plus PyYAML (already in requirements.txt).
"""

from __future__ import annotations

import base64
import csv
import html
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SKIP_PARTS = {".git", "__pycache__", ".workbuddy", ".pytest_cache"}
SKIP_NAMES = {".gitkeep"}


def esc(value: object) -> str:
    """HTML-escape any cell value."""
    return html.escape("" if value is None else str(value), quote=True)


def table_rows(path: Path) -> list[dict[str, str]]:
    """Read a CSV with BOM tolerance."""
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def asset_path(folder: Path, name: object, suffix: str) -> Path:
    """Resolve a configured asset name, accepting it with or without suffix."""
    text = str(name)
    if text.lower().endswith(suffix):
        return folder / text
    return folder / f"{text}{suffix}"


def embedded_image(path: Path, alt: str, css_class: str = "fig-img") -> str:
    """Embed a PNG as base64 so the report has no external dependencies."""
    if not path.is_file():
        return f"<p class='muted'>（未找到图片：<code>{esc(path)}</code>）</p>"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return (
        f"<img class='{esc(css_class)}' alt='{esc(alt)}' "
        f"src='data:image/png;base64,{b64}'>"
    )


def render_table(
    rows: list[dict[str, str]],
    columns: list[str] | None = None,
    highlight: str = "",
    warn: str = "",
) -> str:
    """Render a CSV-derived table, optionally emphasising special rows."""
    if not rows:
        return "<p class='muted'>（无数据）</p>"
    cols = columns or list(rows[0].keys())
    head = "".join(f"<th>{esc(c)}</th>" for c in cols)
    body: list[str] = []
    for row in rows:
        classes: list[str] = []
        if highlight and str(row.get("significant", "")).strip().lower() == "true":
            classes.append("sig")
        if warn and str(row.get(warn, "")).strip().lower() == "true":
            classes.append("warn")
        cls = f" class='{' '.join(classes)}'" if classes else ""
        cells = "".join(f"<td>{esc(row.get(c, ''))}</td>" for c in cols)
        body.append(f"<tr{cls}>{cells}</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def pick(rows: list[dict[str, str]], **filters: object) -> dict[str, str]:
    """Return the first row matching all supplied filters, or an empty dict."""
    for row in rows:
        if all(str(row.get(key, "")) == str(value) for key, value in filters.items()):
            return row
    return {}


def max_row(
    rows: list[dict[str, str]],
    key: str,
    fallback: dict[str, str] | None = None,
) -> dict[str, str]:
    """Return the row with the largest numeric value in ``key``."""
    candidates: list[tuple[float, dict[str, str]]] = []
    for row in rows:
        try:
            candidates.append((float(row[key]), row))
        except (KeyError, TypeError, ValueError):
            continue
    if not candidates:
        return fallback or {}
    return max(candidates, key=lambda item: item[0])[1]


def role_of(rel: str) -> str:
    """Human-readable purpose inferred from the file's location."""
    if rel.startswith("code/"):
        return "Python 代码"
    if rel.startswith("data/"):
        return "题目原始数据"
    if rel.startswith("figures/"):
        return "图（png + pdf，dpi 300）"
    if rel.startswith("tables/"):
        return "Q1 / Q2 / Q3 / Q4 结果表"
    if rel.startswith("tex/"):
        return "Overleaf / LaTeX"
    if rel.startswith(".github/"):
        return "CI 工作流"
    if rel in ("config.yaml", "config.py"):
        return "参数源 / 读取器"
    if rel == "README.md":
        return "仓库说明"
    if rel == "requirements.txt":
        return "依赖"
    if rel == "registry.py":
        return "四问进度看板"
    if rel == "q1_report.html":
        return "Q1+Q2+Q3+Q4 结果 / 位置报告"
    return "项目文件"


def collect_files(root: Path) -> list[tuple[str, int]]:
    """Enumerate project files as (relative posix path, size in bytes)."""
    found: list[tuple[str, int]] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.name in SKIP_NAMES:
            continue
        if any(part in SKIP_PARTS for part in p.relative_to(root).parts):
            continue
        found.append((p.relative_to(root).as_posix(), p.stat().st_size))
    return found


def build(mirror: Path | None, out: Path, cfg: dict) -> str:
    """Assemble the HTML document."""
    team = cfg.get("team", {}).get("id", "")
    paths = cfg.get("paths", {})
    tables = ROOT / paths.get("tables_dir", "tables")
    figures = ROOT / paths.get("figures_dir", "figures")

    q1_cfg = cfg.get("q1", {})
    q2_cfg = cfg.get("q2", {})
    q3_cfg = cfg.get("q3", {})
    q4_cfg = cfg.get("q4", {})
    q1_out = q1_cfg.get("outputs", {})
    q2_out = q2_cfg.get("outputs", {})
    q3_out = q3_cfg.get("outputs", {})
    q4_out = q4_cfg.get("outputs", {})
    alpha = q1_cfg.get("nonparametric", {}).get("alpha", "")

    # ---------------- Q1 inputs ----------------
    metrics = table_rows(
        asset_path(tables, q1_out.get("metrics_table", "tab_q1_metrics.csv"), ".csv")
    )
    importance = table_rows(
        asset_path(
            tables,
            q1_out.get("importance_table", "tab_q1_feature_importance.csv"),
            ".csv",
        )
    )
    nonparam = table_rows(
        asset_path(
            tables,
            q1_out.get("nonparametric_table", "tab_q1_nonparametric.csv"),
            ".csv",
        )
    )
    rf = [r for r in metrics if r.get("model") == "random_forest"]
    svm = [r for r in metrics if r.get("model") == "svm"]
    rf_acc = pick(rf, **{"class": "accuracy"}).get("f1_score", "")
    rf_macro = pick(rf, **{"class": "macro avg"}).get("f1_score", "")
    svm_acc = pick(svm, **{"class": "accuracy"}).get("f1_score", "")
    significant = [
        r for r in nonparam
        if str(r.get("significant", "")).strip().lower() == "true"
    ]
    cm_png = asset_path(figures, q1_out.get("cm_figure", "fig_q1_cm"), ".png")
    cm_img = embedded_image(cm_png, "Q1 confusion matrix", "cm")

    # ---------------- Q2 inputs ----------------
    q2_fidelity = table_rows(
        asset_path(tables, q2_out.get("fidelity_table", "tab_q2_fidelity.csv"), ".csv")
    )
    q2_models = table_rows(
        asset_path(tables, q2_out.get("model_table", "tab_q2_models.csv"), ".csv")
    )
    q2_effective = table_rows(
        asset_path(
            tables, q2_out.get("effective_table", "tab_q2_effective_range.csv"), ".csv"
        )
    )
    q2_sens = table_rows(
        asset_path(
            tables, q2_out.get("sensitivity_table", "tab_q2_sensitivity.csv"), ".csv"
        )
    )

    distances = [int(d) for d in q2_cfg.get("distances_m", [])]
    max_distance = max(distances) if distances else ""
    fidelity_last = [
        r for r in q2_fidelity
        if r.get("measure") == "fidelity" and str(r.get("distance_m")) == str(max_distance)
    ]
    best_fidelity = max_row(fidelity_last, "mean")
    reliable_rows = [r for r in q2_effective if r.get("criterion") == "reliable"]
    best_reliable = max_row(reliable_rows, "effective_m")
    best_fit = max_row(q2_models, "r2")
    bootstrap_n = q2_effective[0].get("bootstrap_n", "") if q2_effective else ""
    ci_text = (
        f"{best_reliable.get('ci_low', '')}–{best_reliable.get('ci_high', '')} m"
        if best_reliable else ""
    )
    threshold_text = " / ".join(
        f"{key} = {value}" for key, value in q2_cfg.get("thresholds", {}).items()
    )
    scale_m = q2_cfg.get("degradation", {}).get("scale_m", "")
    weights = q2_cfg.get("fidelity", {}).get("weights", {})
    q2_intro = (
        "<p class='muted'>退化模型：F(d) = a + (1 - a)·exp[-k·(d / "
        + esc(scale_m)
        + ")^shape]；保真度融合权重："
        + esc(weights)
        + "；分层阈值："
        + esc(threshold_text)
        + "。表中 <code>beyond_data=True</code> 表示超出实测 "
        + esc(max_distance)
        + " m 的外推值，解读时需谨慎。</p>"
    )

    q2_fig_specs = [
        ("fidelity_figure", "fig_q2_fidelity", "图 Q2-1 · 融合保真度随传播距离"),
        ("degradation_figure", "fig_q2_degradation", "图 Q2-2 · 拉伸指数退化拟合"),
        ("effective_figure", "fig_q2_effective_range", "图 Q2-3 · 有效通信距离与 bootstrap 95% CI"),
        ("sensitivity_figure", "fig_q2_sensitivity", "图 Q2-4 · 阈值与保真度衰减敏感性"),
    ]
    q2_fig_cards: list[str] = []
    for key, default, caption in q2_fig_specs:
        path = asset_path(figures, q2_out.get(key, default), ".png")
        q2_fig_cards.append(
            "<div class='card'><h3>"
            + esc(caption)
            + "</h3>"
            + embedded_image(path, caption)
            + f"<p class='muted'>源文件：<code>{esc(path)}</code>；PDF 版在同目录。</p></div>"
        )

    # ---------------- Q3 inputs ----------------
    q3_overall = table_rows(
        asset_path(tables, q3_out.get("overall_table", "tab_q3_overall.csv"), ".csv")
    )
    q3_factor = table_rows(
        asset_path(tables, q3_out.get("factor_table", "tab_q3_by_factor.csv"), ".csv")
    )
    q3_combo = table_rows(
        asset_path(tables, q3_out.get("combo_table", "tab_q3_combinations.csv"), ".csv")
    )
    q3_effects = table_rows(
        asset_path(tables, q3_out.get("effects_table", "tab_q3_model_effects.csv"), ".csv")
    )
    q3_fit = table_rows(
        asset_path(tables, q3_out.get("fit_table", "tab_q3_model_fit.csv"), ".csv")
    )
    q3_lat = table_rows(
        asset_path(tables, q3_out.get("latency_model_table", "tab_q3_latency_models.csv"), ".csv")
    )
    q3_pred = table_rows(
        asset_path(tables, q3_out.get("prediction_table", "tab_q3_latency_predictions.csv"), ".csv")
    )
    call_row = pick(q3_overall, metric="response", group=q3_cfg.get("type_call", "call"))
    ctrl_row = pick(q3_overall, metric="response", group=q3_cfg.get("type_control", "control"))
    perm_p = q3_combo[0].get("permutation_p", "") if q3_combo else ""
    marginal = q3_cfg.get("representative", {}).get("marginal_context", "ALL")
    no_response = q3_cfg.get("latency", {}).get("no_response_label", "no_response")
    pred_all = [r for r in q3_pred if r.get("context") == marginal]
    n_predicted = sum(1 for r in q3_pred if r.get("status") == "predicted")
    n_no_response = sum(1 for r in q3_pred if r.get("status") == no_response)
    med_group = pred_all[0].get("npenguins", "") if pred_all else ""
    response_effects = [r for r in q3_effects if r.get("target") == "response"]
    q3_intro = (
        "<p>播放实验数据共 "
        + esc(call_row.get("n", ""))
        + " 个自然叫声试次与 "
        + esc(ctrl_row.get("n", ""))
        + " 个对照试次。统一建模框架为带 L2 正则的逻辑回归（IRLS），"
        + "响应行为组合用卡方与标签置换检验比较；潜伏期采用「响应概率模型 + "
        + "对数线性强度校正模型（Duan smearing + bootstrap CI）」。代表性条件："
        + "Npenguins = "
        + esc(med_group)
        + "，Distance = 50 / 100 / 150 m。表中 <code>no_response</code> "
        + "表示该条件下未观察到响应，按题意记为无响应（不等于未感知声音）。</p>"
    )
    q3_fig_specs = [
        ("rates_figure", "fig_q3_response_rates", "图 Q3-1 · 自然叫声与对照的响应率"),
        ("combo_figure", "fig_q3_combinations", "图 Q3-2 · 八类响应行为组合分布"),
        ("latency_figure", "fig_q3_latency", "图 Q3-3 · 代表性条件下预测潜伏期"),
        ("effects_figure", "fig_q3_effects", "图 Q3-4 · 统一逻辑框架的 call type 优势比"),
    ]
    q3_fig_cards: list[str] = []
    for key, default, caption in q3_fig_specs:
        path = asset_path(figures, q3_out.get(key, default), ".png")
        q3_fig_cards.append(
            "<div class='card'><h3>"
            + esc(caption)
            + "</h3>"
            + embedded_image(path, caption)
            + f"<p class='muted'>源文件：<code>{esc(path)}</code>；PDF 版在同目录。</p></div>"
        )

    # ---------------- Q4 inputs ----------------
    q4_weights = table_rows(
        asset_path(tables, q4_out.get("weights_table", "tab_q4_index_weights.csv"), ".csv")
    )
    q4_components = table_rows(
        asset_path(tables, q4_out.get("components_table", "tab_q4_index_components.csv"), ".csv")
    )
    q4_radius = table_rows(
        asset_path(tables, q4_out.get("radius_table", "tab_q4_effective_radius.csv"), ".csv")
    )
    q4_resp = table_rows(
        asset_path(tables, q4_out.get("responders_table", "tab_q4_expected_responders.csv"), ".csv")
    )
    q4_scen = table_rows(
        asset_path(tables, q4_out.get("scenarios_table", "tab_q4_scenarios.csv"), ".csv")
    )
    q4_sens = table_rows(
        asset_path(tables, q4_out.get("sensitivity_table", "tab_q4_sensitivity.csv"), ".csv")
    )
    q4_diag = table_rows(
        asset_path(tables, q4_out.get("diagnostics_table", "tab_q4_sample_diagnostics.csv"), ".csv")
    )
    marginal4 = q4_cfg.get("marginal_context", "ALL")
    index_cfg = q4_cfg.get("index", {})
    scen_cfg = q4_cfg.get("scenarios", {})
    w4 = index_cfg.get("weights", {})
    min_index4 = index_cfg.get("min_index", "")
    base_theta = scen_cfg.get("baseline_threshold", "")
    max_reduction = max(scen_cfg.get("fidelity_reductions", [0]))
    ref_d = q4_cfg.get("reference_distance_m", "")
    typical_n = pick(q4_radius, context=marginal4).get("n_penguins", "")
    radius_all = [r for r in q4_radius if r.get("context") == marginal4]
    best_radius = max_row(radius_all, "effective_radius_m")
    base_scen = [r for r in q4_scen
                 if str(r.get("recognition_threshold")) == str(base_theta)]
    worst_pool = [r for r in base_scen
                  if str(r.get("fidelity_reduction")) == str(max_reduction)]
    worst_row = min(worst_pool, key=lambda r: float(r.get("radius_change_pct", 0))) if worst_pool else {}
    resp_all = [r for r in q4_resp if r.get("context") == marginal4]
    best_resp = max_row(resp_all, "expected_responders")
    rep_dists = {str(float(d)) for d in q4_cfg.get("representative_distances_m", [])}
    component_sample = [
        r for r in q4_components
        if r.get("context") == marginal4 and str(float(r.get("distance_m", 0))) in rep_dists
    ]
    q4_intro = (
        "<p>通信有效性指数为四分量加权几何平均："
        "<code>ACE = 1{F_r(d) >= theta} · A^w_s · B_combo^w_c · B_context^w_x · G^w_g</code>。"
        "A 由 Q2 融合保真度在 potential / reliable 阈值间归一化，B_combo 为各叫声的八类响应组合概率，"
        "B_context 为情境响应率，G = 1-(1-p)^N 为至少一只企鹅响应的概率；"
        "F_r(d) = (1-r)·F(d) 表示噪声造成的整体相关性下降。有效半径取 "
        "<code>F_r(d) >= theta</code> 与 <code>ACE >= min_index</code> 同时成立的最大距离，"
        "由 Q2 拉伸指数曲线解析反解；Q2 bootstrap CI 转成等效衰减率后传播为半径区间。"
        "权重 = " + esc(w4) + "，min_index = " + esc(min_index4) +
        "，典型群体规模 N = " + esc(typical_n) + "（expID 去重后的中位数）。"
        "期望响应个体数 = N·p·A^w_s·B_combo^w_c·B_context^w_x（不含 G，避免 p 重复计数）。</p>"
    )
    q4_fig_specs = [
        ("index_figure", "fig_q4_index", "图 Q4-1 · ACE 指数与融合保真度曲线"),
        ("radius_figure", "fig_q4_effective_radius", "图 Q4-2 · 有效半径与噪声 / 阈值场景"),
        ("responders_figure", "fig_q4_expected_responders", "图 Q4-3 · 单次播放期望响应个体数"),
        ("sensitivity_figure", "fig_q4_sensitivity", "图 Q4-4 · 群体规模与响应比例敏感性"),
    ]
    q4_fig_cards: list[str] = []
    for key, default, caption in q4_fig_specs:
        path = asset_path(figures, q4_out.get(key, default), ".png")
        q4_fig_cards.append(
            "<div class='card'><h3>" + esc(caption) + "</h3>"
            + embedded_image(path, caption)
            + f"<p class='muted'>源文件：<code>{esc(path)}</code>；PDF 版在同目录。</p></div>"
        )

    # ---------------- file index ----------------
    files = collect_files(ROOT)
    mirror_header = "<th>镜像副本中的绝对路径</th>" if mirror else ""
    file_rows: list[str] = []
    for rel, size in files:
        main = esc(ROOT / rel)
        second = f"<td><code>{esc(mirror / rel)}</code></td>" if mirror else ""
        file_rows.append(
            f"<tr><td><code>{esc(rel)}</code></td>"
            f"<td>{esc(role_of(rel))}</td><td class='num'>{size}</td>"
            f"<td><code>{main}</code></td>{second}</tr>"
        )

    loc_rows = [
        f"<tr><td>主项目位置（代码 / 仓库）</td><td><code>{esc(ROOT)}</code></td></tr>",
        "<tr><td>GitHub 远端</td><td><code>26305945/Math_modeling_20261126</code> "
        "(private, main)</td></tr>",
    ]
    if mirror:
        loc_rows.append(
            f"<tr><td>桌面可运行副本</td><td><code>{esc(mirror)}</code></td></tr>"
        )

    css = """
    :root{color-scheme:light;--bg:#f7f8fa;--card:#fff;--ink:#1f2937;--muted:#6b7280;
          --line:#e5e7eb;--accent:#2563eb;--sig:#b91c1c;--sigbg:#fef2f2;
          --warn:#9a3412;--warnbg:#fff7ed}
    *{box-sizing:border-box}
    body{margin:0;padding:32px 20px 64px;background:var(--bg);color:var(--ink);
         font:14px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei",sans-serif}
    .wrap{max-width:1080px;margin:0 auto}
    h1{font-size:24px;margin:0 0 6px}h2{font-size:18px;margin:34px 0 12px;
       padding-bottom:8px;border-bottom:1px solid var(--line)}
    h3{font-size:15px;margin:0 0 10px}
    .sub{color:var(--muted);margin:0 0 24px}
    .card{background:var(--card);border:1px solid var(--line);border-radius:10px;
          padding:18px 20px;margin:14px 0;box-shadow:0 1px 2px rgba(0,0,0,.03)}
    .kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}
    .kpi{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
    .kpi b{display:block;font-size:22px;color:var(--accent);margin-top:4px}
    .kpi b.small{font-size:15px}
    .kpi span{color:var(--muted);font-size:12px}
    table{border-collapse:collapse;width:100%;font-size:13px;background:var(--card)}
    th,td{border:1px solid var(--line);padding:7px 10px;text-align:left;vertical-align:top}
    th{background:#f3f4f6;font-weight:600;white-space:nowrap}
    tr:nth-child(even) td{background:#fafafa}
    td.num{text-align:right;white-space:nowrap}
    tr.sig td{background:var(--sigbg);color:var(--sig);font-weight:600}
    tr.warn td{background:var(--warnbg);color:var(--warn);font-weight:600}
    code{font-family:Consolas,"Courier New",monospace;font-size:12px;word-break:break-all}
    .cm{max-width:520px;width:100%;border:1px solid var(--line);border-radius:8px;display:block;margin:8px 0}
    .fig-img{max-width:100%;width:100%;border:1px solid var(--line);border-radius:8px;display:block;margin:8px 0}
    .muted{color:var(--muted)}
    pre{background:#f3f4f6;border:1px solid var(--line);border-radius:8px;padding:12px 14px;
        overflow-x:auto;font-size:12px;margin:0}
    footer{margin-top:40px;color:var(--muted);font-size:12px;text-align:center}
    """

    def section(title: str, body: str) -> str:
        return f"<h2>{esc(title)}</h2>{body}"

    parts = [
        "<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width,initial-scale=1'>",
        f"<title>APMCM 2026 C · Q1+Q2+Q3+Q4 结果与位置索引 · Team {esc(team)}</title>",
        f"<style>{css}</style></head><body><div class='wrap'>",
        "<h1>APMCM 2026 Problem C · Q1+Q2+Q3+Q4 结果与文件位置索引</h1>",
        f"<p class='sub'>Team {esc(team)} · 生成时间 "
        f"{esc(datetime.now().strftime('%Y-%m-%d %H:%M:%S'))} "
        "· 全部数字由 <code>tables/*.csv</code> 自动读取，全部图片内嵌 base64</p>",
        section(
            "1 · 位置",
            "<div class='card'><table><thead><tr><th>位置</th><th>路径</th></tr>"
            f"</thead><tbody>{''.join(loc_rows)}</tbody></table></div>",
        ),
        section(
            "2 · Q1 分类结果",
            "<div class='kpis'>"
            f"<div class='kpi'><span>RandomForest accuracy</span><b>{esc(rf_acc)}</b></div>"
            f"<div class='kpi'><span>RF macro-F1</span><b>{esc(rf_macro)}</b></div>"
            f"<div class='kpi'><span>SVM 基线 accuracy</span><b>{esc(svm_acc)}</b></div>"
            f"<div class='kpi'><span>校正后显著项</span><b>{len(significant)}</b></div>"
            "</div>"
            "<div class='card'><h3>模型对比（hold-out classification_report）</h3>"
            f"{render_table(metrics)}</div>"
            f"<div class='card'><h3>混淆矩阵</h3>{cm_img}"
            f"<p class='muted'>源文件：<code>{esc(cm_png)}</code>；PDF 版在同目录。</p></div>"
            "<div class='card'><h3>RF 特征重要性</h3>"
            f"{render_table(importance)}</div>",
        ),
        section(
            "3 · Q1 非参数检验",
            f"<p class='muted'>Kruskal-Wallis + Mann-Whitney U，Bonferroni 校正，alpha = {esc(alpha)}；"
            "红色行为校正后显著。完整表见 <code>tables/tab_q1_nonparametric.csv</code>。</p>"
            f"<div class='card'>{render_table(nonparam, highlight='significant')}</div>",
        ),
        section(
            "4 · Q2 信号退化与有效通信距离",
            q2_intro
            + "<div class='kpis'>"
            + f"<div class='kpi'><span>拟合最优 R²（{esc(best_fit.get('class', ''))}）</span>"
            + f"<b>{esc(best_fit.get('r2', ''))}</b></div>"
            + f"<div class='kpi'><span>reliable 最远距离（{esc(best_reliable.get('class', ''))}）</span>"
            + f"<b>{esc(best_reliable.get('effective_m', ''))} m</b></div>"
            + f"<div class='kpi'><span>该距离 bootstrap 95% CI</span><b class='small'>{esc(ci_text)}</b></div>"
            + f"<div class='kpi'><span>{esc(max_distance)} m 保真度最高（{esc(best_fidelity.get('class', ''))}）</span>"
            + f"<b>{esc(best_fidelity.get('mean', ''))}</b></div>"
            + f"<div class='kpi'><span>bootstrap 抽样次数</span><b>{esc(bootstrap_n)}</b></div>"
            + "</div>"
            + "<div class='card'><h3>拉伸指数退化模型拟合参数</h3>"
            + render_table(
                q2_models,
                columns=[
                    "class", "asymptote", "rate", "shape", "scale_m",
                    "rmse", "r2", "n_points", "n_bootstrap",
                ],
            )
            + "</div>"
            + "<div class='card'><h3>分层阈值下的有效通信距离</h3>"
            + render_table(
                q2_effective,
                columns=[
                    "class", "criterion", "threshold", "effective_m",
                    "ci_low", "ci_high", "beyond_data", "bootstrap_n",
                ],
                warn="beyond_data",
            )
            + "</div>"
            + "<div class='card'><h3>融合保真度描述统计（fidelity）</h3>"
            + render_table(
                fidelity_last + [r for r in q2_fidelity if r.get("measure") == "fidelity"
                                 and r not in fidelity_last],
                columns=["class", "distance_m", "n", "n_missing", "mean", "sd", "median"],
            )
            + f"<p class='muted'>此处只列融合后的 fidelity 序列；三项原始指标的完整统计见 "
            + "<code>tables/tab_q2_fidelity.csv</code>。</p></div>"
            + "<div class='card'><h3>敏感性分析</h3>"
            + render_table(
                q2_sens,
                columns=["class", "analysis", "threshold", "reduction", "effective_m", "criterion"],
            )
            + "</div>"
            + "".join(q2_fig_cards),
        ),
        section(
            "5 · Q3 播放实验行为响应与潜伏期预测",
            q3_intro
            + "<div class='kpis'>"
            + f"<div class='kpi'><span>自然叫声响应率</span><b>{esc(call_row.get('rate', ''))}</b></div>"
            + f"<div class='kpi'><span>对照声音响应率</span><b>{esc(ctrl_row.get('rate', ''))}</b></div>"
            + f"<div class='kpi'><span>组合分布置换检验 p</span><b class='small'>{esc(perm_p)}</b></div>"
            + f"<div class='kpi'><span>代表性预测格（有响应 / 无响应）</span>"
            + f"<b class='small'>{n_predicted} / {n_no_response}</b></div>"
            + "</div>"
            + "<div class='card'><h3>总体响应率与三种行为</h3>"
            + render_table(q3_overall)
            + "</div>"
            + "<div class='card'><h3>按 Context / CallType / Distance / Npenguins 的响应率</h3>"
            + render_table(q3_factor, columns=["factor", "level", "type", "n", "events", "rate"])
            + "</div>"
            + "<div class='card'><h3>响应行为组合分布（卡方与置换检验）</h3>"
            + render_table(q3_combo, columns=["type", "combo", "label", "events",
                                              "proportion", "ci_low", "ci_high", "permutation_p"])
            + "</div>"
            + "<div class='card'><h3>统一逻辑框架：response 目标的优势比</h3>"
            + render_table(response_effects, columns=["term", "coef", "odds_ratio",
                                                      "or_ci_low", "or_ci_high", "wald_p"])
            + "<h3>各目标拟合优度</h3>"
            + render_table(q3_fit, columns=["target", "n_events", "aic", "lr_chi2",
                                            "lr_p", "mcfadden_r2", "converged"])
            + "</div>"
            + "<div class='card'><h3>潜伏期模型系数（强度校正 + bootstrap CI）</h3>"
            + render_table(q3_lat, columns=["behavior", "term", "coef", "ci_low",
                                            "ci_high", "n", "smearing", "r2"])
            + "</div>"
            + "<div class='card'><h3>代表性条件预测表（Npenguins 中位数，50/100/150 m）</h3>"
            + render_table(pred_all, columns=["call_type", "distance_m", "behavior",
                                              "p_response", "predicted_latency_s",
                                              "ci_low", "ci_high", "status"])
            + f"<p class='muted'>此处列出跨 Context 边际化的 {esc(marginal)} 行；"
            + "分 Context 的完整 144 行见 <code>tables/tab_q3_latency_predictions.csv</code>。</p></div>"
            + "".join(q3_fig_cards),
        ),
        section(
            "6 · Q4 通信有效性指数与保护情景",
            q4_intro
            + "<div class='kpis'>"
            + f"<div class='kpi'><span>最远 ACE 有效半径（{esc(best_radius.get('call_type', ''))}）</span>"
            + f"<b>{esc(best_radius.get('effective_radius_m', ''))} m</b></div>"
            + f"<div class='kpi'><span>该半径传播 CI</span><b class='small'>"
            + f"{esc(best_radius.get('radius_ci_low_m', ''))}–{esc(best_radius.get('radius_ci_high_m', ''))} m</b></div>"
            + f"<div class='kpi'><span>{esc(max_reduction * 100)}% 相关性损失最大缩减</span>"
            + f"<b class='small'>{esc(worst_row.get('radius_change_pct', ''))}% "
            + f"({esc(worst_row.get('call_type', ''))})</b></div>"
            + f"<div class='kpi'><span>单次播放最多期望响应个体</span>"
            + f"<b>{esc(best_resp.get('expected_responders', ''))} 只</b></div>"
            + f"<div class='kpi'><span>场景格 / 敏感性格</span>"
            + f"<b class='small'>{len(q4_scen)} / {len(q4_sens)}</b></div>"
            + "</div>"
            + "<div class='card'><h3>指数函数与权重生态解释</h3>"
            + render_table(q4_weights, columns=["scheme", "component", "weight",
                                                "functional_form", "ecological_interpretation"])
            + "</div>"
            + "<div class='card'><h3>有效通信半径（基线，含 Q2 bootstrap CI 传播）</h3>"
            + render_table(q4_radius, columns=["call_type", "context", "index_radius_m",
                                               "recognition_radius_m", "effective_radius_m",
                                               "radius_ci_low_m", "radius_ci_high_m",
                                               "beyond_data", "index_unreachable"])
            + "</div>"
            + "<div class='card'><h3>代表性距离上的指数分量明细（跨情境边际 ALL）</h3>"
            + render_table(component_sample, columns=["call_type", "distance_m", "fidelity",
                                                      "signal_component", "combo_component",
                                                      "context_component", "group_component",
                                                      "ace_index", "expected_responders"])
            + "<p class='muted'>完整距离网格共 "
            + esc(len(q4_components))
            + " 行，见 <code>tables/tab_q4_index_components.csv</code>。</p></div>"
            + "<div class='card'><h3>单次播放期望响应个体数（50 / 100 / 150 m）</h3>"
            + render_table(resp_all, columns=["call_type", "distance_m", "signal_component",
                                              "ace_index", "response_probability",
                                              "expected_responders", "recognisable"])
            + "</div>"
            + "<div class='card'><h3>噪声 / 识别阈值组合场景</h3>"
            + render_table(q4_scen, columns=["call_type", "recognition_threshold",
                                             "fidelity_reduction", "effective_radius_m",
                                             "radius_change_pct",
                                             "response_probability_at_reference_m",
                                             "response_probability_change_pct", "beyond_data"],
                           warn="beyond_data")
            + f"<p class='muted'>响应概率在 {esc(ref_d)} m 处评估；"
            + "提高识别阈值与全距离相关性下降两类扰动均列入。</p></div>"
            + "<div class='card'><h3>敏感性分析（p / N / 权重方案）</h3>"
            + render_table(q4_sens, columns=["analysis", "call_type", "parameter", "value",
                                             "n_penguins", "p_individual",
                                             "effective_radius_m",
                                             "expected_responders_at_reference_m"])
            + "</div>"
            + "<div class='card'><h3>样本局限量化诊断</h3>"
            + render_table(q4_diag, columns=["scope", "call_type", "context", "n_trials",
                                             "n_events", "response_rate",
                                             "wilson_ci_half_width", "required_n_for_target",
                                             "min_expected_combo_count",
                                             "combo_low_expected_warning",
                                             "n_distance_points", "q2_beyond_data_classes"])
            + "<p class='muted'>管理建议与未来实验改进的文字结论由 Overleaf 承接，"
            + "此处只给数值依据；<code>beyond_data=True</code> 表示超出 256 m 实测范围的外推。</p></div>"
            + "".join(q4_fig_cards),
        ),
        section(
            "7 · 文件位置索引",
            "<p class='muted'>下表逐个给出项目文件在主位置"
            + ("与桌面副本" if mirror else "")
            + "的绝对路径；相对路径在两个位置中一致。</p>"
            f"<div class='card'><table><thead><tr><th>相对路径</th><th>用途</th>"
            f"<th>字节</th><th>主项目中的绝对路径</th>{mirror_header}</tr></thead>"
            f"<tbody>{''.join(file_rows)}</tbody></table></div>",
        ),
        section(
            "8 · 运行方式",
            "<div class='card'><pre>"
            "cd &lt;上面任一位置&gt;\n"
            "pip install -r requirements.txt\n"
            "python code/env_check.py        # 环境与导入布局自检\n"
            "python code/q1_classify.py      # 重新生成 Q1 图与表\n"
            "python code/q1_verify.py        # 38 项自检，必须 38 passed / 0 failed\n"
            "python code/q2_decay.py         # 重新生成 Q2 图与表\n"
            "python code/q2_verify.py        # 93 项自检，必须 93 passed / 0 failed\n"
            "python code/q3_response.py      # 重新生成 Q3 图与表\n"
            "python code/q3_verify.py        # 113 项自检，必须 113 passed / 0 failed\n"
            "python code/q4_scenario.py      # 重新生成 Q4 图与表（依赖 Q2/Q3 产物）\n"
            "python code/q4_verify.py        # 134 项自检，必须 134 passed / 0 failed\n"
            "python code/make_q1_report.py   # 重新生成本报告\n"
            "</pre><p class='muted'>文件名保留为 <code>q1_report.html</code> 以兼容既有链接，"
            "内容已包含 Q1 + Q2 + Q3 + Q4。不要把单个 .py 单独复制到桌面运行；需要整个项目目录。</p></div>",
        ),
        f"<footer>Team {esc(team)} · APMCM 2026 Problem C · Q1 + Q2 + Q3 + Q4</footer>",
        "</div></body></html>",
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(parts), encoding="utf-8")
    return str(out)


def main(argv: list[str]) -> int:
    """Entry point."""
    mirror: Path | None = None
    out = ROOT / "q1_report.html"
    if "--mirror" in argv:
        i = argv.index("--mirror")
        if i + 1 < len(argv):
            mirror = Path(argv[i + 1]).resolve()
    if "--out" in argv:
        i = argv.index("--out")
        if i + 1 < len(argv):
            out = Path(argv[i + 1]).resolve()
    with (ROOT / "config.yaml").open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    written = build(mirror, out, cfg)
    print(f"[report] {written}")
    print(f"[report] root    = {ROOT}")
    if mirror:
        print(f"[report] mirror  = {mirror}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(__import__("sys").argv[1:]))
