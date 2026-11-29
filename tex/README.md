# tex/ — APMCM 2026 Problem C 论文（Overleaf 用，分文件结构）

队号 26305945，选题 C。官方 apmcmthesis 模板类 + **已填入真实数字**的分文件论文
（数字来自 `tables/*.csv`，流水线 378 项断言验证通过）。

## 文件清单

| 文件 | 用途 |
|---|---|
| `apmcmthesis.cls` / `apmcmthesis.cfg` | 官方模板类与配置，**不要修改** |
| `main.tex` | 装配文件：队号配置、字体兼容（Overleaf 用 TeX Gyre Termes，本地回退 Times New Roman）、按序 `\input` 各节、17 条真实参考文献 |
| `summary.tex` | 第 1 页摘要页（含论文标题、四问关键数字、关键词） |
| `sections/intro.tex` | 引言（[TODO] 待写背景） |
| `sections/assumptions.tex` | 模型假设（编号 + 论证） |
| `sections/symbols.tex` | 符号表 |
| `sections/model.tex` | 全文主体：数据说明 + 四问（真实数字 + 图表引用） |
| `sections/sensitivity.tex` | 灵敏度汇总 + 378 项断言验证 + 优缺点 |
| `sections/conclusion.tex` | 逐问结论（带数字）+ 保护建议 |
| `appendix.tex` | 软件环境 + `\lstinputlisting` 四个主程序源码 |

注意：本目录位于仓库 `tex/`，图表与代码在仓库根目录，因此 `main.tex` 用
`\graphicspath{{figures/}{../figures/}}`、附录用 `../code/`；Overleaf 项目里
main.tex 与 figures/ 同级时用 `figures/`、`code/`（整包 zip 已按此适配）。

## Overleaf 使用步骤

1. 推荐：上传根目录的 `APMCM2026_C_26305945_Overleaf.zip`（New Project → Upload
   Project，或现有项目里上传 zip 自动解压）——主文档在根目录、figures/code 同级。
2. Menu → Settings：Compiler 选 **XeLaTeX**；Main document 设 `main.tex`
   （整包）或 `tex/main.tex`（本仓库直连）。
3. **编译必须跑满**：出现 undefined references / `Page X of ??` / 空目录时，
   点 Recompile（from scratch）让它多跑几遍，目录与总页数才会回填。
4. 剩余 `[TODO]`（约 15 处）为解读性文字，按 CSV 数字与图表润色补写。

## 提交命名（官方 Essay format and submission specifications）

| 材料 | 命名 | 说明 |
|---|---|---|
| 论文 | `Capmcm26305945.pdf` | 题号 C + 报名编号 |
| 支撑材料 | `Capmcm26305945fj.zip` | 程序/结果，不含赛题原始数据 |

三者在 2026-11-30 09:00 前通过报名系统一起提交（建议提前 1 小时）。

## 合规自查清单（提交前逐条核对）

- [ ] 第 1 页为摘要页（含标题），第 2 页为目录，第 3 页起正文
- [ ] 页眉只含队号+页码，`Page X of Y` 已回填（无 `??`）
- [ ] **正文（附录前）≤ 25 页**，附录不限页数
- [ ] 全英文；正文、图表、图注中不得出现中文
- [ ] 正文任何位置无姓名/学校/队名（参考文献中机构名除外）
- [ ] 引文用方括号 `[1]` 标注且与文末 References 一一对应；图书类注明页码
- [ ] 14 张实验图已嵌入且能显示（混淆矩阵/特征重要性/类F1/保真度分量/保真度/阈值扫描/响应率/分行为CI/潜伏期/指数/半径情景/响应者/情景网格/倾向敏感性）
- [ ] 附录含软件环境说明与全部源代码
- [ ] 导出 PDF 后重命名为 `Capmcm26305945.pdf`
- [ ] `beyond_data=True` 的外推结论已注明（P2 两处已在文中标注）

> AI生成


## 补充实验图（paper figures）

正文 14 张图中的 10 张补充图由 `code/make_extra_figures.py` 从 `tables/*.csv`
直接渲染（png+pdf, dpi 300，PDF 无 CreationDate 保证字节稳定）：
`fig_q1_feature_importance / fig_q1_class_metrics / fig_q2_fidelity_measures /
fig_q2_threshold_scan / fig_q3_overall_ci / fig_q3_latency_distance /
fig_q4_radius_context / fig_q4_responders_distance / fig_q4_scenario_grid /
fig_q4_sensitivity_pi`。重跑：`python code/make_extra_figures.py`。

> AI生成
