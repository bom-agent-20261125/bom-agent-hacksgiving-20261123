# bom-agent-hacksgiving-20261123

Agent demo for **Hacksgiving 2026** — autonomous input reading → rule/model-based decisions → a recomputable report, built and verified by an autonomous coding agent on the Fly.io Sprite `wild-scarlet-serpent`.

## Hacksgiving

### What this is

This is an agent: it autonomously reads its inputs, applies rule- and model-based decisions, and generates a recomputable report. It was built and verified by an autonomous coding agent.

It runs on the Fly.io Sprite `wild-scarlet-serpent` and uses at least 1 connector.

### Verification

- **378/378 scripted assertions pass** (38 + 93 + 113 + 134 across the four problems).
- Random seed fixed at **42** (`config.yaml`); no magic numbers — every threshold and weight lives in the config.
- All result tables (`tables/*.csv`) and figures (`figures/`, PNG 300 dpi + PDF) are regenerable from the code.

### Reproduce

```bash
pip install -r requirements.txt
python code/q1_classify.py && python code/q1_verify.py    # 38 assertions
python code/q2_decay.py    && python code/q2_verify.py    # 93 assertions
python code/q3_response.py && python code/q3_verify.py   # 113 assertions
python code/q4_scenario.py && python code/q4_verify.py   # 134 assertions
```

### Evidence

The run executed on the Sprite is archived in `evidence/` (5 files):

| File | Bytes | Content |
|---|---|---|
| `evidence/env_check.log` | 631 | environment check (interpreter + libraries) |
| `evidence/sprite_run.log` | 16,897 | full pipeline run log on the Sprite |
| `evidence/sprite_sha256.txt` | 2,199 | SHA-256 checksums of the outputs |
| `evidence/commits.txt` | 969 | build log: pipeline, assertion counts, publication note |
| `evidence/REPRODUCE.md` | 897 | reproduction instructions |

Cross-reference: The accompanying APMCM paper states that every quantitative claim is produced by this repository code and checked by 378 scripted assertions; the same suite was executed on the Sprite.

## Repository layout

```
code/       agent pipeline: q1_classify / q2_decay / q3_response / q4_scenario + self-check *_verify.py
tables/     result CSVs — the single source of every number
figures/    result figures (PNG 300 dpi + PDF)
data/       input CSVs (Data01–Data11)
config.yaml all thresholds / weights / hyperparameters (seed = 42)
evidence/   Sprite run evidence (5 files)
```

## Appendix — APMCM paper mirror

The following are kept as the **APMCM appendix / paper mirror** of the same project, not the Hacksgiving submission body:

- `Capmcm26305945.pdf` — APMCM appendix / paper mirror (PDF)
- `tex/` — APMCM appendix / paper mirror (LaTeX sources)

### Overleaf 用法

1. GitHub 导入本仓库为 Overleaf 项目（或上传 zip）。
2. Menu → Settings：Compiler 选 **XeLaTeX**；Main document 设为 `tex/main.tex`。
3. 填写正文：全文搜索 `[TODO` 逐项替换；数字以 `tables/*.csv` 为准。

详细说明与提交前合规清单见 `tex/README.md`。

### 提交命名（官方 Essay format and submission specifications）

| 材料 | 命名 |
|---|---|
| 论文 | `Capmcm26305945.pdf` |
| 支撑材料 | `Capmcm26305945fj.zip` |

### 纪律提醒

- 论文、图表、commit 中只出现队号，不出现姓名/学校/队名。
- 正文（附录前）≤ 25 页，全英文，页眉只含队号+页码（模板已内置）。
- 引文用方括号 `[1]` 标注，文末 References 对应；附录含软件说明与源代码。

结果数字以 `tables/` 为准；论文引用 `beyond_data=True` 的外推结论须注明。

> AI生成
