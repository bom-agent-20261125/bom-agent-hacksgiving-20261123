# Reproduce

```bash
pip install -r requirements.txt
python code/q1_classify.py && python code/q1_verify.py    # 38 assertions
python code/q2_decay.py    && python code/q2_verify.py    # 93 assertions
python code/q3_response.py && python code/q3_verify.py   # 113 assertions
python code/q4_scenario.py && python code/q4_verify.py   # 134 assertions
```

38 + 93 + 113 + 134 = **378/378 assertions, all passing**; the random seed is fixed at 42 (`config.yaml`), so every table in `tables/` and figure in `figures/` is bit-reproducible.

The full suite was executed on the Fly.io Sprite `wild-scarlet-serpent`; the archived run evidence is stored alongside this file:

- `evidence/env_check.log` — environment check (interpreter + library versions)
- `evidence/sprite_run.log` — full pipeline run log on the Sprite
- `evidence/sprite_sha256.txt` — SHA-256 checksums of the outputs

> AI生成
