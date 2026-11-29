# Student Analysis & Execution Guide (E1.0)

## 1. Preflight & Environment
```powershell
Set-Location E:\INDIC-MT
$env:TEMP = "E:\INDIC-MT\.cache\tmp"
$env:TMP = "E:\INDIC-MT\.cache\tmp"
$env:UV_CACHE_DIR = "E:\INDIC-MT\.cache\uv"
.\.venv-cuda\Scripts\Activate.ps1
```

## 2. Running Assessed Experiments
- **Pilot (20k):** `python scripts/run_scheduler.py --config configs/pilot.yaml --order train-first --execute`
- **Full Incremental (recommended):**
  `python scripts/run_scheduler.py --config configs/full.yaml --languages hi --vocab-sizes 8000 --order train-first --execute`
- **Full Complete Matrix:**
  `python scripts/run_scheduler.py --config configs/full.yaml --order train-first --execute`

## 3. Generating Tables, Plots & Statistical Comparisons
Once runs complete in `artifacts/metrics/` and `artifacts/predictions/`:
- Load metrics JSONs and compute `B - A`, `A - C`, `B - D`, `(A - C) - (B - D)` via `src.analysis.stats`.
- Generate Markdown/CSV Tables 4.3.1 & 4.3.2 via `src.analysis.tables.write_all_tables`.
- Generate loss, BLEU, chrF++, fertility, robustness plots, and translation examples via `src.analysis.visualize`.
- Evaluate `RQ1`–`RQ4` objectively from measured outputs without overclaiming single-seed results.
