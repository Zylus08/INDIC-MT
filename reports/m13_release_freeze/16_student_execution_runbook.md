# Student Execution Runbook (v1.0.0-rc1)

## 1. Prerequisites & Environment Preflight
```powershell
cd E:\INDIC-MT
.\.venv-cuda\Scripts\Activate.ps1
python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))"
Get-PSDrive C, E | Select-Object Name, @{N='FreeGB';E={[math]::Round($_.Free/1GB,2)}}
```

## 2. Artifact Integrity & Scheduler Dry-Run
```powershell
python -m pytest -q
python scripts/run_scheduler.py --config configs/pilot.yaml
python scripts/run_scheduler.py --config configs/full.yaml
```

## 3. Pilot Matrix Execution (20k pairs, ~3.1–6.6 h)
```powershell
python scripts/run_scheduler.py --config configs/pilot.yaml --order train-first --execute
```

## 4. Incremental & Complete Full Matrix Execution (100k pairs)
```powershell
# Recommended incremental slice (Scope 1: Hindi 8k, ~3.6-8.9 h)
python scripts/run_scheduler.py --config configs/full.yaml --languages hi --vocab-sizes 8000 --order train-first --execute

# Complete 12-train / 24-eval matrix (resumable across sessions)
python scripts/run_scheduler.py --config configs/full.yaml --order train-first --execute

# Evaluation-only on completed checkpoints (or after interruption)
python scripts/run_scheduler.py --config configs/full.yaml --eval-only --execute
```

## 5. Analysis & Tables (After Runs Complete)
Use `src.analysis.stats`, `src.analysis.tables.write_all_tables`, and `src.analysis.visualize` as documented in [docs/student_guide.md](../../docs/student_guide.md).
