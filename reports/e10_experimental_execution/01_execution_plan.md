# E1.0 Experimental Execution Plan

## 1. Execution Order
- **Phase E1.0-B (Pilot, 20k pairs):** Optional engineering/pilot run (`12 train + 24 eval`, `~3.09–6.56 h` on RTX 3050). If used to inspect settings, evaluate on FLORES `dev` only; keep `devtest` strictly held out.
- **Phase E1.0-C (Full Matrix, 100k pairs):** Recommended incremental group order (completing each matched 2-train + 4-eval group before advancing):
  1. `hi` `v8000`: `python scripts/run_scheduler.py --config configs/full.yaml --languages hi --vocab-sizes 8000 --order train-first --execute`
  2. `bn` `v8000`: `python scripts/run_scheduler.py --config configs/full.yaml --languages bn --vocab-sizes 8000 --order train-first --execute`
  3. `ta` `v8000`: `python scripts/run_scheduler.py --config configs/full.yaml --languages ta --vocab-sizes 8000 --order train-first --execute`
  4. `hi` `v16000`: `python scripts/run_scheduler.py --config configs/full.yaml --languages hi --vocab-sizes 16000 --order train-first --execute`
  5. `bn` `v16000`: `python scripts/run_scheduler.py --config configs/full.yaml --languages bn --vocab-sizes 16000 --order train-first --execute`
  6. `ta` `v16000`: `python scripts/run_scheduler.py --config configs/full.yaml --languages ta --vocab-sizes 16000 --order train-first --execute`

## 2. Training Configuration Policy
- **Default (`configs/full.yaml`):** `fp16`, `batch_tokens=4096`, `grad_accum_steps=2`, `max_batch_sentences=64`, `max_steps=20000`, `lr=5e-4`, `warmup_steps=1000`, `seed=42`.
- **Single-GPU Rule:** Run only ONE GPU training/evaluation process at a time on the RTX 3050.
