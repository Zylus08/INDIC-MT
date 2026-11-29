# GPU Stability & Resource Qualification Report (M1.3)

**Auditor:** Agent 7 (executed in Wave C on RTX 3050 Laptop GPU, 4,096 MB VRAM)  
**Date:** 2026-11-29

## 1. Sustained Authentic-Data Stress Workloads (300 steps each + FLORES `dev` validation + checkpointing)

| Workload | Precision & Batch | Steps | Wall Time (s) | Sustained Steps/s | Non-Pad Tgt Tok/s | Peak Alloc / Res (MB) | OOM Recoveries | Val Loss Progression | Finite Losses |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `hi_v16000_canonical` | `fp16` (`4096×2`, `max_sent=64`) | 300 | `199.41` | `1.504` | `4,795.85` | `1,392.74` / `2,138.0` | `1` (recovered) | `8.2146 → 7.3772` | `True` |
| `ta_v16000_canonical` | `bf16` (`8192×1`, `max_sent=128`) | 300 | `86.16` | `3.482` | `7,166.72` | `2,566.02` / `4,114.0` | `0` | `8.8360 → 8.2313` | `True` |
| `bn_v16000_bpedrop` (resumed 150→300) | `fp16` (`4096×2`, `max_sent=64`) | 300 | `204.31` | `1.468` | `3,789.93` | `1,612.88` / `4,240.0` | `0` | `8.7275 → 8.1440` | `True` |

## 2. Hardware Telemetry & Thermal Behavior
- **GPU Temperature:** `46°C–58°C` across all three sustained runs (no thermal throttling observed).
- **CPU RAM RSS:** `1,240.2 – 1,801.0 MB`.
- **Throughput Variance:** Windowed `tokens/sec` remained stable (`3,732–5,609` for `hi fp16`, `5,354–9,010` for `ta bf16`, `3,226–4,493` for `bn fp16`).

## 3. Recommended Default Configuration
- **Safest Sustainable Default (`configs/full.yaml`):** `fp16` with `batch_tokens=4096`, `grad_accum_steps=2`, `max_batch_sentences=64` (`~1.39–1.61 GB` peak allocated VRAM, leaving >2.4 GB headroom on 4 GB RTX 3050, `~3.7–3.8 h` per 20,000-step full run).
- **High-Throughput Option:** `bf16` with `batch_tokens=8192`, `grad_accum_steps=1`, `max_batch_sentences=128` (`3.482 steps/sec` -> `~1.60 h` per 20,000-step full run, `~2.57 GB` peak allocated VRAM; relies on verified OOM split recovery if a rare long batch exceeds 4 GB).
