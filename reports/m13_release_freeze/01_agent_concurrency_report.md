# M1.3 Agent Deployment & Concurrency Report

- **Wave A (7 concurrent subagents, CPU-side read-only):** Agents 1, 2, 3, 4, 5, 8, and 9 executed in parallel, producing reports `03_` through `11_`.
- **Wave B (5 concurrent subagents, disjoint file ownership):** Agents A (`bpe_tokenizer.py`), B (`trainer.py`), C (`evaluate.py`, `stats.py`, `tables.py`, `visualize.py`), D (`run_experiment.py`, `run_scheduler.py`, `hardware.py`), and E (`02_findings_registry.json`, `README.md`, `student_guide.md`) executed in parallel. (Note: `C:` disk space hit 0 MB mid-wave and was resolved by `uv cache clean` freeing 4.7 GiB.)
- **Wave C (Serialized GPU execution):** Subagent `Agent 6` encountered platform quota exhaustion (`429 RESOURCE_EXHAUSTED`), which is transparently disclosed; Wave C Phase 1 (Inference Equivalence) and Phase 2 (Sustained GPU Stability) were executed sequentially on the RTX 3050 by the Lead Orchestrator (`scripts/run_m13_gpu_qualification.py`).
- **Wave D (Release Verification):** Lead Orchestrator executed the full 95-test `.venv-cuda` regression suite, compiled the release-gate matrix, froze `audit/m13-final-release-integrity`, and tagged `v1.0.0-rc1`.
