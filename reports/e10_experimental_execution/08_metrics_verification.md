# Metrics Verification Contract (E1.0)

- **BLEU:** `sacrebleu.metrics.BLEU` (`nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0`).
- **chrF++:** `sacrebleu.metrics.CHRF(word_order=2)` (`nrefs:1|case:mixed|eff:yes|nc:6|nw:2|space:no|version:2.6.0`).
- **Fertility:** Non-special subword tokens (`t not in {pad_id, bos_id, eos_id}`) divided by whitespace-delimited words.
- **Comparisons:** `training_effect = B - A`, `canonical_robustness_loss = A - C`, `stochastic_robustness_loss = B - D`, `robustness_gain = (A - C) - (B - D)`.
- **Missing Runs:** Marked `PENDING` in `src/analysis/tables.py`; never replaced with `0.0` or synthetic values.
