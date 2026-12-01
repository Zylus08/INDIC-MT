# Pilot Execution Summary (E1.0-B)

**Status:** `SKIPPED — M1.1–M1.3 AUTHENTIC-DATA QUALIFICATION USED`

Per E1.1 supervision directive, the optional complete 20,000-pair pilot matrix (`12 train + 24 eval`) is skipped in favor of the existing M1.1–M1.3 authentic-data qualification evidence:
- M1.1 authentic Hindi 20k qualification (`pilot_qual_hi_v8000`, quarantined pre-M1.2).
- M1.3 authentic Hindi 20k compatible qualification (`pilot_qual_m13_hi_v8000`, `val_loss=6.9502`, `5.0569 sent/s` on FLORES `dev_hi`, `0` NFC mismatches).
- M1.3 sustained `3×300`-step authentic `full` stress runs across `hi` (`fp16`), `ta` (`bf16`), and `bn` (`fp16` + resume) at `46°C–58°C` with finite losses and verified OOM recovery.
