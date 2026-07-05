# VOID — corrupted CVEfixes metrics (pre-fix)

These metrics were computed BEFORE the CVEfixes loader bug was fixed (2026-06-05).
Every label=1 (vulnerable) input was the literal string "False"/"True" instead of
source code (datasets/cvefixes.py used the `before_change` boolean flag as code).

All numbers here are scientifically invalid: recall=0 for competent models;
the few non-zero results are token-echo / always-YES artifacts.

Kept only for the before/after record. Do NOT cite. Valid metrics live in results/metrics/.
