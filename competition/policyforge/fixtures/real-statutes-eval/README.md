# Real-statutes evaluation (sealed)

17 amendments that restate real rule changes from three license-clean sources: US CFR Title 14 (DOT aviation
consumer rules, public domain), US CFR Title 7 (SNAP, public domain) and statutes encoded in the Catala examples
(Apache-2.0: US IRC section 121, French allocations familiales and aides au logement). Both CFR titles are on the
sealed evaluation list (`SEALED_EVAL_CFR_TITLES`) and no Catala file used here is a training source. The split is
`heldout`, so training and rewrite entry points refuse these rows.

| Source | Amendments |
|---|---|
| US CFR Title 14 (DOT aviation) | 6 |
| US CFR Title 7 (SNAP) | 6 |
| Catala examples (IRC 121, allocations familiales, aides au logement) | 5 |

The set mixes three probes: real-world transfer, hard numerical composition (progressive brackets, table schedules,
proration, multi-step deductions, rolling windows) and false-alarm selectivity (4 editorial `rewrite`
amendments in which no decision changes; they carry `stability_cases` instead of pairs, as `eval/command.py` reads
them). Every non-rewrite amendment has 8 to 11 B1 pairs.

Each witness row has hand-worked labels for both versions; the builder checks all 556 labels against the C1
references, and checks that outputs are identical on a second run and under a shuffled case order. Single-site
structural mutants of every reference (comparison flips and negations, and/or, `not`, if-deletion, forced if,
conditional swap, min/max, +/-, floor division, label swap) that differ from the reference on a 4,000-case pool are
all killed by the witnesses (662 of 662 non-equivalent mutants). The manifest records zero overlap with every
evaluation split and with the training corpora, and records the blind adjudication: gpt-4.1-mini-2025-04-14 compiled every
version from `compiler_view()` alone with the standard compile prompt and agreed with the references on every
witness case in 34 of 34 versions.

Schedule values are official for the cited year except the aides au logement amendment, whose ceilings are rounded
2017 values and whose participation formula is a simplified stand-in (`values` in the manifest). Each version is
standalone; amounts and units are stated in the prose.

Rebuild from the repository root (the blind-adjudication replies are reused from `runs/`):

```bash
.venv/bin/python scripts/build_real_statutes_eval.py
.venv/bin/python -m pytest -q tests/test_real_statutes_eval.py
```
