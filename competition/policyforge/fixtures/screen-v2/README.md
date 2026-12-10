# Handwritten policy screen v2

This fixed evaluation slice contains 24 fictional amendments across 12 new policy domains. Each version is standalone. Each domain source file records its public-policy inspiration, scoped amendment, field contract, output vocabulary, eight changed cases and eight controls. Amounts are in cents. The prose and policy changes are original benchmark material.

The witness table for each amendment is a separate, hand-worked implementation on the test cases. Its first columns, in schema order, are case facts. Its last two columns are the decision or amount for each version. The builder checks every table entry against the two reference programs in C1. A pair joins a changed witness to a nearby unchanged witness and is scored with the existing B1 criterion. The manifest records structure coverage and the SHA-256 of the exact JSONL bytes.

Rebuild and produce the review packet from the repository root:

```bash
python3 fixtures/screen-v2/build_amendments.py --blind runs/20261207-screen-v2-blind
```

Send a reviewer only `view.json`. It includes one independently shuffled case from each amendment with the standalone policy, fields and outputs. The corresponding `key.json` stays with the fixture owner.

Add the slice to an offline development checkpoint run with `--screen-v2`, or run it on its own:

```bash
python3 -m policyforge.eval.command --model MODEL --seed 303 --split dev \
  --screen-v2-only --out runs/screen-v2-eval
```

The slice uses `b1_screen_v2` in both predictions and metrics. The loader verifies the manifest and sidecar checksum before loading a checkpoint. The separate `screen-v2` split is outside the world generator and refused by the training and rewrite entry points.
