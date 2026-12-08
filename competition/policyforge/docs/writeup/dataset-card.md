---
license: other
license_name: mixed-source-terms
language:
- en
pretty_name: PF-RealWorld
tags:
- policy-compilation
- preference-learning
- distillation
- white-circle-halo-competition
---

# PF-RealWorld

PF-RealWorld was prepared for the **White Circle Halo Competition**. The data represents rule compilation and reopening decisions after a policy amendment. It is research material for training and evaluating compilers. It should not be used to make legal determinations.

The `amendments` configuration contains train-only old and new policy versions, C1-executable reference rules, paired fact patterns and source provenance. The preference configurations contain Halo-compatible `prompt`, `chosen` and `rejected` turns. A passing choice executes against the known oracle and a rejection is a recorded failure. The SDPO configurations contain `messages`, the execution outcome in `passed`, counterexamples in `answer`, and a verified solution in `solution`. A user-facing policy prompt contains neither privileged field.

`receipt.json` identifies the frozen run files, records exact SHA-256 hashes and row counts, and reports the held-out firewall and external overlap checks. The per-config provenance files map rows to their source run and record generator and amendment identifiers when available. Amendment provenance is embedded in each amendment. Only a file explicitly marked as exact training data can reproduce a selected Halo checkpoint.

## Source rights and attribution

| Source | Applicable terms |
|---|---|
| eCFR | U.S. federal government text, public domain in the U.S. Source URLs carry the snapshot date and section. [17 U.S.C. § 105](https://www.govinfo.gov/content/pkg/USCODE-2024-title17/html/USCODE-2024-title17-chap1-sec105.htm) |
| EUR-Lex | EU legal-document reuse under Decision 2011/833/EU, subject to the item's notice. CC0 applies to EUR-Lex metadata. EU-owned editorial and consolidated texts are CC BY 4.0. [EUR-Lex legal notice](https://eur-lex.europa.eu/content/legal-notice/legal-notice.html?locale=en) |
| Catala | Apache-2.0 examples at the pinned source revision. [Catala examples](https://github.com/CatalaLang/catala-examples) |
| OPA Gatekeeper Library | Apache-2.0 examples at the pinned source revision. [Gatekeeper Library](https://github.com/open-policy-agent/gatekeeper-library) |
| Synthetic blueprints | CC0-1.0 source blueprints. |
| Web policy pages (Tavily discovery, Firecrawl scrape) | The New York Public Library, State of Maine and City of Phoenix. Each row records the page owner, URL and retrieval date. Open-weight models generated amendments from published fee, fine and rule facts. Maine and Phoenix carry source-terms labels for factual derivatives. Some NYPL versions retain source prose and require a reuse-rights decision before publication. |

These are source terms. The receipt's per-file rights and generator provenance govern any release decision about the derived rows. The frozen amendments include eCFR, Catala, OPA, public web policy pages and PolicyForge-authored blueprints. EUR-Lex has no rows in that snapshot.

## How verification works

PolicyForge generates policy candidates using open-weight models, then executes the programs with the C1 checker against declared witnesses. The source terms, reference programs, formatting and finite witness coverage limit how broadly the result can be applied. A verifier pass establishes agreement on the checked cases. The code and receipt identify the generator set and source revision used for each published file.

The offline release audit indexes development, dev-hard, both screens, held-out generator families and staged anchors, real-statutes, PolicyCompiler, the public B6 source prompts and the pinned DeonticBench whole and hard splits. It reports normalized exact matches, 5-gram containment at or above 0.8, and 5-gram Jaccard at or above 0.5. Counts and hashes carry the audit evidence. Candidate rows that hit an overlap threshold are excluded. If a frozen training file has hits, the receipt marks it blocked because filtered bytes could not reproduce the measured checkpoint.
