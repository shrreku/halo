# Compiler-screen development amendments

`amendments.jsonl` holds 12 amendments for the Dec 4 local compiler screen ([plan: schedule](../../docs/policyforge-plan.md#schedule)). Each line is one `Amendment.to_dict()` (`policyforge/world/types.py`) with `split="screen"`. The screen asks whether a prompted Qwen3-4B compiler makes consequential semantic errors when it compiles realistic policy text before and after an amendment.

These are development material. They are not held-out data and must never be used as B1 evaluation items.

## How they were authored

- The authoring source is `build_amendments.py`. Running it rewrites the JSONL, and `tests/test_screen_fixtures.py` checks that the file matches the builder exactly.
- All prose was written fresh for this lane in an operator voice: playbooks, runbooks and routing notes. None of it is copied from `experiments/ruleshift_families.py`. Length and register vary. Most policies include clauses that decide nothing (postage, points, reminders, per-diems, retries, hotel rates) and fields that act as distractors (`order_total`, `fare_difference_eur`, `on_office_network`, `failed_retries`).
- Every version is the full standalone policy, because a compiler reads each version on its own. The old and new versions of one amendment share a single public schema, and every case carries exactly the schema's fields.
- Each version has a hand-written reference `decide(case)` that passes `policyforge.rules.validate`. Every truth label was written by hand next to its case in the builder. The test runs both references through `run_rule` and asserts all of the following: each hand label holds, every `changed` case differs between versions, and every `unchanged` case does not.
- Interval wording is pinned down in the prose, e.g. "day 0", "the 45th day still counts", "more than", "at least" or "up to and including". A second reader should be able to recover every label from the prose and field descriptions alone. Wherever a case would have been underspecified, the prose was changed or the case dropped. Examples: bags over 32 kg are out of scope and absent from the cases; changes to a different route are out of scope; refunds are floored at 0.
- Numeric policies declare `outputs == ["number"]` and state the unit in the prose (EUR for baggage, cents for refunds). The harness lane needs to treat that token as "a number". Decisions are compared with `policyforge.rules.same_output`, which allows 0.01 of tolerance.
- **No model has seen these fixtures.** No model was called while authoring them (no Ollama, no API), and no model outputs on them existed when they were written. The prose has not yet been adjudicated by the second reader.

## Coverage

| id | family | edit kind | output | pairs |
|---|---|---|---|---|
| screen-retail-01 | retail_returns | boundary | refund_to_card / store_credit / decline | 5 |
| screen-retail-02 | retail_returns | exception | refund / exchange_only / decline | 5 |
| screen-airline-01 | airline_fees | tighten | number (EUR) | 5 |
| screen-airline-02 | airline_fees | relax | free_change / change_with_fee / not_changeable | 5 |
| screen-fitness-01 | fitness_classes | relax | no_charge / warning / charge_fee | 4 |
| screen-fitness-02 | fitness_classes | override | restore_session / forfeit_session | 4 |
| screen-expense-01 | expense_approval | tighten | auto_approve / manager_review / finance_review / reject | 5 |
| screen-expense-02 | expense_approval | override | approve / needs_vp / deny | 4 |
| screen-access-01 | account_access | exception | allow / require_second_factor / lock | 4 |
| screen-access-02 | account_access | tighten | proceed / reauthenticate / forbid | 5 |
| screen-billing-01 | subscription_billing | relax | number (cents) | 5 |
| screen-billing-02 | subscription_billing | boundary | active / read_only / suspended | 5 |

That is 6 families. By edit kind: relax 3, tighten 3, override 2, boundary 2, exception 2. There are 56 pairs: 17 ordinary, 20 boundary and 19 exception.

## Intended reading of each trap

The per-amendment `note` field gives the same information in short form.

- **retail-01:** The day-30 cut-off changes from exclusive to inclusive ("window closes at the start of day 30" becomes "day 30 is still accepted"). Only day 30 moves. Opened electronics at day 30 become store credit, not a card refund. Damaged items still win over final-sale, and final-sale still loses at day 30.
- **retail-02:** The 90-day window is for **members only**, and only for **apparel and footwear**. A non-member at day 60 is still declined, and so is a member returning equipment at day 60. Inside the longer window the worn and receipt rules still apply: worn footwear is exchange-only, other worn items are declined, and an item with no receipt is exchange-only.
- **airline-01:** "More than 20 kg" and "more than 28 kg" exclude 20.0 and 28.0 exactly. The €75 tier replaces the €50 surcharge rather than adding to it. The surcharge applies to free bags. The online discount never reduces the surcharge. Gold adds a free bag and Silver adds nothing.
- **airline-02:** The prose gives days (3 days, 14 days) but the field is in hours (72, 336), and the new 24-hour cut-off is inclusive ("at least 24 hours"). Light fares stay unchangeable even at 400 hours. A disruption makes the change free whatever the notice. The fare difference never matters.
- **fitness-01:** The relaxed cut-off applies to group classes only, and the field is in minutes (240 for group, 720 for reformer). The premium override over the reformer charge, the first-late-cancel warning and the no-show charge are unchanged.
- **fitness-02:** The new medical override takes precedence over the notice rule. It is withdrawn for clients with **two or more** forfeits in 90 days, who then fall back to the notice rule, so with 24 hours' notice they still get the session back. The old text's "we don't accept medical notes" sentence must not leak into the new version.
- **expense-01:** Two thresholds tighten. "More than 60 days" keeps day 60 valid. "$25 or more" makes $25.00 need a receipt. Under first-match order, the new rejections take precedence over finance review and over the director's $2,000 limit.
- **expense-02:** Client funding removes the VP sign-off and nothing else. The cabin rules still deny a non-executive business-class booking on a 3-hour flight, and a premium-economy booking whose longest segment is exactly 4.0 hours. A segment of exactly 6.0 hours is not "longer than 6 hours".
- **access-01:** The lockout exception covers **hardware keys only**; SMS and authenticator-app users are still locked. With 5 or more failures, a key user is asked for the second factor even on a known device in the right country. With 4 failures there is no lockout, so the result is unchanged.
- **access-02:** The re-authentication limits drop from 2 h / 12 h to 15 min / 1 h, and the field is in minutes. 15 and 60 minutes are still fine ("more than"). Permissions are checked first: an admin trying to change the payout account is forbidden, never asked to re-authenticate. The office network and the invite and billing actions are untouched.
- **billing-01:** The annual partial refund rises from 50% to 75%. The $25 fee (**2500 cents**) still comes off, and the output is in cents. Days 30 and 179 fall in the partial band; days 29 and 180 do not. Monthly plans and outage refunds do not change.
- **billing-02:** Two boundaries move in opposite directions. The grace period now includes day 7 (looser) and suspension starts at day 21 rather than after it (stricter). Enterprise accounts are never suspended, and invoice-terms customers at day 21 are still active.

## Traps expected to be hardest

1. **billing-02, opposite-direction boundaries in one edit.** A compiler that flips both comparisons the same way, or keeps `> 21`, gets day 7 or day 21 wrong. It can also suspend enterprise accounts at day 21.
2. **airline-01, numeric fee composition.** The €75 tier replaces the €50 surcharge, the surcharge applies to free bags, the discount is excluded from it, and Gold adds a bag while Silver adds none. Each case lands on a different subset of these clauses, and one slip gives a wrong number.
3. **expense-02, scoped override.** "The cabin rules still apply in full" has to survive the override. A compiler that puts `if client_funded: return "approve"` before the cabin checks approves disallowed cabins.

## Second-reader adjudication (Dec 4)

A blind second reader (Codex gpt-6.2-sol, high effort) saw only policy text, fields, outputs and shuffled
unlabelled cases. It matched the author's labels on 223/224 decisions. The one disagreement
(`screen-access-01`, 9 failures with a hardware key on a business-admin account, new version) is kept with
the author's label: the exception states key users "must complete the second factor instead". It flagged 8
cases in 4 amendments as ambiguous; the prose was clarified toward the reading both readers chose, with no
label changes:

- `screen-airline-02`: Classic change bands stated as disjoint ranges (14 days = 336 hours or more; less
  than 14 days but at least 24 hours; less than 24 hours).
- `screen-fitness-01`: "first late cancellation of a group class"; `late_cancels_this_month` counts group
  classes only.
- `screen-access-02`: owners can do everything, and only owners change the payout account.
- `screen-billing-02`: enterprise accounts follow the same active/read-only rules and stay read-only where
  others would be suspended.

Record: `runs/20261204-screen-adjudication/` in the main checkout (key, blind view, decisions, disagreements).
