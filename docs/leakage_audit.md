# Leakage audit — P1 fraud baseline (week 1)

Measured output: [`reports/leakage_audit.md`](../reports/leakage_audit.md).
This file is the interpretation: what the numbers mean and what would break in a real bank.

---

## 1. What was checked

| Check | Method |
|---|---|
| Duplicate transactions | whole-row equality, and `(Time, Amount, V1–V3)` key |
| Duplicates across splits | rows appearing in more than one split (`count_cross_split_duplicates`) |
| Time travel | split ordering + shared timestamps at boundaries |
| Label drift over time | fraud rate per hour bucket |
| Split-strategy optimism | same model, time split vs random split, same features |
| Feature availability | which columns exist when the transaction is authorised |
| Constant / null features | cardinality and null count per column |

---

## 2. Results that matter

### 2.1 Duplicates exist, but not across splits

- **1,081 exact duplicate rows** out of 284,807 (0.38%).
- **0 feature rows appear in more than one split** (checked without `Class`, so a row
  repeated with a conflicting label is still counted). The audit script now asserts this.
- **3 rows share one second** (`t = 151328s`) across the valid/test boundary: 2 in valid,
  1 in test. Different transactions, same timestamp — not row leakage.

Reading: the duplicates are repeated transactions inside their own time window. They do not
leak train information into test. They still matter for a different reason: a duplicated
transaction is counted twice in training, so the model over-weights whatever pattern it
carries. In a real pipeline the dedupe key is the transaction id, which this dataset does
not ship — so the audit can only say "duplicates exist, none cross the boundary, dedupe
needs a business key we don't have".

### 2.2 The real finding: random splits inflate the tail, not the middle

| Strategy | PR-AUC | Recall @ 1% FPR |
|---|---|---|
| Time split | 0.7082 | **0.8077** |
| Random split | 0.7244 | **0.9367** |
| Gap | +0.0162 | **+0.1290** |

PR-AUC barely moves (+1.6 points). Recall at a 1% false-positive budget moves **+12.9 points**.

Reading: PR-AUC averages over the whole ranking, so one lucky overlap barely shifts it.
Recall@1%FPR is a **tail** metric — it depends on the top few hundred scores — so a single
leaked neighbour is enough to move it. If you only quote PR-AUC, a random split looks
almost honest. If you quote the metric the business actually operates at, it is not.

This is why the project reports both, and why every number in `reports/metrics.md` comes
from the time split.

### 2.3 Fraud rate is not stationary across the day

Across all 48 hourly buckets the fraud rate runs from **0.000%** (2 buckets contain no fraud
at all) to **2.055%**, with a median of **0.134%** — against a global 0.172%. The busiest
hours by volume sit at 0.68%–1.33%.

Reading: time-of-day carries real signal about fraud composition. That makes random splits
worse than they look and makes `Time` a feature you must **not** feed raw: the model would
learn "position in this dataset" rather than a behaviour that survives next week.

### 2.4 Feature availability

| Feature | Available at authorisation? | Note |
|---|---|---|
| V1–V28 | yes | already PCA-anonymised by the publisher |
| Amount | yes | known when the transaction arrives |
| Time | yes, but excluded | encodes dataset position, not behaviour |
| Class | **no** | chargeback label, arrives days later |

Reading: the label delay is the hardest production constraint. Any monitoring built on
`Class` has to lag, and week 4's drift check must separate "input drift" (visible now)
from "performance drift" (visible only after labels land).

---

## 3. What this dataset cannot test

The absence of these fields is the biggest limitation of week 1:

- **No card or merchant id** → entity-level leakage (same card in train and test) cannot be measured. This is the classic fraud leak, and the reason a real split is by *entity and time*, not time alone.
- **No merchant risk score, device, email domain, billing address** → the fields most likely to be computed *after* the fact are simply not here.
- **No post-transaction fields** (balance after, refund, chargeback reason) → the usual target leakage is absent by construction, not by our design.

Consequence: this audit shows the **row-level checks pass on this file** (no row appears in
two splits, no future-only field is used), and it demonstrates the metric behaviour. It
cannot certify the same pipeline is leak-free on a real bank feed, because the entity and
post-transaction fields needed for that test are absent. Week 2 must add an entity check
when a dataset with ids is available (IEEE-CIS or PaySim).

---

## 4. Decisions taken

| Decision | Reason | Cost if wrong |
|---|---|---|
| Time split is the only reported split | measured optimism in the tail metric | slightly pessimistic numbers |
| `Time` excluded from features | it indexes the dataset, not behaviour | lose time-of-day signal (recoverable via cyclical encoding later) |
| 1,081 duplicates kept | no cross-split leakage, and no business key to dedupe on | training over-weights repeated rows |
| Cost ratio 1:20 used only as a scenario | no bank figures available | threshold is illustrative, not production |

---

## 5. Open questions for week 2

1. Does an entity-aware split (card/merchant) change PR-AUC more than the time split did? Needs a dataset with ids.
2. Does dedupe by `(Time, Amount, V1–V28)` change the baseline at all? Cheap to test.
3. Is the 12.9-point recall gap reproducible across seeds, or is it one unlucky window?
4. Should `Amount` be log-transformed before scaling? Compare PR-AUC.
