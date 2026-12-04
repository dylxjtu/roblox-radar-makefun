# Undervisited Radar — build report

Bounty: `u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`
("Undervisited Radar: Rank the Next Roblox Breakout", $500, 15 paid places,
deadline 2026-12-06T20:00Z). Entry: `main.py` + `model.json` (fitted weights).

## What the simulation turned out to be

The hidden snapshots are simulated; the 12 practice snapshots (3 quiet,
3 normal, 3 viral, 3 zero-breakout) with known outcomes let the mechanics be
measured directly. Findings that drive the model:

- **Week kind is readable from established games.** The median log-linear
  slope of games with ≥25,000 visits ("platform drift") separates the kinds
  cleanly in practice: viral ≈ +0.026/day, normal ≈ 0.000, quiet ≈ −0.010,
  zero-breakout ≈ −0.023. Drift is used both as a feature and as the
  zero-week gate (drift < −0.017 → empty list, with an escape hatch for a
  game projecting >330k final visits at p ≥ 0.5).
- **Breakouts are young.** All 68 practice breakouts were released ≤59 days
  before the snapshot; games aged ≥60 days broke out 0 times in 872 tries.
  Age enters as log-age plus a ≥60 indicator.
- **Steady growth breaks out; spikes and acceleration do not.** Breakout
  rate rises with the 14-day log slope, but games whose last-7-day slope
  exceeds their 14-day slope by ≥0.1 (a recent spike) broke out 0% of the
  time, as did strongly decelerating ones. Robust slopes (Theil–Sen,
  spike-day-excluded, 3-day-median smoothed) therefore beat raw slopes.
- **Level vs requirement matters.** A breakout needs (100,000 − visits)/30
  visits/day sustained. Median breakout last-3-day level was only ~0.20×
  that requirement — they cross by growing, not by already being big — so
  projections under damped exponential growth are the core features.
- **Staying power is real but noisy.** Breakouts have higher favorites
  share (median 0.069 vs 0.046) and longer sessions (17.1 vs 12.9 min).
  This is encoded as a persistence-decayed projection whose decay horizon
  grows with favorites share and session length.
- **Some breakouts are invisible.** ~10 of 68 breakouts were flat at the
  snapshot and rose only afterwards (as the rules warn); no snapshot model
  can rank those first, which caps achievable scores, especially in viral
  weeks.

## Model

Two models on the same 37 features, rank-averaged:

1. **Ridge regression** (λ=1.0) predicting log(1 + 30-day visit increment).
   Regressing the continuous increment uses near-miss information (many
   non-breakouts gain 50–90k visits) that binary labels discard. The
   predicted final visits give a margin log(final/100,000), mapped to a
   probability by a Platt fit on leave-one-snapshot-out margins
   (a=2.04, b=−0.50).
2. **Logistic regression** on the breakout label, same features.

Final ranking is by average of the two models' ranks (ties by id).
Features: three damped-exponential projection logs (damping 0.5/0.72/1.0),
a persistence-decayed projection, flat projection, log(last-3-day level /
required daily rate), log level, robust slopes (spike-excluded, last-5,
Theil–Sen, raw), acceleration, fit R², increase fraction, favorites share,
session minutes and their interactions with slope, log age, age≥60 flag,
spike ratio, last-day ratio, platform drift and slope×drift, log visits,
new-game flag, active-day count, launch level/ramp/first-day/max-day and
new-game quality interactions.

**Pick policy:** empty list when drift < −0.017 (zero week); otherwise the
top games whose Platt probability clears a week-dependent bar — 0.10 viral,
0.15 normal, 0.25 quiet — at most 10, in ensemble rank order. Thresholds
were chosen on leave-one-snapshot-out predictions; an expected-score
pick-count optimizer (Poisson-binomial over predicted probabilities) was
tried and performed slightly worse (0.672 vs 0.691) because the
probabilities are imperfectly calibrated across week kinds.

## Validation

Leave-one-snapshot-out cross-validation (train on 11 snapshots, test on the
held-out one; thresholds fixed):

| snapshot | kind | breakouts | LOOCV score | final-model score |
|---|---|---|---|---|
| p01 | quiet | 2 | 0.39 | 0.39 |
| p02 | quiet | 2 | 0.38 | 0.38 |
| p03 | quiet | 3 | 0.77 | 0.77 |
| p04 | normal | 5 | 0.55 | 0.55 |
| p05 | normal | 4 | 0.56 | 0.56 |
| p06 | normal | 7 | 0.68 | 0.68 |
| p07 | viral | 15 | 0.48 | 0.63 |
| p08 | viral | 14 | 0.87 | 0.93 |
| p09 | viral | 16 | 0.72 | 0.72 |
| p10–p12 | zero | 0 | 1.00 | 1.00 |

LOOCV mean 0.699 (12/12 ≥ 0.2, 10/12 ≥ 0.4, 7/12 ≥ 0.6); final model
trained on all 12 scores 0.716 on the practice set — the small gap says
the model is not badly overfit. The brief's example (ex1) is answered
exactly (`["g114"]`, official checker score 1.0), and spot checks with the
kit's checker reproduce the eval scores (p07 0.6253, p10 1.0).

Baselines on the same 12 snapshots (top-10 picks, no zero-week handling):
rank by last-3-day average visits: mean 0.043; rank by 14-day growth ratio:
mean 0.048. The entry beats both by ~15×.

Determinism: two runs produce byte-identical output (no randomness, no
clock). Runtime 0.05–0.29 s per snapshot locally, well under the 2 s cap.
Output format verified: valid JSON `{"ranked": [...]}`, ≤10 unique eligible
ids; edge cases (zero-visit games, age-1 games, all-ineligible snapshots,
7-day example records) handled without crashing.

## Limitations

- Quiet weeks are the weak spot (LOOCV 0.38–0.39 on p01/p02): with only
  2 breakouts, one missed launch (a 3-day-old game whose first days
  declined before it re-accelerated) caps the score. The 0.6 bar on hidden
  quiet weeks will be hard.
- The drift gate relies on practice separation (zero ≈ −0.023 vs quiet
  ≈ −0.010). A hidden quiet week with drift below −0.017 would be answered
  empty and score 0 on that test; the escape hatch only rescues extreme
  projections. The trade favors the two all-or-nothing zero-week tests.
- Flat-then-rise breakouts are unpredictable from the snapshot by design.
- A gradient-boosted-trees variant was attempted but abandoned: training
  was slow in pure Python and the ensemble already captures most of the
  available signal; the linear models also keep the repo small for the
  size tie-break (whole entry ≈ 6.7 KB compressed).
