# Undervisited Radar — build report

Bounty: `u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`
("Undervisited Radar: Rank the Next Roblox Breakout", $500, 15 paid places,
deadline 2026-12-06T20:00Z). Entry: `main.py` + `model.json` (fitted trees).

This entry was rebuilt and improved under a live make.fun recording
(started 2026-12-04 19:04 CST) from an earlier ridge+logistic version
(practice mean 0.716, LOOCV 0.699). Everything below was measured in the
recorded session.

## What the simulation turned out to be

The hidden snapshots are simulated; the 12 practice snapshots (3 quiet,
3 normal, 3 viral, 3 zero-breakout; 2,325 eligible games, 68 breakouts)
with full outcomes let the mechanics be measured directly:

- **Week kind is readable from established games.** The median log-linear
  slope of games with ≥25,000 visits ("platform drift") separates the kinds:
  viral ≈ +0.026/day, normal ≈ 0.000, quiet ≈ −0.010, zero-breakout
  ≈ −0.023. Drift drives the zero-week gate (drift < −0.017 → empty list,
  with an escape hatch for a game projecting far past the bar) and the
  per-kind probability bar.
- **Breakouts are young — hard cutoff at 60 days.** All 68 practice
  breakouts were released ≤59 days before the snapshot; games aged ≥60 days
  broke out 0 times in 872 tries. Age ≥60 games are excluded from picks.
  The 30–44 day bucket has the highest breakout rate (6.8%).
- **Level is non-monotone.** Breakout rate by last-3-day level peaks at
  600–1,500 visits/day (13–15%) and is 0/67 above 1,500/day — very hot
  games are spikes that stall. Slope is non-monotone too: a dip at
  +0.03..0.06/day (0.5%), then 15% at +0.16..0.22 and 33% above +0.22.
- **Steady small-base growers are the quiet-week prize.** Games aged ≥25
  days with <6,000 visits and slope >0.08/day broke out at 8.5% vs 0.3%
  for slower peers (28×) — exponential growth from a small base crosses
  100k by compounding, which level-only rankings miss.
- **Strong launches matter.** Games aged ≤3 days with a 600–2,000/day
  launch level broke out ~14% of the time.
- **Staying power is real but noisy.** Breakouts have higher favorites
  share (median 0.069 vs 0.046) and longer sessions (17.1 vs 12.9 min),
  encoded as persistence-decayed projections whose decay horizon grows
  with engagement.
- **Some breakouts are invisible.** ~10 of 68 breakouts were flat at the
  snapshot and rose only afterwards; no snapshot model can rank those
  first, which caps achievable scores, especially in viral weeks.

## Model

A gradient-boosted regression ensemble (5 seeds × 200 depth-3 trees,
histogram splits, subsample 0.8) predicts log(1 + 30-day visit increment)
from 82 features; the predicted final visits give a margin
log(final/100,000), mapped to a probability by a Platt fit on
leave-one-snapshot-out margins (a=2.14, b=−0.47). Features: the v1 set
(damped/persistence projections, robust slopes, engagement, age, launch
shape, drift) plus crossing-time and projected-level features, monotone-
run and steady-grower indicators, launch-quality interactions, drift
distribution features (quartiles, positive fraction), nonlinear transforms
(level band/hinges, slope hinges, capped favorites), an empirical-Bayes
shrunk exponential fit (recency-weighted slope shrunk toward drift by fit
precision, with persistence projections), and within-snapshot relative
features (percentiles and gaps to the 5th-best game). Inference is pure
stdlib (bisect binning + tree traversal); weights ship in `model.json`
(211 KB). Feature parity between the training pipeline and `main.py` was
verified exactly (190,650 values, max diff 0).

**Pick policy:** rank by probability; exclude age ≥60; empty list when
drift < −0.017 (zero week) unless a game has margin > 1.2 and p ≥ 0.5;
otherwise the top games clearing a week-kind bar — 0.08 viral, 0.12
normal, 0.18 quiet, 0.30 in the borderline drift zone (−0.017..−0.013) —
at most 10, and always at least the two likeliest games in a non-zero
week (an empty answer scores 0 whenever any breakout exists; the min-2
rule removes threshold cliffs at zero LOOCV cost).

## Validation

Leave-one-snapshot-out cross-validation (train on 11, test on the held-out
snapshot; final policy):

| snapshot | kind | breakouts | v1 LOOCV | v2 LOOCV |
|---|---|---|---|---|
| p01 | quiet | 2 | 0.39 | 0.47 |
| p02 | quiet | 2 | 0.38 | 0.53 |
| p03 | quiet | 3 | 0.77 | 0.77 |
| p04 | normal | 5 | 0.55 | 0.49 |
| p05 | normal | 4 | 0.56 | 0.64 |
| p06 | normal | 7 | 0.68 | 0.57 |
| p07 | viral | 15 | 0.48 | 0.71 |
| p08 | viral | 14 | 0.87 | 0.87 |
| p09 | viral | 16 | 0.72 | 0.70 |
| p10–p12 | zero | 0 | 1.00 | 1.00 |

v2 LOOCV mean **0.728** (12/12 ≥ 0.2, 12/12 ≥ 0.4, 8/12 ≥ 0.6) vs v1
0.699 (12/10/7 in the same harness 0.705). Ranking AUC (non-zero weeks)
0.905 vs 0.902. The final model trained on all 12 snapshots scores 0.741
on the practice set (12/12 ≥ 0.2, 11/12 ≥ 0.4, 9/12 ≥ 0.6) and passes
12/13 dev cases under the house scorer (92/100 points; v1: 11/13, 84) —
the one failing case is p02 (0.31 < its 0.4 bar), a quiet week where the
in-sample probabilities run hot and dilute the two hits; under LOOCV
probabilities p02 scores 0.53, and hidden weeks behave like LOOCV.
The brief's example is answered exactly (`["g114"]`).

What did not help (all measured by LOOCV): adding the extra features to
the linear models (0.705 → 0.65–0.68, overfit), logistic GBM (0.637),
expected-score pick policies (0.708 vs 0.728 for bars+min-2), training
the increment model on established games too (0.719), per-kind Platt
(not needed once bars are per-kind).

Baselines on the same 12 snapshots: rank by last-3-day average visits:
mean 0.043; rank by 14-day growth ratio: mean 0.048. The entry beats
both by ~15×.

Determinism: two runs produce byte-identical output (no randomness, no
clock). Runtime 0.2–0.7 s per snapshot locally (2 s cap), including
interpreter start. Edge cases verified: empty snapshot, all-established,
zero-visit and age-0/1 games, 7-day example records, 400-game snapshots,
env-var input/output mode.

## Limitations

- Quiet weeks remain the weak spot: with 2–3 breakouts, one missed
  launch caps the score, and the 0.6 bar on hidden quiet weeks will be
  hard. p01's second breakout was a 3-day-old game whose launch declined
  before it re-accelerated — ranked 39th by v1, still missed by v2.
- The drift gate relies on practice separation (zero ≈ −0.023 vs quiet
  ≈ −0.010). A hidden quiet week with drift below −0.017 would be
  answered near-empty; the borderline bar (0.30) and escape hatch only
  partly cover that. The trade favors the all-or-nothing zero-week tests.
- Flat-then-rise breakouts are unpredictable from the snapshot by design.
- LOOCV differences among the top model variants (0.705–0.728) are within
  one-snapshot noise; the seed ensemble was chosen for variance
  reduction on hidden draws, not for its LOOCV margin alone.
