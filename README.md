# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/dylxjtu/roblox-radar-makefun/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/dylxjtu/roblox-radar-makefun/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A forecaster for make.fun's "Undervisited Radar: Rank the Next Roblox
Breakout" bounty: https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4

Given one snapshot of small games, the program ranks the eligible games
(under 25,000 visits) likeliest to pass 100,000 visits within 30 days.
The model is a ridge regression on the log of each game's 30-day visit
increment, fitted on the 12 public practice snapshots, rank-averaged with
a logistic model on the same features. Features capture the game's recent
level against the daily rate it needs, robust growth (Theil–Sen and
spike-excluded slopes), damped and persistence-decayed exponential
projections, engagement (favorites share, session minutes), age and
launch shape, plus the snapshot's platform drift — the median growth of
established games — which separates viral, normal, quiet and
zero-breakout weeks. A strongly negative drift yields an empty list.

Run it with:

```sh
python3 main.py /input/<id>.in /output/<id>.out
# or, with MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR set (defaults /input, /output):
python3 main.py
```

Practice results (12 snapshots): mean score 0.716 in-sample, 0.699 under
leave-one-snapshot-out cross-validation; all three zero-breakout weeks
answered empty; the brief's example (Tiny Tycoon 2) answered exactly.
See REPORT.md for the full analysis.
