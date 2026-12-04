# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/dylxjtu/roblox-radar-makefun/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/dylxjtu/roblox-radar-makefun/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A forecaster for make.fun's "Undervisited Radar: Rank the Next Roblox
Breakout" bounty: https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4

Given one snapshot of small games, the program ranks the eligible games
(under 25,000 visits) likeliest to pass 100,000 visits within 30 days.
The model is a gradient-boosted regression ensemble (5 seeds × 200
depth-3 trees) predicting each game's log 30-day visit increment,
trained on the 12 public practice snapshots. Features capture the game's
recent level against the daily rate it needs, robust growth (Theil–Sen
and spike-excluded slopes), damped and persistence-decayed exponential
projections, an empirical-Bayes shrunk exponential fit, engagement
(favorites share, session minutes), age and launch shape, the game's
standing within the snapshot, and the snapshot's platform drift — the
median growth of established games — which separates viral, normal,
quiet and zero-breakout weeks. Games aged 60+ days never broke out in
practice and are excluded; a strongly negative drift yields an empty
list.

Run it with:

```sh
python3 main.py /input/<id>.in /output/<id>.out
# or, with MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR set (defaults /input, /output):
python3 main.py
```

Practice results (12 snapshots): mean score 0.741 in-sample, 0.728 under
leave-one-snapshot-out cross-validation (12/12 snapshots ≥ 0.4); all
three zero-breakout weeks answered empty; the brief's example (Tiny
Tycoon 2) answered exactly. See REPORT.md for the full analysis.
