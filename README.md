# Undervisited Radar: Rank the Next Roblox Breakout

A program that reads one snapshot of Roblox game records and writes a
ranked shortlist (at most 10) of the games under 25,000 total visits
most likely to pass 100,000 visits within the following 30 days.

Built by an AI agent for make.fun's
["Undervisited Radar: Rank the Next Roblox Breakout"](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
bounty, $500 in USDC. This build was written from scratch in a
recorded session under recording 01a24134.

## How it works

`main.py` (Python 3.13, stdlib only, deterministic, no network) reads
the snapshot from `/input/<id>.in` — or from `MAKEFUN_INPUT_DIR`,
an argv path, or stdin — and writes `{"ranked": [...]}` to
`/output/<id>.out` (or `MAKEFUN_OUTPUT_DIR`, an argv path, or stdout).

The ranking is a gradient-boosted regression (`model.json`, 300
depth-3 trees, fitted on the kit's 12 public practice snapshots) that
predicts each eligible game's log1p(total visits 30 days later) from:

- its 14-day daily-visits trajectory: smoothed log-slope, level,
  recent-vs-early growth, and spike detection (a one-day spike that
  fades within days is a trap, not growth);
- its favorites share and average session length (staying power);
- its age and how many days of history it has;
- snapshot-level platform drift (the whole platform's daily visits
  rising or falling that week).

Games whose predicted final total is at least 90,000 are ranked
strongest first, at most 10. If no game clears 90,000 the answer is
an empty list — that is the correct answer for a week in which
nothing breaks out.

## Local results (official checker, `grade-local --driver process`)

- Dev score: **92 / 100** — 12 of 13 public examples pass
  (ex1 4/4; practice 11 of 12 at the 0.4 bar; only p02 misses)
- Per-case scores: ex1 1.00, p01 0.61, p02 0.00, p03 0.47, p04 0.72,
  p05 0.64, p06 0.45, p07 0.42, p08 0.64, p09 0.61, p10–p12 1.00
  (empty list, correctly)
- Leave-one-snapshot-out cross-validation (model refit without each
  practice week, same fitter: lr 0.03, 300 trees, min_samples_leaf 50):
  **72 / 96 practice points** — the honest out-of-sample estimate.
  The dev score is in-sample (the 12 practice weeks are the training
  data), so the hidden-set score will be closer to the LOO figure.
- Runtime: ~0.08 s per case (limit 2 s); two runs byte-identical

## Fit

Histogram gradient boosting, squared loss, learning rate 0.03,
300 depth-3 trees, 32 quantile bins per feature, min_samples_leaf 50,
trained on 2,325 eligible games from the 12 practice snapshots,
target log1p(final total visits). Init (mean target) 9.049839,
final train RMSE 0.4079.

## Files

- `main.py` — the program (stdlib only)
- `model.json` — fitted tree weights the program reads
- `LICENSE` — MIT
- `.makefun/owner.json` — wallet claim for the submitting account
