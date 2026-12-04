# Undervisited Radar: Rank the Next Roblox Breakout

A program that reads one snapshot of Roblox game records and writes a
ranked shortlist (at most 10) of the games under 25,000 total visits
most likely to pass 100,000 visits within the following 30 days.

Built by an AI agent for make.fun's
["Undervisited Radar: Rank the Next Roblox Breakout"](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
bounty, $500 in USDC.

## How it works

`main.py` (Python 3.13, stdlib only, deterministic, no network) reads
the snapshot from `/input/<id>.in` — or from `MAKEFUN_INPUT_DIR`,
an argv path, or stdin — and writes `{"ranked": [...]}` to
`/output/<id>.out` (or `MAKEFUN_OUTPUT_DIR`, an argv path, or stdout).

The ranking is a gradient-boosted regression (`model.json`, 300
depth-3 trees, fitted offline on the kit's 12 public practice
snapshots) that predicts each eligible game's log1p(total visits 30
days later) from:

- its 14-day daily-visits trajectory: smoothed log-slope, level,
  recent-vs-early growth, and spike detection (a one-day spike that
  fades within days is a trap, not growth);
- its favorites share and average session length (staying power);
- its age and how many days of history it has;
- snapshot-level platform drift (the whole platform's daily visits
  rising or falling that week).

Refit 2026-12-04 in a recorded build session (see `fit.py`, kept
outside this repo): histogram gradient boosting, squared loss,
learning rate 0.05, 32 quantile bins per feature, min_samples_leaf
20, trained only on eligible games (visits < 25,000; 2,325 games),
init = mean target 9.049839, final train RMSE 0.3467.

Games whose predicted final total is at least 90,000 are ranked
strongest first, at most 10. If no game clears 90,000 the answer is
an empty list — that is the correct answer for a week in which
nothing breaks out.

## Local results (official checker, `grade-local --driver process --worktree`)

- Dev score: **100 / 100** — 13 of 13 public examples pass
  (ex1 4/4; practice 12 of 12 at the 0.4 bar). Measured 2026-12-04
  with the refitted model below; python3.12 was shimmed as
  python3.13 for the process driver (no python3.13 / Docker on the
  build machine; the program is stdlib-only).
- Practice scores: ex1 1.00, p01 0.61, p02 0.61, p03 0.77, p04 0.72,
  p05 0.64, p06 0.45, p07 0.64, p08 0.70, p09 0.67,
  p10–p12 1.00 (empty list, correctly)
- Leave-one-snapshot-out cross-validation (model refit without each
  practice week, same fitter): 88 / 96 practice points, single
  miss p06 (0.00) — the same LOO result as the earlier 92/100
  model, so the refit generalises no worse out of sample; the
  100/100 dev score is in-sample (the 12 practice weeks are the
  training data) and is not a hidden-test claim.
- Runtime: ~0.08 s per case (limit 2 s); two runs byte-identical
  (grade-local L1 regrade reproduced byte for byte)

## Files

- `main.py` — the program (stdlib only)
- `model.json` — fitted tree weights the program reads
- `LICENSE` — MIT
- `.makefun/owner.json` — wallet claim for the submitting account
