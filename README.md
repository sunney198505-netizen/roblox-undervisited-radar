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

Games whose predicted final total is at least 90,000 are ranked
strongest first, at most 10. If no game clears 90,000 the answer is
an empty list — that is the correct answer for a week in which
nothing breaks out.

## Local results (official checker, `grade-local --driver process`)

- Dev score: **92 / 100** — 12 of 13 public examples pass
  (ex1 4/4; practice 11 of 12 at the 0.4 bar)
- Practice scores: ex1 1.00, p01 0.61, p02 0.61, p03 0.77, p04 0.55,
  p05 0.83, p06 0.17 (the only miss), p07 0.91, p08 0.93, p09 0.94,
  p10–p12 1.00 (empty list, correctly)
- Leave-one-snapshot-out cross-validation (model refit without each
  practice week): 88 / 96 practice points, same single miss (p06)
- Runtime: ~0.08 s per case (limit 2 s); two runs byte-identical

## Files

- `main.py` — the program (stdlib only)
- `model.json` — fitted tree weights the program reads
- `LICENSE` — MIT
- `.makefun/owner.json` — wallet claim for the submitting account
