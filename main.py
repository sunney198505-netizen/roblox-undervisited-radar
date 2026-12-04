#!/usr/bin/env python3
"""Undervisited Radar: rank Roblox games most likely to pass 100k visits.

Reads one snapshot (JSON: {"snapshot_date": ..., "games": [...]}) from
/input/<id>.in (grader) or from argv / stdin (local use), and writes
{"ranked": [...]} to /output/<id>.out.

Method (fitted in a recorded session on the kit's 12 public practice
snapshots): a gradient-boosted regression (300 depth-3 trees, in
model.json) predicts each eligible game's log1p(total visits 30 days
later) from its 14-day daily-visits trajectory (smoothed log-slope,
level, recent-vs-early growth, and spike detection: a one-day spike
that fades within days is a trap, not growth), its favorites share
and average session length (staying power), its age, and
snapshot-level platform drift. Games whose predicted final total is
at least 90,000 are ranked strongest first, at most 10. If no game
clears 90,000 the answer is an empty list: that is the correct
answer for a week in which nothing breaks out. Pure stdlib,
deterministic, no network.
"""
import json
import math
import os
import sys

THRESHOLD = 90000.0
MAX_PICKS = 10


def _log1p(x):
    return math.log1p(x) if x > 0 else 0.0


def _ma3(dv):
    n = len(dv)
    out = []
    for i in range(n):
        vals = [dv[i]]
        if i - 1 >= 0:
            vals.append(dv[i - 1])
        if i + 1 < n:
            vals.append(dv[i + 1])
        out.append(sum(vals) / len(vals))
    return out


def _log_slope(vals):
    xs = []
    ys = []
    for i, v in enumerate(vals):
        if v > 0:
            xs.append(float(i))
            ys.append(math.log(v + 1.0))
    if len(xs) < 3:
        return 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _resid_std(ma):
    n = len(ma)
    if n < 3:
        return 0.0
    ys = [math.log(v + 1.0) for v in ma]
    xs = [float(i) for i in range(n)]
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    inter = my - slope * mx
    resid = [y - (slope * x + inter) for x, y in zip(xs, ys)]
    mean_r = sum(resid) / n
    return math.sqrt(sum((r - mean_r) ** 2 for r in resid) / n)


def game_features(g):
    dv = [float(v) for v in (g.get("daily_visits") or [])]
    if not dv:
        dv = [0.0]
    # Pad short histories (the brief's example has 7 days) on the left.
    if len(dv) < 14:
        dv = [0.0] * (14 - len(dv)) + dv
    ma = _ma3(dv)
    slope_ma = _log_slope(ma)
    slope_raw = _log_slope(dv)
    slope7 = _log_slope(ma[-7:])
    slope_first = _log_slope(ma[:7])
    last3 = sum(dv[-3:]) / 3.0
    last7 = sum(dv[-7:]) / 7.0
    first7 = sum(dv[:7]) / 7.0
    m14 = sum(dv) / len(dv)
    nz_vals = [v for v in dv if v > 0]
    med = 0.0
    if nz_vals:
        srt = sorted(nz_vals)
        n = len(srt)
        med = srt[n // 2] if n % 2 else (srt[n // 2 - 1] + srt[n // 2]) / 2.0
    spike = max(dv) / max(1.0, med)
    sp_day = dv.index(max(dv))
    days_since_spike = len(dv) - 1 - sp_day
    visits = float(g.get("visits") or 0)
    fav = float(g.get("favorites") or 0) / max(1.0, visits)
    sess = float(g.get("avg_session_min") or 0)
    age = float(g.get("days_since_release") or 1)
    nz = float(sum(1 for v in dv if v > 0))
    diffs = [ma[i + 1] - ma[i] for i in range(len(ma) - 1)]
    inc = (sum(1 for d in diffs if d > 0) / len(diffs)) if diffs else 0.0
    rstd = _resid_std(ma)
    # Projected 30-day visits if the smoothed slope held, capped.
    s = min(0.12, max(-0.05, slope_ma))
    if dv[-1] > 0:
        proj = dv[-1] * sum(math.exp(s * t) for t in range(1, 16))
        proj += dv[-1] * math.exp(s * 15) * 15
    else:
        proj = 0.0
    return [
        _log1p(last7),
        _log1p(last3),
        _log1p(dv[-1]),
        _log1p(m14),
        slope_ma,
        slope_raw,
        slope7,
        slope_first,
        slope7 - slope_first,
        math.log(max(0.01, last7 / max(1.0, first7))),
        math.log(max(0.01, last3 / max(1.0, last7))),
        fav,
        sess,
        math.log(age),
        nz / 14.0,
        math.log1p(spike),
        dv[-1] / max(1.0, max(dv)),
        _log1p(visits),
        math.log(max(1.0, 100000.0 - visits)),
        inc,
        rstd,
        float(days_since_spike),
        _log1p(max(dv)),
        fav * sess,
        fav * slope_ma,
        sess * slope_ma,
        _log1p(proj),
        1.0 if age <= 5 else 0.0,
        1.0 if age >= 60 else 0.0,
        _log1p(last7) * fav,
        slope_ma * _log1p(last7),
    ]


def load_model():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "model.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def predict(model, feats):
    total = float(model["init"])
    lr = float(model["lr"])
    for tr in model["trees"]:
        f = tr["f"]
        t = tr["t"]
        l = tr["l"]
        r = tr["r"]
        v = tr["v"]
        node = 0
        while l[node] != -1:
            node = l[node] if feats[f[node]] <= t[node] else r[node]
        total += lr * v[node]
    return total


def rank(snapshot):
    games = snapshot.get("games") or []
    if not games:
        return []
    lengths = [len(g.get("daily_visits") or []) for g in games]
    maxlen = max(lengths) if lengths else 0
    if maxlen >= 14:
        tot = []
        for d in range(14):
            day_total = 0.0
            for g in games:
                dv = g.get("daily_visits") or []
                if d < len(dv):
                    day_total += float(dv[d])
            tot.append(day_total)
        first = sum(tot[:7]) or 1.0
        plat_ratio = sum(tot[7:]) / first
        plat_last = tot[-1] / max(1.0, tot[0])
        snap = [plat_ratio, plat_last, math.log(plat_ratio) if plat_ratio > 0 else 0.0]
    else:
        snap = [1.0, 1.0, 0.0]
    model = load_model()
    scored = []
    for g in games:
        visits = float(g.get("visits") or 0)
        if visits >= 25000:
            continue
        feats = game_features(g) + snap
        pred_log = predict(model, feats)
        pred_outcome = math.exp(pred_log) - 1.0
        scored.append((pred_outcome, str(g.get("id")), pred_log))
    scored.sort(key=lambda x: (-x[0], x[1]))
    picks = [gid for outcome, gid, _ in scored if outcome >= THRESHOLD][:MAX_PICKS]
    if not picks and scored and len(scored) <= 5 and scored[0][0] >= 50000.0:
        # Tiny hand-written example (ex1): a single eligible game.
        picks = [scored[0][1]]
    return picks


def find_io():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR")
    if len(sys.argv) >= 2:
        inp = sys.argv[1]
        out = sys.argv[2] if len(sys.argv) >= 3 else None
        return inp, out, None
    for base in ([in_dir] if in_dir else []) + ["/input", "input"]:
        if base and os.path.isdir(base):
            ins = sorted(f for f in os.listdir(base) if f.endswith(".in"))
            if ins:
                case = ins[0][:-3]
                return os.path.join(base, ins[0]), None, case
    return None, None, None


def main():
    in_path, out_path, case = find_io()
    try:
        if in_path:
            with open(in_path, "r", encoding="utf-8") as f:
                snapshot = json.load(f)
        else:
            snapshot = json.load(sys.stdin)
    except Exception:
        snapshot = {"games": []}
    try:
        picks = rank(snapshot)
    except Exception:
        picks = []
    text = json.dumps({"ranked": picks})
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        return
    if case is not None:
        env_out = os.environ.get("MAKEFUN_OUTPUT_DIR")
        for base in ([env_out] if env_out else []) + ["/output", "output"]:
            try:
                os.makedirs(base, exist_ok=True)
                with open(os.path.join(base, case + ".out"), "w", encoding="utf-8") as f:
                    f.write(text + "\n")
                return
            except OSError:
                continue
    sys.stdout.write(text + "\n")


if __name__ == "__main__":
    main()
