"""Undervisited Radar: rank eligible games by breakout likelihood.

Reads snapshot JSON files ({"snapshot_date", "games": [...]}) and writes
{"ranked": [game ids]} with at most 10 picks, likeliest breakout first.

Model: two linear models fitted offline on the 12 public practice
snapshots (weights hardcoded below).
  - Ridge regression on log1p(visits in the 30 days after the snapshot),
    turned into P(final visits >= 100000) with a lognormal residual.
  - Logistic regression on the breakout indicator.
Games are ranked by the sum of three within-snapshot percentile ranks:
predicted final visits and the two breakout probabilities. The number of
picks depends on the week kind, read from the platform drift: the median
last-half/first-half daily-visits ratio of established games (>= 25000
visits). Drift below 0.89 means a week where nothing breaks out, answered
with an empty list. Quiet weeks name 2 picks, extended to 3 or 4 when the
next candidates' breakout probability is high; normal weeks name 7 and
viral weeks 10.

Usage:
  python3 main.py <input.in> <output.out>   # single case (local testing)
  python3 main.py                            # every *.in in the input dir
Input dir:  $MAKEFUN_INPUT_DIR  or /input
Output dir: $MAKEFUN_OUTPUT_DIR or /output
"""

import json
import math
import os
import statistics
import sys

# Ridge weights (bias first) for log1p(future 30-day visits).
RIDGE_W = [6.88635, -0.020383, 0.393733, -0.381631, 0.012471, -0.236374,
           -0.268555, 0.440489, -0.676862, 0.012471, -0.167837, -0.039702,
           0.020762, -0.005481, -0.107851, 0.001659, 0.313631, 0.112788,
           0.303019, -0.007846, -0.386249, -0.168846, 0.289529, -0.4583,
           0.741721, 0.08855, -0.002603, 0.023625, -0.342547, -0.118874,
           -0.092604, -0.080878, 0.01235, -0.293026, 0.175118, 0.238947,
           0.37982, -0.053112, -0.045261, 0.071673, 0.023805, 0.013162,
           0.485766, -0.007262, 0.341883, 0.265139, -0.053267, 0.207914,
           0.207532, 0.262313]
SIGMA = 0.608256  # residual std of the ridge fit, in log space

# Logistic weights on standardized features (bias first), with the
# standardization means/scales from the training snapshots.
LOGIT_W = [-7.092846, 0.144847, 0.353101, -0.00427, 0.401056, -0.233307,
           -0.736806, 0.200618, -0.323493, 0.401056, -0.178116, -0.215851,
           0.110993, -0.004175, -0.473901, 0.189871, 0.243686, -0.834443,
           0.68272, 0.393454, -0.193345, 0.083302, 0.946642, -0.440743,
           0.751737, -0.080319, -0.338529, -0.141536, -0.368715, -0.087669,
           -0.061309, 0.338488, -0.34964, -0.218441, 0.092062, 0.288646,
           0.22102, 0.294454, -0.791972, 0.002758, 0.060278, 0.339371,
           0.872494, 0.069176, 0.151192, 0.031001, 0.551174, -0.294225,
           0.832039, 0.522264]
LOGIT_MU = [0.0, 8.060291, 4.712229, 4.624823, 0.016294, 0.015594,
            0.012778, 0.006232, 0.009362, 0.016294, 1.081104, 0.601462,
            0.052467, 13.89871, 3.651685, 2.068387, 0.447677, 1.008189,
            0.848231, 0.063008, 0.473953, 8.84379, 8.635172, 3.42047,
            1.005453, 0.019647, 0.00101, 0.27268, 0.016114, 0.267957,
            0.488602, 0.126007, 0.867821, 2.46681, 4.727092, 4.549704,
            0.177812, 0.015128, 1.495418, -0.00146, 0.014049, 3.596602,
            -0.531269, 5.462796, 0.165161, 0.497152, 0.496833, 0.497419,
            0.497405, 0.495495]
LOGIT_SD = [1.0, 1.31499, 1.546112, 1.50224, 0.101134, 0.152121, 0.229133,
            0.080619, 0.159708, 0.101134, 1.931331, 1.713925, 0.029847,
            7.748136, 1.480906, 4.02776, 0.224214, 0.386707, 0.834695,
            0.558437, 0.528077, 3.500664, 2.682714, 1.485856, 0.138133,
            0.155491, 0.009102, 2.524751, 0.149664, 0.442895, 0.49987,
            0.919269, 0.8429, 0.510765, 1.512829, 1.554526, 0.933716,
            0.139216, 2.541854, 0.081711, 0.028172, 7.171108, 0.51621,
            4.712191, 0.371326, 0.288662, 0.289262, 0.288671, 0.288679,
            0.289055]

ELIGIBLE_MAX = 25000
BREAKOUT_MIN = 100000


def num(value, default=0.0):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def daily_of(game):
    daily = game.get("daily_visits")
    d = [num(v) for v in daily] if isinstance(daily, list) else []
    return d if d else [0.0]


def log_slope(vals):
    """Least-squares slope/intercept of log(value) over index, nonzero only."""
    pts = [(i, math.log(v)) for i, v in enumerate(vals) if v > 0]
    if len(pts) < 2:
        return 0.0, 0.0
    mx = sum(p[0] for p in pts) / len(pts)
    my = sum(p[1] for p in pts) / len(pts)
    den = sum((p[0] - mx) ** 2 for p in pts)
    slope = sum((p[0] - mx) * (p[1] - my) for p in pts) / den if den else 0.0
    return slope, my - slope * mx


def game_features(game, drift):
    d = daily_of(game)
    n = len(d)
    half = n // 2
    first, last = d[:half], d[half:]
    s_first, s_last = sum(first), sum(last)
    last3 = sum(d[-3:]) / 3.0
    prev3 = sum(d[-6:-3]) / 3.0 if n >= 6 else last3
    last7m = s_last / max(1, len(last))
    slope_all, icept = log_slope(d)
    slope_rec, _ = log_slope(d[-7:])
    slope_rec4, _ = log_slope(d[-4:])
    slope_early, _ = log_slope(d[:7])
    act = [v for v in d if v > 0]
    nz = len(act)
    slope_act, _ = log_slope(act)
    pairs = [(d[i], d[i + 1]) for i in range(max(0, n - 7), n - 1) if d[i] > 0]
    cons = sum(1 for a, b in pairs if b > a) / len(pairs) if pairs else 0.0
    spike = max(d) / (last3 + 1.0)
    last_spike = d[-1] / ((sum(d[-4:-1]) / 3.0) + 1.0) if n >= 4 else 1.0
    trend_last = math.exp(icept + slope_all * (n - 1)) if slope_all else sum(d) / n
    lvl_ratio = (d[-1] + 1.0) / (trend_last + 1.0)
    cv = (statistics.pstdev(last) / last7m) if last7m > 0 and len(last) > 1 else 0.0
    level = max(last3, 1.0)
    r = max(-0.3, min(0.45, slope_rec))
    proj = sum(level * math.exp(r * t) for t in range(1, 31))
    r2 = max(-0.3, min(0.45, slope_all))
    proj2 = sum(level * math.exp(r2 * t) for t in range(1, 31))
    visits = num(game.get("visits"))
    fav = num(game.get("favorites")) / max(1.0, visits)
    sess = num(game.get("avg_session_min"))
    age = num(game.get("days_since_release"), 30.0)
    plat = math.log(max(0.5, drift)) / 7.0
    is_new = 1.0 if age <= 14 else 0.0
    peak_idx = max(range(n), key=lambda i: d[i])
    return {
        "log_visits": math.log1p(visits),
        "log_last3": math.log1p(last3),
        "log_last7m": math.log1p(last7m),
        "slope_all": slope_all,
        "slope_rec": slope_rec,
        "slope_rec4": slope_rec4,
        "slope_early": slope_early,
        "slope_acc": slope_rec - slope_early,
        "slope_act": slope_act,
        "log_ratio7": math.log((s_last + 7.0) / (s_first + 7.0)),
        "log_ratio3": math.log((last3 + 1.0) / (prev3 + 1.0)),
        "fav": fav,
        "sess": sess,
        "log_age": math.log1p(max(0.0, age)),
        "zeros": float(n - nz),
        "cons": cons,
        "log_spike": math.log1p(spike),
        "log_lastspike": math.log1p(last_spike),
        "log_lvl": math.log(max(0.05, min(20.0, lvl_ratio))),
        "cv": cv,
        "log_proj": math.log1p(proj),
        "log_proj2": math.log1p(proj2),
        "log_needratio": math.log1p((BREAKOUT_MIN - visits) / 30.0 / (last3 + 1.0)),
        "drift": drift,
        "slope_rec_x_drift": slope_rec * drift,
        "fav_x_slope": fav * slope_rec,
        "sess_x_slope": sess * slope_rec,
        "slope_excess": slope_rec - plat,
        "is_new": is_new,
        "is_young": 1.0 if age <= 30 else 0.0,
        "slope_x_last3": slope_rec * math.log1p(last3),
        "fav_x_sess": fav * sess,
        "log_active": math.log1p(nz),
        "log_actmean": math.log1p(sum(act) / nz) if nz else 0.0,
        "log_firstact": math.log1p(act[0]) if act else 0.0,
        "log_last_first": math.log((act[-1] + 1.0) / (act[0] + 1.0)) if act else 0.0,
        "slope_rec_w": slope_rec * min(1.0, nz / 7.0),
        "new_x_last3": is_new * math.log1p(last3),
        "new_x_slope": is_new * slope_rec,
        "new_x_fav": is_new * fav,
        "new_x_sess": is_new * sess,
        "log_decline_peak": math.log((last3 + 1.0) / (max(d) + 1.0)),
        "days_since_peak": float(n - 1 - peak_idx),
        "age_le7": 1.0 if age <= 7 else 0.0,
    }


FEATURE_ORDER = ["log_visits", "log_last3", "log_last7m", "slope_all",
                 "slope_rec", "slope_rec4", "slope_early", "slope_acc",
                 "slope_act", "log_ratio7", "log_ratio3", "fav", "sess",
                 "log_age", "zeros", "cons", "log_spike", "log_lastspike",
                 "log_lvl", "cv", "log_proj", "log_proj2", "log_needratio",
                 "drift", "slope_rec_x_drift", "fav_x_slope", "sess_x_slope",
                 "slope_excess", "is_new", "is_young", "slope_x_last3",
                 "fav_x_sess", "log_active", "log_actmean", "log_firstact",
                 "log_last_first", "slope_rec_w", "new_x_last3",
                 "new_x_slope", "new_x_fav", "new_x_sess",
                 "log_decline_peak", "days_since_peak", "age_le7"]
PCT_KEYS = ["slope_rec", "log_last3", "log_proj", "fav", "sess"]


def platform_drift(games):
    """Median last-half/first-half daily ratio over established games."""
    ratios = []
    for g in games:
        if num(g.get("visits"), ELIGIBLE_MAX) >= ELIGIBLE_MAX:
            d = daily_of(g)
            if len(d) >= 2:
                h = len(d) // 2
                a, b = sum(d[:h]), sum(d[h:])
                if a > 0:
                    ratios.append(b / a)
    return statistics.median(ratios) if ratios else 1.0


def predict(snapshot):
    games = snapshot.get("games") if isinstance(snapshot, dict) else None
    if not isinstance(games, list):
        return []
    games = [g for g in games if isinstance(g, dict)]
    drift = platform_drift(games)
    if drift < 0.89:
        return []  # a week where nothing breaks out
    eligible = []
    for g in games:
        gid = g.get("id")
        if isinstance(gid, str) and num(g.get("visits"), ELIGIBLE_MAX) < ELIGIBLE_MAX:
            eligible.append(g)
    if not eligible:
        return []
    feats = [game_features(g, drift) for g in eligible]
    for key in PCT_KEYS:
        vals = sorted(f[key] for f in feats)
        for f in feats:
            f["pct_" + key] = sum(1 for v in vals if v < f[key]) / max(1, len(vals))
    order = FEATURE_ORDER + ["pct_" + k for k in PCT_KEYS]
    scored = []
    for idx, (g, f) in enumerate(zip(eligible, feats)):
        x = [1.0] + [f[k] for k in order]
        yhat = sum(a * b for a, b in zip(RIDGE_W, x))
        visits = num(g.get("visits"))
        pred_final = visits + math.exp(yhat) - 1.0
        need_log = math.log(max(1.0, BREAKOUT_MIN - visits))
        z = (yhat - need_log) / max(0.3, SIGMA)
        p_reg = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
        zl = sum(w * ((v - m) / s) for w, v, m, s in zip(LOGIT_W, x, LOGIT_MU, LOGIT_SD))
        p_log = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, zl))))
        scored.append((g["id"], pred_final, p_reg, p_log, idx))
    # Rank by sum of within-snapshot percentile ranks of the three signals.
    pct = {}
    for pos in (1, 2, 3):
        ranked = sorted(scored, key=lambda t: t[pos])
        for r, t in enumerate(ranked):
            pct[t[4]] = pct.get(t[4], 0.0) + r / max(1, len(scored) - 1)
    scored.sort(key=lambda t: (-pct[t[4]], t[4]))
    if drift < 0.99:
        # Quiet week (2-4 breakouts): 2 picks, more only when the next
        # candidates look likely enough to be worth the longer list.
        k = 2
        pavg = [0.5 * (t[2] + t[3]) for t in scored]
        if len(pavg) > 2 and pavg[2] >= 0.20:
            k = 3
        if len(pavg) > 3 and pavg[3] >= 0.30:
            k = 4
    elif drift < 1.10:
        k = 7   # normal week: 4-8 breakouts
    else:
        k = 10  # viral week: 11-18 breakouts
    return [t[0] for t in scored[:k]]


def run_case(in_path, out_path):
    try:
        with open(in_path, encoding="utf-8-sig") as fh:
            snapshot = json.load(fh)
        picks = predict(snapshot)
    except Exception:
        picks = []
    try:
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": picks}, separators=(",", ":")) + "\n")
    except Exception:
        pass


def main(argv):
    if len(argv) >= 3:
        run_case(argv[1], argv[2])
        return 0
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    except OSError:
        return 0
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError:
        pass
    for name in names:
        run_case(os.path.join(in_dir, name),
                 os.path.join(out_dir, name[:-3] + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
