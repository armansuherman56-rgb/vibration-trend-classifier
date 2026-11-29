"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} per .in file in
MAKEFUN_INPUT_DIR (default /input) and writes {"label": ..., "onset_time": ...}
per matching .out file in MAKEFUN_OUTPUT_DIR (default /output).

Method (all in log10 amplitude, where multiplicative changes are additive):
split off the low inactive floor, drop isolated glitches, bin the clean
series in time, then scan change points with a two-segment fit and classify
the post-onset shape from robust time-window medians. Rules A/B/C for
insufficient_data are applied exactly as briefed, before any shape test.
"""
import bisect
import json
import math
import os
from statistics import median

LABELS = ("sustained_rise", "step_stable", "spike_recovery", "no_change",
          "insufficient_data")


def med(xs):
    return median(xs) if xs else 0.0


def mad_sigma(xs):
    """Robust sigma of a list, 0 when degenerate."""
    if len(xs) < 2:
        return 0.0
    m = med(xs)
    return 1.4826 * med([abs(x - m) for x in xs])


def detect_floor(t, y):
    """Return a boolean mask: True where a reading is an inactive floor read.

    The floor is the lowest dense mode of the log values, well below the
    series' main level. A low mode is accepted as floor only when its
    readings are interleaved with higher readings, sit in an interior
    inactive block, or leave under 14 days of higher readings (a genuine
    low baseline instead occupies one end block with plenty of higher
    readings after it, i.e. a step or a rise).
    """
    n = len(y)
    act = [True] * n
    if n < 10:
        return act
    lo, hi = min(y), max(y)
    if hi - lo < 0.6:
        return act
    w = 0.15
    nb = int((hi - lo) / w) + 1
    cnt = [0] * nb
    for v in y:
        cnt[min(nb - 1, int((v - lo) / w))] += 1
    need = max(5, min(12, int(0.02 * n)))
    bi = None
    for i, c in enumerate(cnt):
        if c >= need:
            bi = i
            break
    if bi is None:
        return act
    centre = lo + (bi + 0.5) * w
    # The main mass is the densest bin strictly above the low mode (the
    # low mode itself may hold the majority, as when most readings are
    # inactive).
    main = None
    for i in range(bi + 2, nb):
        if cnt[i] >= need and (main is None or cnt[i] > cnt[main]):
            main = i
    if main is None:
        return act
    # A valley between the low mode and the main mass: the low readings
    # form their own mode, not the tail of one wide distribution.
    valley = min(cnt[bi + 1:main]) < 0.5 * cnt[bi]
    if not valley:
        return act
    # And the low mode sits far below the main mass.
    main_c = lo + (main + 0.5) * w
    if main_c - centre < 0.5:
        return act
    thr = lo + (bi + 1) * w + 0.30
    low = [i for i in range(n) if y[i] < thr]
    if len(low) < 5:
        return act
    hi_t = [t[i] for i in range(n) if y[i] >= thr]
    if not hi_t:
        return act
    hs = sorted(hi_t)
    # A high reading counts as a neighbour only if another high reading
    # is near it too: lone outliers must not make a low baseline look
    # interleaved with a higher regime.
    sup = [hs[i] for i in range(len(hs))
           if (i > 0 and hs[i] - hs[i - 1] <= 4.0)
           or (i + 1 < len(hs) and hs[i + 1] - hs[i] <= 4.0)]
    ref = sup if sup else hs
    near = 0
    for i in low:
        j = bisect.bisect_left(ref, t[i])
        if (j < len(ref) and ref[j] - t[i] <= 4.0) or \
                (j > 0 and t[i] - ref[j - 1] <= 4.0):
            near += 1
    inter = near >= max(2, 0.3 * len(low))
    tlo = [t[i] for i in low]
    interior = min(hi_t) < min(tlo) and max(hi_t) > max(tlo)
    if inter or interior or (max(hi_t) - min(hi_t)) < 14.0:
        for i in low:
            act[i] = False
    return act


def detect_glitches(t, y, sig):
    """Isolated readings both neighbours disagree with. Returns keep mask."""
    n = len(y)
    keep = [True] * n
    if n < 5:
        return keep
    thr = max(0.45, 6.0 * sig)
    for i in range(n):
        left = y[max(0, i - 4):i]
        right = y[i + 1:i + 5]
        if left and right:
            lm, rm = med(left), med(right)
            if abs(lm - rm) > 0.30:
                continue  # a real level change, not a glitch
            if abs(y[i] - lm) > thr and abs(y[i] - rm) > thr:
                keep[i] = False
        elif left:
            if abs(y[i] - med(left)) > max(0.6, 8.0 * sig):
                keep[i] = False
        elif right:
            if abs(y[i] - med(right)) > max(0.6, 8.0 * sig):
                keep[i] = False
    return keep


def noise_sigma(y):
    """Robust noise scale from successive differences, jumps excluded."""
    d = [y[i + 1] - y[i] for i in range(len(y) - 1)]
    d = [x for x in d if abs(x) < 0.5]
    if len(d) < 4:
        return 0.03
    s = mad_sigma(d) / math.sqrt(2.0)
    return min(0.30, max(0.005, s))


def prefix_sums(xs):
    s1, s2 = [0.0], [0.0]
    for x in xs:
        s1.append(s1[-1] + x)
        s2.append(s2[-1] + x * x)
    return s1, s2


def sse(s1, s2, a, b):
    """Sum of squared errors of xs[a:b] about its own mean."""
    m = b - a
    if m <= 0:
        return 0.0
    tot = s1[b] - s1[a]
    return (s2[b] - s2[a]) - tot * tot / m


def bin_series(tk, yk, max_bins=1200):
    """Median per time bin; keeps the series short for dense inputs."""
    span = tk[-1] - tk[0]
    bw = max(0.25, span / max_bins)
    tb, yb = [], []
    i, n = 0, len(tk)
    while i < n:
        j = i
        edge = tk[i] + bw
        while j < n and tk[j] < edge:
            j += 1
        if j == i:
            j = i + 1
        tb.append(0.5 * (tk[i] + tk[j - 1]))
        yb.append(med(yk[i:j]))
        i = j
    return tb, yb, bw


def win_med(tk, yk, lo, hi, cap=60):
    """Median of readings with lo <= t < hi (downsampled to cap points)."""
    a = bisect.bisect_left(tk, lo)
    b = bisect.bisect_left(tk, hi)
    if b - a < 1:
        return None
    if b - a > cap:
        step = (b - a) / cap
        vals = [yk[a + int(k * step)] for k in range(cap)]
    else:
        vals = yk[a:b]
    return med(vals)


def win_med_n(tk, yk, lo, hi, min_n, expand_lo=True, expand_hi=True):
    """Median of readings with lo <= t < hi, widening the window until it
    holds min_n readings (or the series edge). Returns (median, count)."""
    a = bisect.bisect_left(tk, lo)
    b = bisect.bisect_left(tk, hi)
    steps = 0
    while b - a < min_n and (a > 0 or b < len(tk)) and steps < 500:
        if expand_lo and a > 0:
            a -= 1
        elif expand_hi and b < len(tk):
            b += 1
        else:
            break
        steps += 1
    if b - a < 1:
        return None, 0
    vals = yk[a:b]
    if len(vals) > 60:
        step = len(vals) / 60
        vals = [vals[int(k * step)] for k in range(60)]
    return med(vals), b - a


def seq_onset(tb, yb, anchor, sig):
    """Earliest persistent departure near the anchor split.

    A candidate needs its next two 5-day medians above the local (preceding
    10-day) baseline, and the new level must be genuinely new: above every
    earlier 10-day median (from at least 10 days before) by a margin, so a
    switch between recurring operating levels is not mistaken for an onset.
    The departure must also stay above the baseline until the anchor, so an
    early spike does not steal the onset of a later step. The returned onset
    is refined to the first persistently elevated bin. Returns (time, index).
    """
    nb = len(tb)
    se = sig * math.sqrt(1.0 / 12.0 + 1.0 / 5.0)
    thr_s = max(0.05, 3.0 * se)
    # Rolling 10-day medians; pref10[j] is the max over windows ending at
    # least 10 days before tb[j].
    med10 = []
    for i in range(nb):
        m, _ = win_med_n(tb, yb, tb[i] - 10.0, tb[i], 3,
                         expand_lo=True, expand_hi=False)
        med10.append(m)
    pref10 = [None] * nb
    run = None
    p = 0
    for j in range(nb):
        while p < nb and tb[p] <= tb[j] - 10.0:
            if med10[p] is not None:
                run = med10[p] if run is None or med10[p] > run else run
            p += 1
        pref10[j] = run
    # Search near the anchor: far enough back to catch a slow rise whose
    # split sits mid-rise, but not so far that early level switches (with
    # no earlier history for the novelty guard) steal the onset.
    t_lo = tb[anchor] - max(45.0, 0.5 * (tb[anchor] - tb[0]))
    t_hi = tb[anchor] + 2.0
    for j in range(6, nb - 9):
        if tb[j] < t_lo or tb[j] > t_hi or tb[j] - tb[0] < 10.0:
            continue
        # Baseline window ends 5 days before j, so a slow rise builds a
        # real contrast against it; the post windows start at j.
        m0j, c0 = win_med_n(tb, yb, tb[j] - 20.0, tb[j] - 5.0, 5,
                            expand_lo=True, expand_hi=False)
        ma, ca = win_med_n(tb, yb, tb[j], tb[j] + 5.0, 3,
                           expand_lo=False, expand_hi=True)
        mb, cb = win_med_n(tb, yb, tb[j] + 5.0, tb[j] + 10.0, 3,
                           expand_lo=False, expand_hi=True)
        if m0j is None or ma is None or mb is None:
            continue
        if c0 < 5 or ca < 3 or cb < 3:
            continue
        if ma - m0j <= thr_s or mb - m0j <= thr_s:
            continue
        if pref10[j] is not None and ma - pref10[j] <= 0.05:
            continue
        # Stay elevated until the anchor (a spike that recovers first is
        # not the onset of the later change).
        ok, tot, bad = True, 0, 0
        u = tb[j] + 10.0
        while u < tb[anchor]:
            w, _ = win_med_n(tb, yb, u, u + 5.0, 1,
                             expand_lo=False, expand_hi=False)
            if w is not None:
                tot += 1
                if w < m0j + thr_s * 0.5:
                    bad += 1
            u += 5.0
        if tot and bad > 0.2 * tot:
            continue
        # Refine to the first persistently elevated bin.
        i = j
        while i < nb - 2 and tb[i] - tb[j] <= 12.0:
            if yb[i] - m0j > thr_s and yb[i + 1] - m0j > thr_s * 0.5 \
                    and yb[i + 2] - m0j > thr_s * 0.5:
                return (0.5 * (tb[i - 1] + tb[i]) if i > 0 else tb[i], i)
            i += 1
        return (tb[j], j)
    return (None, None)


def line_crossing_onset(tb, yb, j):
    """Back-extrapolate a slow rise: fit a line to the early post readings
    and find where it crosses the level of 10-30 days before the trigger.
    Returns a time, or None when the post segment is not line-like.
    """
    xs, ys = [], []
    t0 = tb[j]
    for i in range(j, len(tb)):
        if tb[i] - t0 > 21.0 or len(xs) >= 40:
            break
        xs.append(tb[i])
        ys.append(yb[i])
    if len(xs) < 5:
        return None
    pre = win_med(tb, yb, t0 - 30.0, t0 - 10.0)
    if pre is None:
        pre = win_med(tb, yb, tb[0], t0 - 10.0)
    if pre is None:
        return None
    m = len(xs)
    sx, sy = sum(xs), sum(ys)
    sxx = sum(x * x for x in xs)
    sxy = sum(xs[i] * ys[i] for i in range(m))
    den = m * sxx - sx * sx
    if abs(den) < 1e-12:
        return None
    b = (m * sxy - sx * sy) / den
    if b <= 0.002:
        return None
    a = (sy - b * sx) / m
    if mad_sigma([ys[i] - (a + b * xs[i]) for i in range(m)]) > 0.05:
        return None
    cross = (pre - a) / b
    if t0 - 30.0 <= cross <= t0:
        return cross
    return None


def rule_c(ta, tk, yk, base, sig):
    """Rule C: a clear upward departure only at the very end, with 2-5
    elevated active readings, whose midpoint test is under 7 days.
    Times use the full active series (glitches included)."""
    nk = len(tk)
    se_c = sig * math.sqrt(1.0 / 6.0 + 1.0 / 3.0)
    thr_c = max(0.12, 4.0 * se_c)
    for m in range(2, 6):
        tail = yk[nk - m:]
        if len(tail) < m:
            continue
        if med(tail) - base <= thr_c:
            continue
        if min(tail) - base <= thr_c * 0.5:
            continue
        # Decaying tail = restart transient, not a departure.
        if tail[-1] < tail[0] - 0.10:
            continue
        # The departure must really start at the tail: the readings just
        # before it sit at the baseline.
        pre5 = yk[max(0, nk - m - 5):nk - m]
        if pre5 and med(pre5) - base > thr_c * 0.5:
            continue
        # Return to an earlier high regime, not a new departure.
        earlier = yk[:max(0, nk - m - 5)]
        if len(earlier) >= 6 and med(earlier[-10:]) - base > thr_c * 0.5 \
                and abs(med(tail) - med(earlier[-10:])) < 0.10:
            continue
        first_tail_t = tk[nk - m]
        idx = bisect.bisect_left(ta, first_tail_t)
        if idx == 0 or idx >= len(ta):
            continue
        mid = 0.5 * (ta[idx - 1] + first_tail_t)
        if ta[-1] - mid < 7.0:
            return True
    return False


def classify(t, v):
    y = [math.log10(max(x, 1e-300)) for x in v]
    n = len(y)
    if n < 4:
        return "insufficient_data", None
    active = detect_floor(t, y)
    ta = [t[i] for i in range(n) if active[i]]
    ya = [y[i] for i in range(n) if active[i]]
    na = len(ta)
    # Rule A: fewer than 15 active readings (glitches count, floor excluded).
    if na < 15:
        return "insufficient_data", None
    # Rule B: active span under 14 days (glitch timestamps kept).
    if ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None

    sig = noise_sigma(ya)
    keep = detect_glitches(ta, ya, sig)
    tk = [ta[i] for i in range(na) if keep[i]]
    yk = [ya[i] for i in range(na) if keep[i]]
    if len(tk) < 15 or tk[-1] - tk[0] < 14.0:
        tk, yk = ta, ya  # deglitching removed too much; fall back

    tb, yb, _ = bin_series(tk, yk)
    nb = len(tb)
    s1, s2 = prefix_sums(yb)
    total_sse = sse(s1, s2, 0, nb)
    cands = [k for k in range(6, nb - 6)
             if tb[k - 1] - tb[0] >= 10.0 and tb[-1] - tb[k] >= 14.0]
    if not cands:
        return "no_change", None
    best_step = None
    for k in cands:
        imp = total_sse - sse(s1, s2, 0, k) - sse(s1, s2, k, nb)
        if best_step is None or imp > best_step[0]:
            best_step = (imp, k)
    k = best_step[1]

    m0 = win_med(tb, yb, tb[k] - 14.0, tb[k]) or med(yb[:k])
    m1 = win_med(tb, yb, tb[k], tb[k] + 14.0) or med(yb[k:])
    m2 = win_med(tb, yb, tb[-1] - 14.0, tb[-1] + 1e-9) or med(yb[-10:])
    se = sig * math.sqrt(1.0 / 12.0 + 1.0 / 12.0)
    thr = max(0.05, 4.0 * se)
    d1, d2 = m1 - m0, m2 - m0

    if d1 > thr:
        onset, jstar = seq_onset(tb, yb, k, sig)
        if onset is None:
            onset = 0.5 * (tb[k - 1] + tb[k])
            jstar = k
        # Spike? A peak well above baseline that mostly recovers by the end.
        peak = None
        for i in range(k, len(yb) - 2):
            w = med(yb[i:i + 3])
            if peak is None or w > peak:
                peak = w
        elev = peak - m0 if peak is not None else 0.0
        up_idx = [i for i in range(k, nb)
                  if yb[i] - m0 > max(0.12, 5.0 * se)]
        up = [tb[i] for i in up_idx]
        # The elevation must span several readings and days, and either
        # last a while or rise to its peak (a restart transient decays
        # from its first reading instead).
        rise_to_peak = bool(up_idx) and peak is not None and \
            peak - yb[up_idx[0]] > 0.05
        if (elev > max(0.12, 5.0 * se) and len(up) >= 3
                and up[-1] - up[0] >= 2.0
                and (up[-1] - up[0] >= 4.0 or rise_to_peak)
                and d2 <= 0.6 * elev and m2 < peak - max(0.08, 3.0 * se)):
            if _confirmed(ta, onset):
                return "spike_recovery", onset
        if d2 > thr:
            # Still rising at the end? Compare the last window with the
            # middle third of the post segment (not the early post, which
            # a step's finite ramp inflates), and the late-post slope.
            span = tb[-1] - tb[k]
            m_mid = win_med(tb, yb, tb[k] + span / 3.0,
                            tb[k] + 2.0 * span / 3.0) or m1
            rise = m2 - m_mid > max(0.06, 2.0 * se)
            if not rise:
                t_start = tb[k] + span / 4.0
                xs = [tb[i] for i in range(k, nb) if tb[i] >= t_start]
                ys = [yb[i] for i in range(k, nb) if tb[i] >= t_start]
                mm = len(xs)
                if mm >= 5:
                    sx, sy = sum(xs), sum(ys)
                    sxx = sum(x * x for x in xs)
                    sxy = sum(xs[i] * ys[i] for i in range(mm))
                    den = mm * sxx - sx * sx
                    if abs(den) > 1e-12:
                        slope = (mm * sxy - sx * sy) / den
                        rise = slope > 0 and slope * (tb[-1] - t_start) > \
                            max(0.10, 3.0 * se)
            if rise:
                # A slow rise crosses the detection threshold days after it
                # starts; back-extrapolate the early post line.
                cross = line_crossing_onset(tb, yb, jstar)
                if cross is not None:
                    onset = cross
                if _confirmed(ta, onset):
                    return "sustained_rise", onset
            elif _confirmed(ta, onset):
                return "step_stable", onset
        # A candidate that fails the confirmed-change minimums is not a
        # change; fall through to rule C.

    # No confirmed change: rule C.
    base = med(yk[:-10]) if len(yk) > 20 else med(yk[:max(6, len(yk) - 5)])
    if rule_c(ta, tk, yk, base, sig):
        return "insufficient_data", None
    return "no_change", None


def _confirmed(ta, onset):
    """Confirmed-change minimums on the full active series: >=6 readings
    strictly before onset spanning >=10 d, >=7 at/after spanning >=14 d."""
    i = bisect.bisect_left(ta, onset)
    pre, post = ta[:i], ta[i:]
    return (len(pre) >= 6 and len(post) >= 7
            and pre[-1] - pre[0] >= 10.0 and post[-1] - post[0] >= 14.0)


def run_one(inp_path, out_path):
    with open(inp_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    t = [float(x) for x in data["timestamps"]]
    v = [float(x) for x in data["values"]]
    label, onset = classify(t, v)
    if onset is not None:
        onset = round(min(max(onset, t[0]), t[-1]), 4)
    out = {"label": label, "onset_time": onset}
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    for fn in names:
        run_one(os.path.join(in_dir, fn),
                os.path.join(out_dir, fn[:-3] + ".out"))


if __name__ == "__main__":
    main()
