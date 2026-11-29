"""Vibration trend classification and onset estimation.

Reads one JSON object per .in file ({"timestamps": [...], "values": [...]})
from MAKEFUN_INPUT_DIR and writes {"label": ..., "onset_time": ...} to the
matching .out file in MAKEFUN_OUTPUT_DIR.  Python standard library only.

Approach, in short: work on log amplitudes, separate the low inactive
"floor" cluster from active readings, drop isolated glitches, summarise
the active series with time-binned upper-percentile levels, and compare
simple segment models (flat, two-level step, anchored rising line, and a
flat / elevated / flat spike) by their L1 fit.  The brief's counting
rules for confirmed changes and for tail departures decide between a
change label, no_change and insufficient_data.
"""

import json
import math
import os
import sys
from bisect import bisect_left, bisect_right

CHANGE_LABELS = ("sustained_rise", "step_stable", "spike_recovery")


# ---------------------------------------------------------------- helpers

def median(xs):
    s = sorted(xs)
    m = len(s)
    if m == 0:
        return 0.0
    mid = m // 2
    if m % 2:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def percentile(xs, q):
    s = sorted(xs)
    if not s:
        return 0.0
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def l1_cost(xs, centre):
    return sum(abs(x - centre) for x in xs)


# ---------------------------------------------------------------- cleaning

def split_floor(ts, ys):
    """Split off a low inactive floor cluster, if one is clearly present.

    Looks for the widest gap in the lower half of the sorted log values;
    readings below such a gap are floor readings from inactive periods.
    """
    n = len(ys)
    if n < 8:
        return ts, ys
    order = sorted(range(n), key=lambda i: ys[i])
    srt = [ys[i] for i in order]

    def attempt(i, gap):
        """Split at sorted position i if it really looks like a floor."""
        if i < 0 or gap < 0.35:
            return None
        cut = 0.5 * (srt[i] + srt[i + 1])
        low = [j for j in range(n) if ys[j] <= cut]
        keep = [j for j in range(n) if ys[j] > cut]
        if len(keep) < 4 or not low:
            return None
        # a low group that is purely the series' opening stretch is an
        # early regime (the foot of a step or a rise), not a floor --
        # unless it is logged far more sparsely than the active stretch
        # after it, which is how inactive periods show up in the log
        if max(ts[j] for j in low) < min(ts[j] for j in keep):
            low_span = max(ts[j] for j in low) - min(ts[j] for j in low)
            keep_span = max(ts[j] for j in keep) - min(ts[j] for j in keep)
            low_dens = len(low) / low_span if low_span > 0 else 0.0
            keep_dens = len(keep) / keep_span if keep_span > 0 else 0.0
            if keep_dens <= 0 or low_dens >= 0.35 * keep_dens:
                return None
        return [ts[j] for j in keep], [ys[j] for j in keep]

    best_gap, best_i = 0.0, -1
    for i in range(n // 2):  # first try: the gap sits in the lower half
        gap = srt[i + 1] - srt[i]
        if gap > best_gap:
            best_gap, best_i = gap, i
    out = attempt(best_i, best_gap)
    if out is not None:
        return out
    # second try: floor readings can outnumber active ones, pushing the
    # gap high in the sorted order; then demand a really wide gap
    best_gap, best_i = 0.0, -1
    for i in range(n - 1):
        gap = srt[i + 1] - srt[i]
        if gap > best_gap:
            best_gap, best_i = gap, i
    if best_gap >= 1.0:
        out = attempt(best_i, best_gap)
        if out is not None:
            return out
    return ts, ys


def deglitch(ts, ys):
    """Remove isolated single readings far from their neighbours.

    A reading counts as a glitch when both of its active neighbours sit
    far away on the same side and no nearby reading shares its level
    (recurrence protection: a level that repeats is real, not a glitch).
    Returns (times, values, glitch_flags_aligned_with_input).
    """
    n = len(ys)
    flags = [False] * n
    if n < 5:
        return ts, ys, flags
    srt = sorted(ys)  # for a fast whole-series recurrence count
    for i in range(n):
        # the nearest handful of readings on each side, however dense
        # the sampling is, stand in for the local neighbourhood
        lo = max(0, i - 8)
        hi = min(n, i + 9)
        neigh = [ys[j] for j in range(lo, hi) if j != i]
        if len(neigh) < 2:
            continue
        centre = median(neigh)
        dev = ys[i] - centre
        if abs(dev) < 0.55:
            continue
        # recurrence: another reading near this one's own level?
        support = sum(1 for j in range(lo, hi)
                      if j != i and abs(ys[j] - ys[i]) < 0.22)
        a = bisect_left(srt, ys[i] - 0.22)
        b = bisect_right(srt, ys[i] + 0.22)
        wide = (b - a) - 1  # readings at a similar level, minus itself
        if support == 0 and wide <= 1:
            flags[i] = True
    keep = [i for i in range(n) if not flags[i]]
    return [ts[i] for i in keep], [ys[i] for i in keep], flags


# ---------------------------------------------------------------- binning

def build_bins(ts, ys, target=72):
    """Time bins summarised by their 60th-percentile log level.

    The upper percentile keeps a bin's level on the active operating
    regime even when a bin mixes recurring operating levels.
    """
    span = ts[-1] - ts[0]
    width = span / target if span > 0 else 1.0
    if width <= 0:
        width = 1.0
    groups = {}
    for t, y in zip(ts, ys):
        k = int((t - ts[0]) / width)
        groups.setdefault(k, []).append((t, y))
    bt, bl, bc = [], [], []
    for k in sorted(groups):
        pts = groups[k]
        bt.append(median([p[0] for p in pts]))
        bl.append(percentile([p[1] for p in pts], 0.60))
        bc.append(len(pts))
    # rolling median over neighbouring bins calms single-bin wobble
    smooth = []
    for i in range(len(bl)):
        lo = max(0, i - 1)
        hi = min(len(bl), i + 2)
        smooth.append(median(bl[lo:hi]))
    return bt, smooth, bc


# ---------------------------------------------------------------- models

def scan_step(bt, bl):
    """Best upward two-level split; returns (cost, k, pre, post)."""
    best = None
    for k in range(2, len(bl) - 1):
        pre, post = median(bl[:k]), median(bl[k:])
        cost = l1_cost(bl[:k], pre) + l1_cost(bl[k:], post)
        if best is None or cost < best[0]:
            best = (cost, k, pre, post)
    return best


def scan_rise(bt, bl):
    """Best flat-then-rising model; returns (cost, k, base, slope)."""
    best = None
    for k in range(2, len(bl) - 1):
        base = median(bl[:k])
        ratios = []
        for i in range(k, len(bl)):
            dt = bt[i] - bt[k]
            if dt > 1e-9 and bl[i] > base:
                ratios.append((bl[i] - base) / dt)
        if not ratios:
            continue
        slope = median(ratios)
        if slope <= 0:
            continue
        cost = l1_cost(bl[:k], base)
        for i in range(k, len(bl)):
            cost += abs(bl[i] - (base + slope * (bt[i] - bt[k])))
        if best is None or cost < best[0]:
            best = (cost, k, base, slope)
    return best


def scan_spike(bt, bl):
    """Best flat / elevated / flat split; returns (cost, k1, k2, pre, mid, post)."""
    best = None
    b = len(bl)
    for k1 in range(2, b - 3):
        for k2 in range(k1 + 1, b - 1):
            pre = median(bl[:k1])
            mid = median(bl[k1:k2])
            post = median(bl[k2:])
            cost = (l1_cost(bl[:k1], pre) + l1_cost(bl[k1:k2], mid)
                    + l1_cost(bl[k2:], post))
            if best is None or cost < best[0]:
                best = (cost, k1, k2, pre, mid, post)
    return best


# ---------------------------------------------------------------- onset

def rolling_level(ys, half=2):
    out = []
    for i in range(len(ys)):
        lo = max(0, i - half)
        hi = min(len(ys), i + half + 1)
        out.append(median(ys[lo:hi]))
    return out


def first_crossing(ts, ys, level, start_idx):
    """First index >= start_idx whose rolling level clears `level` and
    where the following readings mostly stay above it too."""
    roll = rolling_level(ys)
    n = len(ys)
    for i in range(start_idx, n):
        if roll[i] < level:
            continue
        ahead = [1 for j in range(i, min(n, i + 5)) if roll[j] >= level]
        if len(ahead) >= max(1, min(3, n - i)):
            return i
    return None


# ---------------------------------------------------------------- classify

def classify(ts_in, vs_in):
    n_raw = len(ts_in)
    if n_raw == 0:
        return "insufficient_data", None
    ys_all = [math.log(v) for v in vs_in]

    # floor split, then the brief's rules A and B on the active set
    at, ay = split_floor(list(ts_in), list(ys_all))
    if len(at) < 15:
        return "insufficient_data", None
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None

    # glitches stay in the active timestamps (rules A/B/C bookkeeping)
    # but leave the working series used for shape fitting
    full_times = list(at)
    wt, wy, _flags = deglitch(at, ay)
    if len(wt) < 8:
        wt, wy = at, ay

    bt, bl, bc = build_bins(wt, wy)
    if len(bt) < 5:
        return "no_change", None
    base_all = median(bl)
    flat_cost = l1_cost(bl, base_all)
    if flat_cost <= 1e-12:
        return "no_change", None

    # noise scale from bin-to-bin steps of the smoothed levels
    steps = [abs(bl[i + 1] - bl[i]) for i in range(len(bl) - 1)]
    noise = median(steps) if steps else 0.05
    min_diff = max(0.16, 2.5 * noise)

    step = scan_step(bt, bl)
    rise = scan_rise(bt, bl)
    spike = scan_spike(bt, bl)

    # candidate change, chosen by penalised L1 improvement over flat
    cand = None  # (kind, onset_bin, info)
    if step is not None:
        cost, k, pre, post = step
        if post - pre >= min_diff and cost < 0.90 * flat_cost:
            cand = ("step_stable", k, (pre, post, cost))
    if rise is not None:
        cost, k, base, slope = rise
        end_level = base + slope * (bt[-1] - bt[k])
        if end_level - base >= max(min_diff, 0.22) and cost < 0.90 * flat_cost:
            if cand is None or cost < cand[2][-1] - 0.02 * flat_cost:
                cand = ("sustained_rise", k, (base, slope, cost))
    if spike is not None:
        cost, k1, k2, pre, mid, post = spike
        up = mid - pre
        recovered = post - pre
        if (up >= max(min_diff, 0.22) and recovered <= 0.45 * up
                and cost < 0.86 * flat_cost):
            if cand is None or cost < cand[2][-1] - 0.02 * flat_cost:
                cand = ("spike_recovery", k1, (pre, mid, post, k2, cost))

    if cand is None:
        return "no_change", None

    kind, k, info = cand

    # ---- spike-specific guards: decaying transients are not spikes
    if kind == "spike_recovery":
        pre, mid, post, k2, _c = info
        seg = bl[k:k2]
        if len(seg) >= 3 and seg[0] - seg[-1] > 0.55 * (mid - pre) \
                and seg[-1] < pre + 0.5 * (mid - pre):
            return "no_change", None  # elevation decays inside itself

    # ---- regime-return guard for steps: the "new" level existed before
    if kind == "step_stable":
        pre, post, _c = info
        diff = post - pre
        pre_bins = bl[:k]
        if len(pre_bins) >= 5:
            dip_at = min(range(len(pre_bins)), key=lambda i: pre_bins[i])
            early = pre_bins[:dip_at]
            if len(early) >= 2 and median(early) > post - 0.35 * diff \
                    and pre < post - 0.55 * diff:
                early_pts = [y for t, y in zip(wt, wy) if t < bt[dip_at]]
                if len(early_pts) >= 5:
                    return "no_change", None

    # ---- onset at reading resolution
    if kind == "step_stable":
        pre, post, _c = info
        thr = pre + 0.30 * (post - pre)
        start = bisect_left(wt, bt[max(0, k - 2)])
        idx = first_crossing(wt, wy, thr, start)
        onset = wt[idx] if idx is not None else bt[k]
    elif kind == "sustained_rise":
        base, slope, _c = info
        end_level = base + slope * (bt[-1] - bt[k])
        # a rise leaves its base slowly at first, so walk the crossing
        # level low: a tenth of the total climb, not a sixth of it
        thr = base + max(0.10, 0.10 * (end_level - base))
        start = bisect_left(wt, bt[max(0, k - 2)])
        idx = first_crossing(wt, wy, thr, start)
        onset = wt[idx] if idx is not None else bt[k]
    else:  # spike_recovery
        pre, mid, post, k2, _c = info
        thr = pre + 0.35 * (mid - pre)
        start = bisect_left(wt, bt[max(0, k - 2)])
        idx = first_crossing(wt, wy, thr, start)
        onset = wt[idx] if idx is not None else bt[k]

    onset = min(max(onset, ts_in[0]), ts_in[-1])

    # ---- confirmation counts on the deglitched active series
    pre_pts = [t for t in wt if t < onset]
    post_pts = [t for t in wt if t >= onset]
    pre_ok = len(pre_pts) >= 6 and (pre_pts[-1] - pre_pts[0] >= 10.0 if len(pre_pts) > 1 else False)
    post_ok = len(post_pts) >= 7 and (post_pts[-1] - post_pts[0] >= 14.0 if len(post_pts) > 1 else False)

    if kind == "spike_recovery":
        # a spike confirms on elevation plus recovery after onset, with
        # the whole post-onset stretch spanning the required window
        post_ok = len(post_pts) >= 7 and (post_pts[-1] - post_pts[0] >= 14.0 if len(post_pts) > 1 else False)

    if pre_ok and post_ok:
        return kind, onset

    # ---- unconfirmed: tail rule C, ambiguity band, or nothing solid
    if not post_ok:
        # elevated readings after onset, on the full active timestamps
        first_elev = post_pts[0] if post_pts else None
        last_pre = pre_pts[-1] if pre_pts else None
        if first_elev is not None and last_pre is not None:
            mid_gap = 0.5 * (last_pre + first_elev)
            tail_span = full_times[-1] - mid_gap
            cnt = len(post_pts)
            if 2 <= cnt <= 5 and tail_span < 7.0 and pre_ok:
                return "insufficient_data", None
            if cnt <= 5 and tail_span < 7.0:
                return "insufficient_data", None
    return "no_change", None


# ---------------------------------------------------------------- driver

def process_file(path_in, path_out):
    with open(path_in, "r", encoding="utf-8") as fh:
        data = json.loads(fh.readline())
    ts = [float(x) for x in data["timestamps"]]
    vs = [float(x) for x in data["values"]]
    label, onset = classify(ts, vs)
    out = {"label": label, "onset_time": onset}
    with open(path_out, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(out) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if name.endswith(".in"):
            stem = name[:-3]
            process_file(os.path.join(in_dir, name),
                         os.path.join(out_dir, stem + ".out"))


if __name__ == "__main__":
    sys.exit(main())
