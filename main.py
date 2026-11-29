"""Vibration trend classification and onset estimation (pure stdlib).

Reads irregularly sampled vibration series (JSON lines: timestamps, values),
classifies the baseline trend and estimates the onset of any lasting or
temporary change. See README.md for the approach.
"""
import json
import math
import os
import sys

DBG = bool(os.environ.get("MAKEFUN_DEBUG"))


def dbg(*a):
    if DBG:
        print(*a, file=sys.stderr)

L2 = math.log(2.0)
L25 = math.log(2.5)


def med(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return None
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def classify(t, v):
    n = len(t)
    if n < 4:
        return "insufficient_data", None
    # ---- exclude inactive (floor) readings: largest log-gap split, iterated ----
    active = [True] * n
    for _ in range(6):
        idx = [i for i in range(n) if active[i]]
        if len(idx) < 8:
            break
        pairs = sorted((v[i], i) for i in idx)
        m = len(pairs)
        lim = min(m - 1, int(0.75 * m))
        best_r, best_k = 1.0, -1
        for k in range(1, lim):
            a, b = pairs[k][0], pairs[k + 1][0]
            if a > 0 and b > 0:
                r = b / a
                if r > best_r:
                    best_r, best_k = r, k
        if best_r < 1.4 or best_k < 0:
            break
        low = [p[1] for p in pairs[: best_k + 1]]
        high = [p[1] for p in pairs[best_k + 1 :]]
        low_max = pairs[best_k][0]
        # L may mix floor readings with a real baseline (a step's pre-period plus
        # interleaved floor readings): if L itself splits into a tiny cluster
        # and the rest, drop only the tiny part.
        lvals = sorted(v[i] for i in low)
        bi, br = -1, 1.0
        for k in range(1, min(len(lvals) - 1, int(0.75 * len(lvals)))):
            if lvals[k] > 0:
                r = lvals[k + 1] / lvals[k]
                if r > br:
                    br, bi = r, k
        if br >= 1.3 and bi >= 1 and lvals[bi] <= 0.30:
            for i in low:
                if v[i] <= lvals[bi]:
                    active[i] = False
            continue
        tl = [t[i] for i in low]
        th = [t[i] for i in high]
        # robust temporal test: a few stray (glitched) readings must not flip it
        tl_s = sorted(tl)
        th_s = sorted(th)
        q90 = tl_s[int(0.9 * (len(tl_s) - 1))]
        q10 = th_s[int(0.1 * (len(th_s) - 1))]
        q90h = th_s[int(0.9 * (len(th_s) - 1))]
        q10l = tl_s[int(0.1 * (len(tl_s) - 1))]
        if q90 < q10:
            # clean split, low block first: floor only if it is tiny
            is_floor = low_max <= 0.30
        elif q90h < q10l:
            is_floor = True  # low block last: inactive tail
        else:
            is_floor = True  # interleaved: inactive floor
        if not is_floor:
            break
        for i in low:
            active[i] = False
    at = [t[i] for i in range(n) if active[i]]
    av = [v[i] for i in range(n) if active[i]]
    na = len(at)
    dbg("floor-excluded:", n - na, "n_active:", na)
    # ---- rules A and B (glitches count as active readings) ----
    if na < 15:
        return "insufficient_data", None
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None
    # ---- isolated glitches: deviate >2x from agreeing neighbours ----
    ly = [math.log(x) for x in av]
    gl = [False] * na
    for i in range(na):
        prev = ly[max(0, i - 3) : i]
        nxt = ly[i + 1 : i + 4]
        if len(prev) >= 2 and len(nxt) >= 2:
            pm, nm = med(prev), med(nxt)
            if abs(pm - nm) < 0.25 and abs(ly[i] - 0.5 * (pm + nm)) > L2:
                gl[i] = True
        elif len(prev) >= 2 or len(nxt) >= 2:
            side = prev if len(prev) >= 2 else nxt
            if abs(ly[i] - med(side)) > L25:
                gl[i] = True
    ct = [at[i] for i in range(na) if not gl[i]]
    cv = [av[i] for i in range(na) if not gl[i]]
    if len(ct) < 10:
        ct, cv = at, av
    nc = len(ct)
    # ---- time bins of robust levels ----
    span = ct[-1] - ct[0]
    K = max(6, min(24, nc // 4))
    w = span / K
    bl = [[] for _ in range(K)]
    bt = [[] for _ in range(K)]
    for ti, vi in zip(ct, cv):
        b = min(K - 1, int((ti - ct[0]) / w))
        bl[b].append(vi)
        bt[b].append(ti)
    lev = [med(bl[b]) if bl[b] else None for b in range(K)]
    btime = [med(bt[b]) if bt[b] else None for b in range(K)]
    # 3-bin running median (edge preserving)
    sm = []
    for b in range(K):
        nb = [lev[j] for j in (b - 1, b, b + 1) if 0 <= j < K and lev[j] is not None]
        sm.append(med(nb) if nb else None)
    nz = [b for b in range(K) if sm[b] is not None]
    if len(nz) < 3:
        return "no_change", None
    # baseline: median of the first five non-missing smoothed bins, cross-checked
    # against the densest log-level cluster in the first half of the readings
    # (a transient inflates the early bins; the mode finds the true baseline)
    first = [sm[b] for b in nz[:5]]
    B0 = med(first)
    ly2 = [math.log(x) for x in cv]
    half = ly2[: max(10, nc // 2)]
    lo_v, hi_v = min(half), max(half)
    nb = max(1, int((hi_v - lo_v) / 0.10))
    best_c, best_i = -1, -1
    for i in range(nb + 1):
        c = sum(1 for x in half if lo_v + i * 0.10 <= x < lo_v + (i + 1) * 0.10)
        if c > best_c:
            best_c, best_i = c, i
    if best_c >= 4:
        mode = math.exp(lo_v + (best_i + 0.5) * 0.10)
        if 0.8 * B0 <= mode <= 1.25 * B0:
            B0 = min(B0, mode)
    if not B0 or B0 <= 0:
        return "no_change", None
    dbg("B0:", round(B0, 4), "K:", K, "bins:", [None if x is None else round(x, 3) for x in sm])
    # robust relative noise from consecutive log-differences
    diffs = [ly2[i + 1] - ly2[i] for i in range(nc - 1)]
    dm = med(diffs)
    sig = 1.4826 * med([abs(d - dm) for d in diffs]) if diffs else 0.1
    thr = 1.0 + max(0.08, 2.5 * sig)  # onset elevation factor

    def late_level(idxs):
        vals = [sm[b] for b in idxs if sm[b] is not None]
        return med(vals) if vals else None

    def onset_near(f):
        """First confirmed elevated reading near bin f; midpoint onset.

        A candidate counts only if no reading dips back below the elevation
        threshold within the next 5 days: a slow pre-change creep (values
        just above threshold, then a dip back to baseline right before the
        real departure) must not be taken as the onset. Falls back to the
        median-confirmation rule when no candidate survives the no-dip test.
        """
        lo = ct[0] + max(0, f - 3) * w
        hi = ct[0] + min(K, f + 2) * w
        idxs = [i for i in range(nc) if lo <= ct[i] <= hi]
        for j in idxs:
            if cv[j] > thr * B0:
                after = [cv[k] for k in range(j + 1, nc) if ct[k] <= ct[j] + 5.0]
                if all(x > thr * B0 for x in after):
                    prev_t = ct[j - 1] if j > 0 else ct[0]
                    return 0.5 * (prev_t + ct[j])
        for pos, j in enumerate(idxs):
            if cv[j] > thr * B0:
                nxt = [cv[k] for k in range(j + 1, min(nc, j + 6))]
                if len(nxt) >= 2:
                    if med(nxt) > thr * B0 and sum(1 for x in nxt if x > thr * B0) >= 2:
                        prev_t = ct[j - 1] if j > 0 else ct[0]
                        return 0.5 * (prev_t + ct[j])
                elif len(nxt) == 1 and nxt[0] > thr * B0:
                    prev_t = ct[j - 1] if j > 0 else ct[0]
                    return 0.5 * (prev_t + ct[j])
        return min(max(ct[0] + f * w, ct[0]), ct[-1])

    def confirm(tau):
        pre = [x for x in at if x < tau]
        post = [x for x in at if x >= tau]
        if len(pre) < 6 or len(post) < 7:
            return False
        if not pre or not post:
            return False
        return (pre[-1] - pre[0] >= 10.0) and (post[-1] - post[0] >= 14.0)

    # ---- scan elevated bins in time order ----
    result = None
    for f in nz:
        if sm[f] is None or sm[f] <= 1.18 * B0:
            continue
        # episode: bins from f while the level stays above 1.15*B0
        ep = []
        for b in range(f, K):
            if sm[b] is None:
                break
            if sm[b] <= 1.15 * B0:
                break
            ep.append(b)
        if not ep:
            continue
        after = [b for b in range(ep[-1] + 1, K) if sm[b] is not None]
        late = late_level(after[-3:]) if after else late_level(ep[-3:])
        if late is None:
            late = sm[ep[-1]]
        ep_vals = [cv[i] for i in range(nc)
                   if ct[0] + ep[0] * w <= ct[i] < ct[0] + (ep[-1] + 1) * w]
        peak = max(ep_vals) if ep_vals else sm[ep[-1]]
        # spike: big peak, recovery toward baseline, multi-day + multi-reading
        if peak >= 1.5 * B0 and late <= 1.35 * B0 and peak >= 1.6 * late:
            e0 = ct[0] + ep[0] * w
            e1 = ct[0] + (ep[-1] + 1) * w
            hi_t = [ct[i] for i in range(nc) if e0 <= ct[i] < e1 and cv[i] > 1.3 * B0]
            if len(hi_t) >= 4 and hi_t[-1] - hi_t[0] >= 2.0:
                tau = onset_near(f)
                if confirm(tau):
                    post = [cv[i] for i in range(nc) if ct[i] >= tau]
                    rec = [x for x in post if x <= 1.25 * B0]
                    if len(rec) >= 3 and len([x for x in post if x > 1.3 * B0]) >= 4:
                        result = ("spike_recovery", tau)
                        break
                result = ("spike_recovery", tau)
                break
        # sustained change: the level must stay up from f onward, not just at
        # the end (a cycle peak before the real change is not a departure)
        post_bins = [b for b in range(f, K) if sm[b] is not None]
        if not post_bins:
            continue
        imm = late_level(post_bins[1:3]) or sm[post_bins[0]]
        mid = late_level(post_bins[len(post_bins) // 3 : 2 * len(post_bins) // 3 + 1])
        late_all = late_level(post_bins[-3:])
        if late_all is None:
            continue
        imm3 = late_level(post_bins[:3])
        if imm3 is None or imm3 < 1.08 * B0 or late_all < 1.18 * B0:
            continue  # transient or cycle peak: not sustained from f
        if late_all >= 1.12 * mid or (late_all >= 1.35 * imm and mid >= 1.15 * imm):
            lab = "sustained_rise"
        else:
            lab = "step_stable"
        tau = onset_near(f)
        if confirm(tau):
            result = (lab, tau)
            break
        result = (lab, tau)  # unconfirmed: keep, decided below
        break
    if result is not None:
        lab, tau = result
        if confirm(tau):
            return lab, min(max(tau, t[0]), t[-1])
        # unconfirmed change: a tail-only departure is rule C, else no call
        tail = tail_run(ct, cv, B0, at, sig)
        if tail is not None:
            return "insufficient_data", None
        if lab == "spike_recovery":
            return "insufficient_data", None
        return "insufficient_data", None
    # ---- raw-run spike: a multi-reading, multi-day elevation no bin caught
    # (a narrow spike inside a wide bin), followed by a return to baseline ----
    i = 0
    while i < nc:
        if cv[i] > 1.3 * B0:
            j = i
            while j + 1 < nc and cv[j + 1] > 1.3 * B0:
                j += 1
            run = cv[i : j + 1]
            if len(run) >= 4 and ct[j] - ct[i] >= 2.0 and max(run) >= 1.5 * B0:
                after = cv[j + 1 : j + 11]
                if len(after) >= 3 and med(after) <= 1.25 * B0:
                    tau = 0.5 * (ct[i - 1] + ct[i]) if i > 0 else ct[i]
                    if confirm(tau):
                        return "spike_recovery", min(max(tau, t[0]), t[-1])
                    return "insufficient_data", None
            i = j + 1
        else:
            i += 1
    # ---- no confirmed change: rule C tail check ----
    if tail_run(ct, cv, B0, at, sig) is not None:
        return "insufficient_data", None
    return "no_change", None


def tail_run(ct, cv, B0, at, sig):
    """A clear upward departure only at the very end: 2-5 elevated readings
    (glitches already excluded) with <7 days from the departure midpoint to
    the last active reading. Returns the run or None."""
    n = len(ct)
    if n < 2:
        return None
    thr = (1.0 + max(0.28, 3.5 * sig)) * B0
    if cv[-1] <= thr:
        return None
    m = n - 1
    while m > 0 and cv[m - 1] > thr:
        m -= 1
    if m == 0:
        return None  # elevated from the start: not a tail departure
    run = cv[m:]
    if not (2 <= len(run) <= 5):
        return None
    # a decaying restart transient does not trigger C
    if len(run) >= 3 and run[0] > 1.3 * run[-1]:
        dec = all(run[i + 1] <= run[i] * 1.05 for i in range(len(run) - 1))
        if dec:
            return None
    pre = [x for x in at if x < ct[m]]
    if not pre:
        return None
    mid = 0.5 * (pre[-1] + ct[m])
    if at[-1] - mid < 7.0:
        return run
    return None


def main():
    inp = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outp = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(outp, exist_ok=True)
    for name in sorted(os.listdir(inp)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            with open(os.path.join(inp, name), encoding="utf-8") as fh:
                data = json.load(fh)
            label, onset = classify(data["timestamps"], data["values"])
        except Exception:
            label, onset = "insufficient_data", None
        with open(os.path.join(outp, stem + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


if __name__ == "__main__":
    main()
