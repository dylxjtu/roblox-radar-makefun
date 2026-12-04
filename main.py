#!/usr/bin/env python3
"""Undervisited Radar: rank small Roblox games by breakout odds.

Which games under 25,000 visits will pass 100,000 within 30 days? The hidden
snapshots are simulated in four week kinds (viral / normal / quiet /
zero-breakout), readable from the platform drift — the median log-growth of
established games. This entry scores every eligible game with a gradient-
boosted regression ensemble (5 seeds, depth-3 trees) predicting the log
30-day visit increment, trained on the 12 public practice snapshots. Features
describe each game's level vs the daily rate it needs, robust growth
(Theil-Sen / spike-excluded slopes), damped and persistence-decayed
exponential projections, an empirical-Bayes shrunk exponential fit,
engagement (favorites share, session minutes), age and launch shape, and the
game's standing within the snapshot. A Platt map (fitted on leave-one-
snapshot-out margins) turns the projected final visits into a probability;
picks are the top games clearing a week-kind probability bar. Games aged 60+
days never broke out in 872 practice tries and are excluded. A strongly
negative drift (zero-breakout week) yields an empty list unless a game
projects far past the bar. Deterministic: no randomness, no wall clock.
Model weights live in model.json; inference is pure stdlib.
"""
import bisect, json, math, os, statistics as st, sys

W = [1 / math.log2(i + 1) for i in range(1, 11)]

# ---------------------------------------------------------------- features
def slope_pts(pts):
    n = len(pts)
    if n < 2: return 0.0, 0.0
    mx = sum(p[0] for p in pts) / n; my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    if den == 0: return 0.0, 0.0
    b = sum((p[0] - mx) * (p[1] - my) for p in pts) / den
    ss_tot = sum((p[1] - my) ** 2 for p in pts)
    ss_res = sum((p[1] - (my + b * (p[0] - mx))) ** 2 for p in pts)
    return b, (1 - ss_res / ss_tot if ss_tot > 0 else 0.0)

def smooth(dv):
    return [st.median([dv[j] for j in (i-1, i, i+1) if 0 <= j < len(dv)]) for i in range(len(dv))]

def theil_sen(act):
    pts = [(k, math.log(max(x, 1))) for k, x in enumerate(act)]
    if len(pts) < 3: return slope_pts(pts)[0]
    sl = [(pts[j][1] - pts[i][1]) / (pts[j][0] - pts[i][0])
          for i in range(len(pts)) for j in range(i+1, len(pts))]
    return st.median(sl)

def drift_feats(games):
    sl = []
    for g in games:
        if g['visits'] >= 25000:
            b, _ = slope_pts([(k, math.log(max(x, 1))) for k, x in enumerate(g['daily_visits'])])
            sl.append(b)
    if not sl: return dict(drift=0.0, dq25=0.0, dq75=0.0, dfrac=0.0, dmean=0.0)
    sl.sort()
    q = lambda t: sl[min(len(sl) - 1, int(t * len(sl)))]
    return dict(drift=st.median(sl), dq25=q(0.25), dq75=q(0.75),
                dfrac=sum(1 for x in sl if x > 0) / len(sl), dmean=sum(sl) / len(sl))

def game_feats(g, df):
    drift = df['drift']
    dv = g['daily_visits']; v = g['visits']; age = g['days_since_release']
    L = len(dv); nact = min(max(age, 1), L); act = dv[L-nact:] if L else [0]; sm = smooth(act)
    pts = [(k, math.log(max(x, 1))) for k, x in enumerate(sm)]
    s, r2 = slope_pts(pts)
    if len(act) >= 4:
        mi = max(range(len(act)), key=lambda i: act[i])
        s_ex, _ = slope_pts([(k, math.log(max(x, 1))) for k, x in enumerate(act) if k != mi])
    else:
        s_ex = s
    s5, _ = slope_pts(pts[-5:]) if len(pts) >= 3 else (s, 0)
    half = len(act) // 2
    s_first, _ = slope_pts(pts[:half]) if half >= 2 else (s, 0)
    s_last, _ = slope_pts(pts[half:]) if len(act) - half >= 2 else (s, 0)
    l3 = sum(act[-3:]) / min(3, len(act)); l7 = sum(act[-7:]) / min(7, len(act))
    f7 = sum(act[:7]) / min(7, len(act)); f3 = sum(act[:3]) / min(3, len(act))
    req = (100000 - v) / 30
    fav = g['favorites'] / max(v, 1); sess = g['avg_session_min']
    g0 = max(-0.03, min(0.32, s_ex))
    def P(damp):
        ge = g0 * damp + drift * 0.35
        return v + l3 * sum(math.exp(ge * t) for t in range(1, 31))
    T = 8 + 140 * fav + 0.55 * sess
    ge = g0 * 0.85 + drift * 0.35
    cum = 0.0; ps = 0.0
    for t in range(1, 31):
        cum += ge * math.exp(-t / T); ps += math.exp(cum)
    incf = sum(1 for i in range(1, len(sm)) if sm[i] > sm[i-1]) / max(len(sm) - 1, 1)
    f = dict(
        lp50=math.log(max(P(0.5),1)/100000), lp72=math.log(max(P(0.72),1)/100000), lp100=math.log(max(P(1.0),1)/100000),
        lpersist=math.log(max(v + l3*ps,1)/100000), lflat=math.log(max(v + 30*l3,1)/100000),
        l3req=math.log(max(l3/req, 1e-4)), logl3=math.log(max(l3, 1)),
        s=s_ex, s5=s5, acc=s_last-s_first, r2=r2, incf=incf,
        fav=fav, sess=sess, favs=fav*s_ex*10,
        logage=math.log(age) if age > 0 else 0.0, age60=1.0 if age >= 60 else 0.0,
        spike=math.log(max(max(act)/max(l3, 1), 1)), lastr=act[-1]/max(l3, 1),
        drift=drift, sdrift=s_ex*drift*10, logv=math.log(max(v, 1)),
        isnew=1.0 if age < 14 else 0.0, nact=nact,
        launchlvl=math.log(max(act[-1], 1)) if age <= 3 else 0.0,
        ramp=math.log(max(sum(act[-2:]), 1)/max(sum(act[:2]), 1)) if nact >= 3 else 0.0,
        sraw=slope_pts([(k, math.log(max(x, 1))) for k, x in enumerate(act)])[0] if nact >= 2 else 0.0,
        q=fav*sess, l3l7=math.log(max(l3, 1)/max(l7, 1)),
        bigdays=sum(1 for x in act if x > 500), ts=theil_sen(act),
        srel=s_ex-drift, rampnew=(math.log(max(sum(act[-2:]), 1)/max(sum(act[:2]), 1)) if nact >= 3 else 0.0) * (1.0 if age < 14 else 0.0),
        logmax=math.log(max(max(act), 1)), firstday=math.log(max(act[0], 1)),
        newq=(fav*math.log(max(max(act), 1))) if age < 14 else 0.0,
        favnew=fav*10 if age < 14 else 0.0,
    )
    # ---- extra features ----
    def cross(damp):
        ge2 = g0 * damp + drift * 0.35
        cum2 = v; lvl = l3
        for t in range(1, 61):
            lvl *= math.exp(ge2); cum2 += lvl
            if cum2 >= 100000: return t
        return 61
    inc = [1 if sm[i] > sm[i-1] else 0 for i in range(1, len(sm))]
    run = best = 0
    for x in inc:
        run = run + 1 if x else 0; best = max(best, run)
    min7 = min(act[-7:]) if act else 0
    steady = 1.0 if (25 <= age <= 59 and s_ex > 0.08) else 0.0
    day1 = act[0] if act else 0
    launch3 = sum(act[:3]) / min(3, len(act)) if act else 0
    f.update(dict(
        cross50=-cross(0.5) / 10, cross72=-cross(0.72) / 10, cross100=-cross(1.0) / 10,
        l3x15=math.log(max(l3, 1)) + 15 * g0,
        l3x30=math.log(max(l3, 1)) + 30 * g0 * 0.72,
        runfrac=best / max(len(sm) - 1, 1),
        incraw=sum(inc) / max(len(inc), 1),
        l3f3=math.log(max(l3, 1) / max(f3, 1)),
        l3f7=math.log(max(l3, 1) / max(f7, 1)),
        min7r=math.log(max(min7, 1) / max(l3, 1)),
        steady=steady, steady_s=steady * s_ex * 10,
        age3059=1.0 if 30 <= age <= 59 else 0.0,
        age3059_s=(s_ex * 10 if 30 <= age <= 59 else 0.0),
        day1log=math.log(max(day1, 1)) if age <= 5 else 0.0,
        launch3log=math.log(max(launch3, 1)) if age <= 5 else 0.0,
        launch_q=(math.log(max(day1, 1)) * (fav * 10 + sess / 10)) if age <= 5 else 0.0,
        age1=1.0 if age <= 1 else 0.0,
        age1_lvl=math.log(max(l3, 1)) if age <= 1 else 0.0,
        age2=1.0 if age == 2 else 0.0,
        favsess=fav * sess, sess_s=sess * s_ex, fav_l3=fav * math.log(max(l3, 1)),
        vshare=v / 25000, vclose=math.log(max(v, 1) / 25000),
        l3req2=(l3 * 30) / max(100000 - v, 1),
        dq25=df['dq25'] * 10, dq75=df['dq75'] * 10, dfrac=df['dfrac'], dmean=df['dmean'] * 10,
        s_dq75=s_ex * df['dq75'] * 100,
        cum_slope=slope_pts([(k, math.log(max(sum(act[:k+1]), 1))) for k in range(len(act))])[0] if len(act) >= 3 else 0.0,
        last2r=math.log(max(sum(act[-2:]), 1) / max(sum(act[-4:-2]), 1)) if len(act) >= 4 else 0.0,
        med14=math.log(max(st.median(act), 1)) if act else 0.0,
        p90lvl=math.log(max(sorted(act)[int(0.9 * (len(act) - 1))], 1)) if act else 0.0,
    ))
    # ---- nonlinear transforms ----
    ll = f['logl3']
    f['ll2'] = ll * ll
    f['ll_band'] = 1.0 if 6.4 <= ll <= 7.3 else 0.0
    f['ll_hi'] = 1.0 if ll > 7.3 else 0.0
    f['ll_hi_s'] = f['ll_hi'] * s_ex * 10
    f['s_h06'] = max(s_ex - 0.06, 0) * 10
    f['s_h12'] = max(s_ex - 0.12, 0) * 10
    f['s_h16'] = max(s_ex - 0.16, 0) * 10
    f['s_dip'] = 1.0 if 0.03 <= s_ex < 0.06 else 0.0
    f['s2'] = s_ex * s_ex * 100
    f['fav_c'] = min(fav, 0.11) * 10
    f['sess2'] = (sess - 18) ** 2 / 100
    f['sess_band'] = 1.0 if 15 <= sess <= 28 else 0.0
    f['age3045'] = 1.0 if 30 <= age < 45 else 0.0
    f['ll_s'] = ll * s_ex
    f['lp72_s'] = f['lp72'] * s_ex * 5
    f['margin_flat'] = f['lflat']
    # ---- empirical-Bayes shrunk exponential fit ----
    pts2 = [(k, math.log(max(x, 1))) for k, x in enumerate(act)]
    n = len(pts2)
    if n >= 3:
        wts = [0.7 ** (n - 1 - k) for k in range(n)]
        sw = sum(wts); mx = sum(w * p[0] for w, p in zip(wts, pts2)) / sw; my = sum(w * p[1] for w, p in zip(wts, pts2)) / sw
        den = sum(w * (p[0] - mx) ** 2 for w, p in zip(wts, pts2))
        b = sum(w * (p[0] - mx) * (p[1] - my) for w, p in zip(wts, pts2)) / den if den else 0.0
        resid = math.sqrt(sum(w * (p[1] - (my + b * (p[0] - mx))) ** 2 for w, p in zip(wts, pts2)) / sw)
        lvl_fit = math.exp(my + b * (n - 1 - mx))
    elif n == 2:
        b = pts2[1][1] - pts2[0][1]; resid = 0.3; lvl_fit = act[-1]
    elif n == 1:
        b = 0.0; resid = 0.5; lvl_fit = act[-1]
    else:
        b = 0.0; resid = 0.5; lvl_fit = 0.0
    prec = n / (1 + 8 * resid * resid)
    shrink = prec / (prec + 2.0)
    b_shrunk = shrink * b + (1 - shrink) * drift
    lvl = 0.5 * lvl_fit + 0.5 * l3
    def proj(ge0, T):
        cum3 = 0.0; tot = v
        for t in range(1, 31):
            cum3 += ge0 * math.exp(-t / T) + drift * 0.3 * (1 - math.exp(-t / T))
            tot += lvl * math.exp(cum3)
        return tot
    T1 = 8 + 140 * fav + 0.55 * sess
    T2 = 5 + 60 * fav + 0.3 * sess
    p_eb1 = proj(max(-0.03, min(0.32, b_shrunk)), T1)
    p_eb2 = proj(max(-0.03, min(0.32, b_shrunk)), T2)
    p_eb3 = proj(max(-0.03, min(0.32, b)), T1)
    cross_eb = 61
    ge_eb = max(-0.03, min(0.32, b_shrunk)) * 0.8
    cum_eb = v; step = math.exp(ge_eb); lvl_eb = lvl
    for t in range(1, 61):
        lvl_eb *= step; cum_eb += lvl_eb
        if cum_eb >= 100000:
            cross_eb = t; break
    f.update(dict(
        eb_slope=b_shrunk, eb_slope_raw=b, eb_resid=resid, eb_shrink=shrink,
        eb_lvl=math.log(max(lvl, 1)),
        eb_p1=math.log(max(p_eb1, 1) / 100000), eb_p2=math.log(max(p_eb2, 1) / 100000),
        eb_p3=math.log(max(p_eb3, 1) / 100000),
        eb_cross=-cross_eb / 10,
    ))
    return f

REL_KEYS = ['logl3', 's', 'fav', 'sess', 'lp72', 'eb_p1', 'logv', 'ts']
def add_relative(rows):
    n = len(rows)
    for k in REL_KEYS:
        vals = sorted(r['f'][k] for r in rows)
        top5 = vals[-5] if n >= 5 else (vals[-1] if vals else 0.0)
        for r in rows:
            v = r['f'][k]
            r['f'][f'pct_{k}'] = bisect.bisect_left(vals, v) / max(n - 1, 1)
            r['f'][f'gap5_{k}'] = v - top5

# ---------------------------------------------------------------- inference
MODEL = None
def load_model():
    global MODEL
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, 'model.json')) as fh:
        MODEL = json.load(fh)

def tree_eval(node, xb):
    while len(node) > 1:
        node = node[2] if xb[node[0]] <= node[1] else node[3]
    return node[0]

def predict_p(rows):
    feats = MODEL['feats']
    a, b = MODEL['platt']
    out = []
    for r in rows:
        x = [r['f'][k] for k in feats]
        raw = 0.0
        for m in MODEL['models']:
            xb = [bisect.bisect_right(m['bins'][j], x[j]) for j in range(len(x))]
            s = m['init']
            for t in m['trees']:
                s += m['lr'] * tree_eval(t, xb)
            raw += s / len(MODEL['models'])
        margin = math.log(max(r['visits'] + math.expm1(raw), 1) / 100000)
        p = 1 / (1 + math.exp(-max(-30, min(30, a * margin + b))))
        out.append((r['id'], p, margin, r['age']))
    return out

def forecast(snap):
    games = snap['games']
    df = drift_feats(games)
    drift = df['drift']
    rows = []
    for g in games:
        if g['visits'] >= 25000: continue
        rows.append(dict(id=g['id'], visits=g['visits'], age=g['days_since_release'],
                         f=game_feats(g, df)))
    if not rows: return []
    add_relative(rows)
    scored = predict_p(rows)
    scored.sort(key=lambda t: (-t[1], t[0]))
    # games aged 60+ never broke out in practice (0/872): exclude from picks
    young = [t for t in scored if t[3] < 60]
    if young: scored = young
    if drift < -0.017:
        # zero-breakout week: empty unless a game projects far past the bar
        return [pid for pid, p, m, _ in scored if m > 1.2 and p >= 0.5][:10]
    if drift > 0.015: tau = 0.08
    elif drift > -0.005: tau = 0.12
    elif drift > -0.013: tau = 0.18
    else: tau = 0.30  # borderline zero/quiet: demand stronger evidence
    picks = [pid for pid, p, m, _ in scored[:10] if p >= tau]
    if len(picks) < 2:
        # a non-zero week always yields at least the two likeliest games:
        # an empty answer scores 0 whenever any breakout exists
        picks = [pid for pid, p, m, _ in scored[:2]]
    return picks

def main():
    load_model()
    if len(sys.argv) >= 3:
        jobs = [(sys.argv[1], sys.argv[2])]
    else:
        in_dir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
        out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
        jobs = [(os.path.join(in_dir, fn), os.path.join(out_dir, fn[:-3] + '.out'))
                for fn in sorted(os.listdir(in_dir)) if fn.endswith('.in')]
    for src, dst in jobs:
        with open(src, encoding='utf-8-sig') as fh:
            snap = json.load(fh)
        ranked = forecast(snap)
        os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
        with open(dst, 'w', encoding='utf-8') as fh:
            json.dump({'ranked': ranked}, fh)

if __name__ == '__main__':
    main()
