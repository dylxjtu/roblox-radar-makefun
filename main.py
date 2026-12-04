#!/usr/bin/env python3
"""Undervisited Radar: predict which small Roblox games pass 100k visits in 30 days.

Model: ridge regression on log(30-day visit increment), fitted on the 12 public
practice snapshots (3,600+ labeled games). Features describe each game's recent
level vs the daily rate it needs, robust (Theil-Sen / spike-excluded) growth,
damped and persistence-decayed exponential projections of its final visits,
engagement (favorites share, session minutes), age, launch shape, and the
snapshot's platform drift (median growth of established games), which separates
viral / normal / quiet / zero-breakout weeks. A Platt map turns the projected
margin into a probability, rank-averaged with a logistic model on the same
features; picks are the top games clearing a week-dependent
probability bar, and a strongly negative platform drift (a zero-breakout week)
yields an empty list unless a game projects far past the bar.
Deterministic: no randomness, no wall clock.
"""
import json, math, os, statistics as st, sys

# Fitted on all 12 practice snapshots (ridge lambda=1.0); Platt (A,B) fitted on
# leave-one-snapshot-out margins. Feature order matches FEATS below.
W = YM = MU = SD = A = B = LW = LB = LMU = LSD = None  # loaded from model.json in main()
FEATS = ['lp50','lp72','lp100','lpersist','lflat','l3req','logl3','s','s5','acc','r2','incf','fav','sess','favs','logage','age60','spike','lastr','drift','sdrift','logv','isnew','nact','launchlvl','ramp','sraw','q','l3l7','bigdays','ts','srel','rampnew','logmax','firstday','newq','favnew']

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

def snapshot_drift(games):
    sl = []
    for g in games:
        if g['visits'] >= 25000:
            b, _ = slope_pts([(k, math.log(max(x, 1))) for k, x in enumerate(g['daily_visits'])])
            sl.append(b)
    return st.median(sl) if sl else 0.0

def game_feats(g, drift):
    dv = g['daily_visits']; v = g['visits']; age = g['days_since_release']
    L = len(dv); nact = min(age, L); act = dv[L-nact:]; sm = smooth(act)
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
    return dict(
        lp50=math.log(max(P(0.5),1)/100000), lp72=math.log(max(P(0.72),1)/100000), lp100=math.log(max(P(1.0),1)/100000),
        lpersist=math.log(max(v + l3*ps,1)/100000), lflat=math.log(max(v + 30*l3,1)/100000),
        l3req=math.log(max(l3/req, 1e-4)), logl3=math.log(max(l3, 1)),
        s=s_ex, s5=s5, acc=s_last-s_first, r2=r2, incf=incf,
        fav=fav, sess=sess, favs=fav*s_ex*10,
        logage=math.log(age), age60=1.0 if age >= 60 else 0.0,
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

def forecast(snap):
    games = snap['games']
    drift = snapshot_drift(games)
    scored = []
    for g in games:
        if g['visits'] >= 25000: continue
        f = game_feats(g, drift)
        x = [f[k] for k in FEATS]
        pred = YM + sum(W[j] * (x[j] - MU[j]) / SD[j] for j in range(len(W)))
        margin = math.log(max(g['visits'] + math.expm1(pred), 1) / 100000)
        p = 1 / (1 + math.exp(-max(-30, min(30, A * margin + B))))
        z = LB + sum(LW[j] * (x[j] - LMU[j]) / LSD[j] for j in range(len(LW)))
        p2 = 1 / (1 + math.exp(-max(-30, min(30, z))))
        scored.append([g['id'], p, margin, p2])
    # ensemble: rank by average of ridge-probability rank and logistic rank
    r1 = {t[0]: k for k, t in enumerate(sorted(scored, key=lambda t: (-t[1], t[0])))}
    r2 = {t[0]: k for k, t in enumerate(sorted(scored, key=lambda t: (-t[3], t[0])))}
    scored.sort(key=lambda t: (r1[t[0]] + r2[t[0]], t[0]))
    scored = [(t[0], t[1], t[2]) for t in scored]
    if drift < -0.017:
        # zero-breakout week: empty unless a game projects far past the bar
        strong = [pid for pid, p, m in scored if m > 1.2 and p >= 0.5]
        return strong[:10]
    tau = 0.10 if drift > 0.015 else (0.15 if drift > -0.005 else 0.25)
    return [pid for pid, p, m in scored[:10] if p >= tau]

def main():
    global W, MU, SD, YM, A, B, LW, LB, LMU, LSD
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, 'model.json')) as fh:
        m = json.load(fh)
    W, MU, SD, YM, A, B = m['w'], m['mu'], m['sd'], m['ym'], m['a'], m['b']
    LW, LB, LMU, LSD = m['lw'], m['lb'], m['lmu'], m['lsd']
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
