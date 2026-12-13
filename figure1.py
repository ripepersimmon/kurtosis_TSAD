import os
import glob
import json
from multiprocessing import Pool

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import fisher_exact, kurtosis, norm, rankdata, spearmanr
from sklearn.metrics import roc_auc_score

import common
import kfusion

W = kfusion.W
EDGES = np.linspace(0, 1, 6)
NULL_SHIFTS = 200
AUROC_DETECTOR = 'CNN_nonorm'


def window_labels(lb, starts):
    cs = np.concatenate([[0], np.cumsum(lb)])
    return (cs[starts + W] - cs[starts]) > 0


def events(lb):
    ev = np.diff(np.concatenate([[0], lb, [0]]))
    return zip(np.where(ev == 1)[0], np.where(ev == -1)[0])


def dprime(auc):
    return np.sqrt(2) * norm.ppf(np.clip(auc, 1e-4, 1 - 1e-4))


def q_rank(R, Y):
    n1 = Y.sum(1)
    n0 = Y.shape[1] - n1
    return dprime((Y @ R - (n1 * (n1 + 1) / 2)[:, None]) / (n1 * n0)[:, None])


def null_labels(lb, starts, rng):
    T = len(lb)
    lo = min(T // 2, max(2 * W, max(b - a for a, b in events(lb)) + W))
    if T - lo <= lo:
        return None
    Y = np.stack([window_labels(np.roll(lb, s), starts) for s in rng.integers(lo, T - lo + 1, NULL_SHIFTS)]).astype(float)
    n1 = Y.sum(1)
    keep = (n1 >= 2) & (Y.shape[1] - n1 >= 2)
    return Y[keep] if keep.sum() >= 20 else None


def separation(s, y):
    try:
        return float(dprime(roc_auc_score(y, s)))
    except ValueError:
        return np.nan


def smd_segments(smd_dir, data_dir, fl):
    orig = {os.path.basename(f)[:-4]: np.loadtxt(f, dtype=int) for f in glob.glob(os.path.join(smd_dir, 'test_label', '*.txt'))}
    out = {}
    for fn in [f for f in fl if '_SMD_' in f]:
        lb = common.load(data_dir, fn)[1]
        T = len(lb)
        hits = [(m, off) for m, o in orig.items() if len(o) >= T for off in range(len(o) - T + 1)
                if o[off] == lb[0] and (o[off:off + T] == lb).all()]
        assert len(hits) == 1, (fn, hits)
        machine, off = hits[0]
        seg = []
        for line in open(os.path.join(smd_dir, 'interpretation_label', machine + '.txt')).read().split():
            rng, dims = line.split(':')
            a, b = (int(x) - off for x in rng.split('-'))
            if b >= 0 and a < T:
                seg.append((max(a, 0), min(b, T - 1), {int(x) - 1 for x in dims.split(',')}))
        out[fn] = seg
    return out


def annotated(seg, a, b):
    S = [d for s0, s1, d in seg if s0 < b and s1 >= a]
    return set().union(*S) if S else None


def analyze(task):
    a, det, fn, seg = task
    lb = common.load(a.data, fn)[1]
    ti = common.train_index(fn)
    cm, starts = kfusion.pool(np.load(os.path.join(a.evidence, det, fn.replace('.csv', '.npy'))))
    wk = kfusion.kurtosis_weights(cm)
    y = window_labels(lb, starts)
    dom = starts >= ti
    if y[dom].sum() < 2 or (~y[dom]).sum() < 10:
        return None
    sd = cm[dom].std(0)
    live = sd > 1e-12 * sd.max()
    R = rankdata(cm[dom][:, live], axis=0)
    q = q_rank(R, y[dom][None].astype(float))[0]
    Yn = null_labels(lb[ti:], starts[dom] - ti, np.random.default_rng(0))
    k = np.nan_to_num(kurtosis(cm[:, live], axis=0, fisher=True), nan=0.0)
    out = dict(det=det, fn=fn, k=k, informative=None if Yn is None else q > np.percentile(q_rank(R, Yn), 95, axis=0))
    if seg is None:
        return out
    C, CL = cm.shape[1], int(live.sum())
    U, rows = np.zeros(C, bool), []
    for ea, eb in events(lb):
        S = annotated(seg, ea, eb)
        if S is None:
            continue
        Sm = np.zeros(C, bool)
        Sm[list(S)] = True
        Sm &= live
        U |= Sm
        pos, neg = dom & (starts < eb) & (starts + W > ea), dom & ~y
        if not Sm.any() or Sm.sum() == CL or pos.sum() < 2 or neg.sum() < 10:
            continue
        K = int(Sm.sum())
        m = pos | neg
        X, yy = cm[m].astype(np.float32).astype(np.float64), pos[m]
        rows.append(dict(det=det, fn=fn, a=ea, b=eb, K=K, C=CL, u=wk[Sm].mean(), v=wk[live & ~Sm].mean(),
                         D_unif=separation(X @ (live / CL), yy), D_kurt=separation(X @ wk, yy), D_S=separation(X @ (Sm / K), yy)))
    out['events'] = rows
    out['auroc'] = roc_auc_score(U[live], k) if 0 < U[live].sum() < CL else np.nan
    return out


def window_contamination(task):
    a, fn = task
    lb = common.load(a.data, fn)[1]
    return window_labels(lb, np.arange(0, len(lb) - W + 1, kfusion.STRIDE)).mean()


def smd_event_counts(task):
    a, fn, seg = task
    lb = common.load(a.data, fn)[1]
    starts = np.arange(0, len(lb) - W + 1, kfusion.STRIDE)
    y, dom = window_labels(lb, starts), starts >= common.train_index(fn)
    n_ann = n_ok = 0
    for ea, eb in events(lb):
        if annotated(seg, ea, eb) is None:
            continue
        n_ann += 1
        n_ok += int((dom & (starts < eb) & (starts + W > ea)).sum() >= 2 and (dom & ~y).sum() >= 10)
    return n_ann, n_ok


def band(A):
    A = np.asarray(A)
    return A.mean(0), np.percentile(A, 25, axis=0), np.percentile(A, 75, axis=0)


def quintile_shares(res, dets, cmin, rng, B=1000):
    rows = {d: [] for d in dets}
    for r in res:
        if r['informative'] is None:
            continue
        C, K = len(r['k']), int(r['informative'].sum())
        if not 0 < K < C or C < cmin:
            continue
        rank = (np.argsort(np.argsort(r['k'])) + 0.5) / C
        rows[r['det']].append((common.source(r['fn']), np.histogram(rank[r['informative']], bins=EDGES)[0] / K,
                               np.histogram(rank, bins=EDGES)[0] / C))
    O = np.array([np.mean([o for _, o, _ in rows[d]], 0) for d in dets])
    N = np.array([np.mean([n for _, _, n in rows[d]], 0) for d in dets])
    srcs = sorted({s for d in dets for s, _, _ in rows[d]})
    bt = []
    for _ in range(B):
        s = rng.choice(srcs, len(srcs))
        w = {u: (s == u).sum() for u in srcs}
        ex = []
        for d in dets:
            xs = [o - n for src, o, n in rows[d] for _ in range(w[src])]
            if xs:
                ex.append(np.mean(xs, 0))
        bt.append(np.mean(ex, 0))
    lo, hi = np.percentile(bt, [2.5, 97.5], axis=0)
    return O, dict(series_per_detector=dict(zip(dets, [len(rows[d]) for d in dets])), share_mean=O.mean(0).tolist(),
                   share_expected=N.mean(0).tolist(), excess=(O - N).mean(0).tolist(), excess_ci95=[lo.tolist(), hi.tolist()])


def plot(path, A, B, Cc):
    plt.rcParams.update({'font.size': 7.5, 'font.family': 'DejaVu Sans', 'axes.linewidth': 0.6, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                         'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5})
    muted, grid, ink = '#8a8a8a', '#dddddd', '#222222'
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.2, 2.9), gridspec_kw=dict(wspace=0.28, left=0.07, right=0.99, top=0.80, bottom=0.2))
    for ax in (ax1, ax2, ax3):
        ax.set_box_aspect(1)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.grid(color=grid, lw=0.5)
        ax.set_axisbelow(True)

    x, (m, lo, hi) = A
    xx = np.geomspace(1.5, 30, 100)
    ax1.plot(xx, np.sqrt(xx), color=muted, lw=0.9, ls='--', zorder=2)
    ax1.fill_between(x, lo, hi, color=ink, alpha=0.13, lw=0, zorder=1)
    ax1.plot(x, m, 'o-', color=ink, ms=3.8, lw=1.7, zorder=4)
    ax1.set_xscale('log')
    ax1.set_yscale('log')
    ax1.set_xlim(1.6, 30)
    ax1.set_ylim(0.85, 6)
    ax1.set_xticks([2, 5, 10, 20])
    ax1.set_xticklabels(['2', '5', '10', '20'])
    ax1.set_yticks([1, 2, 3, 5])
    ax1.set_yticklabels(['1', '2', '3', '5'])
    ax1.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax1.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax1.set_xlabel('True $C/K$ of the event', labelpad=3)
    ax1.set_ylabel('$D_S\\,/\\,D_{\\rm unif}$', labelpad=2)
    ax1.text(20, np.sqrt(20) * 1.12, 'Idealized $\\sqrt{C/K}$', ha='right', va='bottom', fontsize=6.5, color=muted)
    ax1.text(x[-1], m[-1] * 0.8, 'observed', ha='right', va='top', fontsize=6.5, color=ink)
    ax1.set_title('(a) Proposition 1\nDilution grows\nwith true $C/K$', loc='left', fontsize=7.2, fontweight='bold', pad=6)

    m, lo, hi = B
    xb = (EDGES[:-1] + EDGES[1:]) / 2
    ax2.axhline(0.2, color=muted, lw=0.9, ls='--', zorder=2)
    ax2.fill_between(xb, lo, hi, color=ink, alpha=0.13, lw=0, zorder=1)
    ax2.plot(xb, m, 'o-', color=ink, ms=3.8, lw=1.7, zorder=4)
    ax2.set_xlim(0, 1)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(['Q1\nlowest', 'Q2', 'Q3', 'Q4', 'Q5\nhighest'])
    ax2.set_ylim(0, 0.5)
    ax2.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax2.set_xlabel('Within-file $\\kappa_j$ quintile', labelpad=2)
    ax2.set_ylabel('Share of informative channels\nin the quintile', labelpad=2)
    ax2.text(0.98, 0.205, 'chance', ha='right', va='bottom', fontsize=6.2, color=muted)
    ax2.set_title('(b) Lemma 1\nInformative channels concentrate\nat high kurtosis', loc='left', fontsize=7.2, fontweight='bold', pad=6)

    x, (m, lo, hi) = Cc
    ax3.axvline(0, color=muted, lw=0.9, ls='--', zorder=2)
    ax3.axhline(0.5, color=grid, lw=0.8, zorder=1)
    ax3.fill_between(x, lo, hi, color=ink, alpha=0.13, lw=0, zorder=1)
    ax3.plot(x, m, 'o-', color=ink, ms=3.8, lw=1.7, zorder=4)
    ax3.set_xlim(-1.6, 1.6)
    ax3.set_xticks([-1, 0, 1])
    ax3.set_xticklabels(['½×', 'equal', '2×'])
    ax3.set_ylim(0, 1)
    ax3.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax3.set_yticklabels(['0', '0.25', '0.5', '0.75', '1'])
    ax3.set_xlabel('Weight on anomalous channels\nrelative to the rest', labelpad=2)
    ax3.set_ylabel('$P(D_{\\rm kurt}>D_{\\rm unif})$ over SMD events', labelpad=2)
    ax3.set_title('(c) Proposition 2\nKurtosis helps more as\nanomalous channels weigh more', loc='left', fontsize=7.2, fontweight='bold', pad=6)
    fig.savefig(path + '.pdf')
    fig.savefig(path + '.png', dpi=300)


if __name__ == '__main__':
    p = common.parser('Figure 1 and the mechanism statistics of Section 6.3.')
    p.add_argument('--smd', default='data/SMD', help='OmniAnomaly ServerMachineDataset interpretation_label/ and test_label/')
    p.add_argument('--detectors', default=','.join(common.FIGURE_DETECTORS))
    p.add_argument('--nproc', type=int, default=8)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dets = a.detectors.split(',')
    fl = common.files(a)
    seg = smd_segments(a.smd, a.data, fl)
    tasks = [(a, d, f, seg.get(f)) for d in dets for f in fl if os.path.exists(os.path.join(a.evidence, d, f.replace('.csv', '.npy')))]
    with Pool(a.nproc) as pool:
        res = [r for r in pool.imap_unordered(analyze, tasks, chunksize=2) if r is not None]
        p_win = np.array(pool.map(window_contamination, [(a, f) for f in fl]))
        n_ev = np.array(pool.map(smd_event_counts, [(a, f, s) for f, s in seg.items()])).sum(0)
    res.sort(key=lambda r: (dets.index(r['det']), r['fn']))
    UV = pd.DataFrame([e for r in res for e in r.get('events', [])])
    S = dict(series=len(fl), series_window_contamination_below_0211=int((p_win < 0.211).sum()),
             smd_files=len(seg), smd_annotated_events=int(n_ev[0]), smd_events_with_enough_windows=int(n_ev[1]))

    rng = np.random.default_rng(common.SEED)
    t = UV[(UV.D_unif >= 0.2) & (UV.D_S > 0)].assign(ck=lambda d: d.C / d.K, rS=lambda d: d.D_S / d.D_unif)
    ev = UV.drop_duplicates(['fn', 'a', 'b'])
    smd_files = sorted(UV.fn.unique())
    rho = {d: spearmanr(g.ck, g.rS).correlation for d, g in t.groupby('det')}
    G = {f: t[t.fn == f] for f in smd_files}
    bs = []
    for _ in range(5000):
        bt = pd.concat([G[f] for f in rng.choice(smd_files, len(smd_files))])
        bs.append(np.nanmean([spearmanr(g.ck, g.rS).correlation for _, g in bt.groupby('det') if len(g) > 5]))
    S['a'] = dict(events=len(ev), K_range=[int(ev.K.min()), int(ev.K.max())], CK_range=[float((ev.C / ev.K).min()), float((ev.C / ev.K).max())],
                  events_per_detector=t.groupby('det').size().to_dict(), spearman=rho, spearman_mean=float(np.nanmean(list(rho.values()))),
                  spearman_mean_ci95=np.nanpercentile(bs, [2.5, 97.5]).tolist())
    Ga = t.assign(q=pd.qcut(t.ck, 5, labels=False)).groupby(['det', 'q'])[['ck', 'rS']].median().unstack('q')
    panel_a = (band(Ga['ck'])[0], band(Ga['rS']))

    O, S['b'] = quintile_shares(res, dets, 2, rng)
    S['b_C_ge_5'] = quintile_shares(res, dets, 5, rng)[1]
    panel_b = band(O)
    smd_auroc = np.array([r['auroc'] for r in res if r['det'] == AUROC_DETECTOR and 'auroc' in r and np.isfinite(r['auroc'])])
    S['smd_kurtosis_auroc'] = dict(detector=AUROC_DETECTOR, files=len(smd_auroc), mean=float(smd_auroc.mean()), above_chance=int((smd_auroc > 0.5).sum()))

    UV['hi'], UV['win'] = UV.u > UV.v, UV.D_kurt > UV.D_unif
    rows = []
    for d in dets:
        g = UV[UV.det == d]
        tb = [[(g.hi & g.win).sum(), (g.hi & ~g.win).sum()], [(~g.hi & g.win).sum(), (~g.hi & ~g.win).sum()]]
        rows.append(dict(det=d, n=len(g), n_lo=int((~g.hi).sum()), n_hi=int(g.hi.sum()), P_lo=g.win[~g.hi].mean(), P_hi=g.win[g.hi].mean(),
                         fisher_p=float(fisher_exact(tb)[1])))
    CC = pd.DataFrame(rows)

    def diff(df):
        return np.mean([g.win[g.hi].mean() - g.win[~g.hi].mean() for d in dets for g in [df[df.det == d]] if g.hi.any() and (~g.hi).any()])

    GU = {f: UV[UV.fn == f] for f in smd_files}
    bt = [diff(pd.concat([GU[f] for f in rng.choice(smd_files, len(smd_files))])) for _ in range(5000)]
    UV['lr'] = np.log2(UV.u / UV.v)
    Gc = UV.assign(cq=pd.qcut(UV.lr, 5, labels=False)).groupby(['det', 'cq']).agg(x=('lr', 'median'), p=('win', 'mean')).unstack('cq')
    panel_c = (Gc['x'].mean().values, band(Gc['p']))
    S['c'] = dict(per_detector=CC.to_dict('records'), n_rise=int((CC.P_hi > CC.P_lo).sum()), n_fisher_sig=int((CC.fisher_p < 0.05).sum()),
                  mean_P_lo=CC.P_lo.mean(), mean_P_hi=CC.P_hi.mean(), mean_diff=float(diff(UV)),
                  mean_diff_ci95=np.percentile(bt, [2.5, 97.5]).tolist(), quintile_weight_ratio=(2 ** Gc['x'].mean()).tolist(),
                  quintile_P_mean=Gc['p'].mean().tolist())

    plot(os.path.join(a.out, 'figure1'), panel_a, panel_b, panel_c)
    UV.to_csv(os.path.join(a.out, 'figure1_smd_events.csv'), index=False)
    json.dump(S, open(os.path.join(a.out, 'figure1_stats.json'), 'w'), indent=1, default=float)
    print(json.dumps(S, indent=1, default=lambda v: round(float(v), 4)))
