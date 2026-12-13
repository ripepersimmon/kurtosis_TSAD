import os
import json
from multiprocessing import Pool

import numpy as np
import pandas as pd

import common
import figure1

B = 5000
GROUPS = ['sparse', 'mid', 'dense']


def pair(task):
    r = figure1.analyze(task)
    if r is None or r['informative'] is None:
        return None
    return dict(det=r['det'], fn=r['fn'], src=common.source(r['fn']), C=len(r['k']), K=int(r['informative'].sum()))


def assign(df):
    out = []
    for _, g in df.groupby('det'):
        e1, e2 = g.frac.quantile([1 / 3, 2 / 3]).values
        b = np.where(g.frac <= e1, 'sparse', np.where(g.frac <= e2, 'mid', 'dense'))
        if not (b == 'dense').any():
            b = np.where(g.frac <= e1, 'sparse', np.where(g.frac < e2, 'mid', 'dense'))
        out.append(g.assign(grp=b))
    return pd.concat(out)


def group_means(df, grp):
    return df[df.grp == grp].groupby('det').gain.mean()


def difference(df):
    return (group_means(df, 'sparse') - group_means(df, 'dense')).dropna()


def bootstrap(df, stat):
    src = np.unique(df.src)
    by = {s: df[df.src == s] for s in src}
    rng = np.random.default_rng(0)
    v = [stat(pd.concat([by[s] for s in rng.choice(src, len(src), replace=True)])) for _ in range(B)]
    return np.nanpercentile(v, [2.5, 97.5]).tolist()


def summary(df, grp):
    sub = df[df.grp == grp]
    m = group_means(df, grp)
    return dict(pairs=len(sub), series=sub.fn.nunique(), median_frac=sub.frac.median(), mean=m.mean(),
                ci95=bootstrap(sub, lambda x: group_means(x, grp).mean()), win_rate=(sub.gain > 0).mean(),
                detectors_positive=int((m > 0).sum()))


if __name__ == '__main__':
    p = common.parser('Section 6.3.3: kurtosis-over-uniform gain by informative-channel sparsity.')
    p.add_argument('--nproc', type=int, default=8)
    a = p.parse_args()
    fl = common.files(a)
    dets = list(common.TABLE_DETECTORS.values())
    tasks = [(a, d, f, None) for d in dets for f in fl if os.path.exists(os.path.join(a.evidence, d, f.replace('.csv', '.npy')))]
    with Pool(a.nproc) as pool:
        P = pd.DataFrame([r for r in pool.imap(pair, tasks, chunksize=2) if r is not None])
    gain = {d: (common.metric(a.out, d, 'kurtosis') - common.metric(a.out, d, 'uniform')).dropna() for d in dets}
    P = P[[fn in gain[d].index for d, fn in zip(P.det, P.fn)]]
    P = P.assign(frac=P.K / P.C, gain=[gain[d][fn] for d, fn in zip(P.det, P.fn)])
    E = P[(P.C >= 5) & (P.K >= 1)]
    Z = P[(P.C >= 5) & (P.K == 0)].assign(grp='K0')
    A = assign(E)
    d = difference(A)
    loso = []
    for s in sorted(E.src.unique()):
        Ai = assign(E[E.src != s])
        loso.append(dict(source=s, pairs=int((E.src == s).sum()), sparse=group_means(Ai, 'sparse').mean(), difference=difference(Ai).mean()))
    S = dict(pairs=len(E), series=E.fn.nunique(), sources=E.src.nunique(), pairs_K0=len(Z),
             groups={g: summary(A, g) for g in GROUPS}, K0=summary(Z, 'K0'),
             sparse_minus_dense=dict(mean=d.mean(), ci95=bootstrap(A, lambda x: difference(x).mean()),
                                     detectors_positive=int((d > 0).sum()), detectors=len(d), per_detector=d.to_dict()),
             loso=loso, loso_min_sparse=min(r['sparse'] for r in loso), loso_min_difference=min(r['difference'] for r in loso))
    os.makedirs(a.out, exist_ok=True)
    P.to_csv(os.path.join(a.out, 'sparsity_pairs.csv'), index=False)
    json.dump(S, open(os.path.join(a.out, 'sparsity.json'), 'w'), indent=1, default=float)
    print(json.dumps(S, indent=1, default=lambda v: round(float(v), 4)))
