import os

import numpy as np
import pandas as pd

import common

RULES = ['kurtosis', 'uniform', 'max', 'top3', 'top10pct']

if __name__ == '__main__':
    a = common.parser('Table 2: channel-fusion rules on the same pooled evidence (VUS-PR).').parse_args()
    fl = common.files(a)
    V = {name: pd.DataFrame({r: common.metric(a.out, det, r).reindex(fl) for r in RULES}).dropna()
         for name, det in common.TABLE_DETECTORS.items()}
    names = list(V)
    means = pd.DataFrame({n: V[n].mean() for n in names})
    ranks = means.rank(ascending=False)
    summary, detail = [], []
    for r in RULES:
        row = dict(rule=r, mean_vus_pr=means.loc[r].mean(), avg_rank=ranks.loc[r].mean())
        if r != 'kurtosis':
            d = {n: V[n]['kurtosis'] - V[n][r] for n in names}
            p = [common.wilcoxon_p(d[n]) for n in names]
            ph = common.holm(p)
            pcb = [common.cluster_bootstrap_p(d[n].values, [common.source(f) for f in d[n].index]) for n in names]
            dm = np.array([d[n].mean() for n in names])
            sig = (ph < 0.05) | (np.array(pcb) < 0.05)
            row.update(kurt_wins=int((dm > 0).sum()), holm_sig=int(((dm > 0) & (ph < 0.05)).sum()),
                       boot_sig=int(((dm > 0) & (np.array(pcb) < 0.05)).sum()), alt_sig_better=int(((dm < 0) & sig).sum()))
            detail += [dict(rule=r, detector=n, delta=dm[i], p=p[i], p_holm=ph[i], p_cb=pcb[i]) for i, n in enumerate(names)]
        summary.append(row)
    S = pd.DataFrame(summary).sort_values('mean_vus_pr', ascending=False)
    S.to_csv(os.path.join(a.out, 'table2.csv'), index=False)
    D = pd.DataFrame(detail)
    D.to_csv(os.path.join(a.out, 'table2_per_detector.csv'), index=False)
    means.T.to_csv(os.path.join(a.out, 'table2_means.csv'))
    print(S.to_string(index=False, float_format='{:.3f}'.format))
    print()
    print(D.to_string(index=False, formatters={'delta': '{:+.3f}'.format, 'p': common.fmt_p, 'p_holm': common.fmt_p, 'p_cb': common.fmt_p}))
