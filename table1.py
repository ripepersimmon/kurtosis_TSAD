import os

import pandas as pd

import common

if __name__ == '__main__':
    a = common.parser('Table 1: native score vs. kurtosis fusion (VUS-PR).').parse_args()
    fl = common.files(a)
    rows = []
    for name, det in common.TABLE_DETECTORS.items():
        u = common.metric(a.out, det, 'native').reindex(fl)
        k = common.metric(a.out, det, 'kurtosis').reindex(fl)
        ok = u.notna() & k.notna()
        d = (k - u)[ok]
        rows.append(dict(detector=name, n=int(ok.sum()), baseline=u[ok].mean(), kurtosis=k[ok].mean(), delta=d.mean(),
                         p=common.wilcoxon_p(d), p_cb=common.cluster_bootstrap_p(d.values, [common.source(f) for f in d.index])))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(a.out, 'table1.csv'), index=False)
    print(T.to_string(index=False, formatters={'baseline': '{:.3f}'.format, 'kurtosis': '{:.3f}'.format,
                                               'delta': '{:+.3f}'.format, 'p': common.fmt_p, 'p_cb': common.fmt_p}))
