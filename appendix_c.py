import os

import pandas as pd

import common

METRICS = ['VUS-ROC', 'AUC-PR', 'Standard-F1', 'R-based-F1', 'PA-F1', 'Affiliation-F']

if __name__ == '__main__':
    a = common.parser('Tables C.1 and C.2: additional metrics and the random-score reference.').parse_args()
    fl = common.files(a)
    rows, cells = [], []
    for name, det in common.TABLE_DETECTORS.items():
        row = dict(detector=name)
        for m in METRICS:
            u = common.metric(a.out, det, 'native', m).reindex(fl)
            k = common.metric(a.out, det, 'kurtosis', m).reindex(fl)
            ok = u.notna() & k.notna()
            d = (k - u)[ok]
            p = common.wilcoxon_p(d)
            row[m] = f'{d.mean():+.3f}' + ('*' if p < 0.05 else '')
            cells.append(dict(detector=name, metric=m, n=int(ok.sum()), delta=d.mean(), p=p,
                              excluded=' '.join(sorted(common.source(f) for f in ok.index[~ok.values]))))
        rows.append(row)
    C1 = pd.DataFrame(rows)
    C1.to_csv(os.path.join(a.out, 'table_c1.csv'), index=False)
    cells = pd.DataFrame(cells)
    cells.to_csv(os.path.join(a.out, 'table_c1_cells.csv'), index=False)
    print('Table C.1 (delta = kurtosis - native; * = Wilcoxon p < 0.05)')
    print(C1.to_string(index=False))
    for _, c in cells[cells.n < len(fl)].iterrows():
        print(f'  {c.detector} {c.metric}: n={c.n}, excluded series by source: {pd.Series(c.excluded.split()).value_counts().to_dict()}')

    rows = []
    for m in ('PA-F1', 'Affiliation-F'):
        rnd = common.metric(a.out, 'random', 'random', m).reindex(fl)
        frac, below = [], 0
        for det in common.TABLE_DETECTORS.values():
            b = common.metric(a.out, det, 'native', m).reindex(fl)
            ok = rnd.notna() & b.notna()
            frac.append((rnd[ok] >= b[ok]).mean())
            below += int(b[ok].mean() < rnd.mean())
        rows.append(dict(measure=m, random_mean=rnd.mean(), random_ge_baseline_pct_min=100 * min(frac),
                         random_ge_baseline_pct_max=100 * max(frac), detectors_with_mean_baseline_below_random=below))
    C2 = pd.DataFrame(rows)
    C2.to_csv(os.path.join(a.out, 'table_c2.csv'), index=False)
    print('\nTable C.2')
    print(C2.to_string(index=False, float_format='{:.3f}'.format))
