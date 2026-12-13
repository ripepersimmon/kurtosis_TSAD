import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import csv
import zlib
from multiprocessing import Pool

import numpy as np
import pandas as pd

import common
import kfusion

KEYS = ['VUS-PR', 'VUS-ROC', 'AUC-PR', 'AUC-ROC', 'Standard-F1', 'PA-F1', 'Event-based-F1', 'R-based-F1', 'Affiliation-F']


def scores(evidence, detector, fn, T):
    if detector == 'random':
        return {'random': np.random.RandomState(zlib.crc32(fn.encode())).rand(T).astype(np.float32).astype(float)}
    E = np.load(os.path.join(evidence, detector, fn.replace('.csv', '.npy'))).astype(np.float64)
    return {'native': E.mean(1), **{r: kfusion.fuse(E, r) for r in kfusion.RULES}}


def run(task):
    a, detector, fn = task
    from TSB_AD.evaluation.metrics import get_metrics
    from TSB_AD.utils.slidingWindows import find_length_rank
    data, label = common.load(a.data, fn)
    sw = find_length_rank(data[:, 0].reshape(-1, 1), rank=1)
    return detector, fn, {k: get_metrics(s, label, slidingWindow=sw) for k, s in scores(a.evidence, detector, fn, len(label)).items()}


if __name__ == '__main__':
    p = common.parser('Fuse channel-wise evidence and compute the TSB-AD metrics of every score.')
    p.add_argument('--detectors', default=','.join([*common.TABLE_DETECTORS.values(), 'random']))
    p.add_argument('--nproc', type=int, default=8)
    a = p.parse_args()
    os.makedirs(os.path.join(a.out, 'metrics'), exist_ok=True)
    fl = common.files(a)
    tasks = []
    for det in a.detectors.split(','):
        path = os.path.join(a.out, 'metrics', f'{det}.csv')
        done = set(pd.read_csv(path)['file']) if os.path.exists(path) else set()
        tasks += [(a, det, f) for f in fl if f not in done
                  and (det == 'random' or os.path.exists(os.path.join(a.evidence, det, f.replace('.csv', '.npy'))))]
    tasks.sort(key=lambda t: -os.path.getsize(os.path.join(a.data, t[2])))
    with Pool(a.nproc, maxtasksperchild=1) as pool:
        for i, (det, fn, res) in enumerate(pool.imap_unordered(run, tasks), 1):
            path = os.path.join(a.out, 'metrics', f'{det}.csv')
            new = not os.path.exists(path)
            with open(path, 'a', newline='') as f:
                w = csv.writer(f)
                if new:
                    w.writerow(['file', 'score', *KEYS])
                for s, m in res.items():
                    w.writerow([fn, s, *(m[k] for k in KEYS)])
            print(f'[{i}/{len(tasks)}] {det} {fn}', flush=True)
