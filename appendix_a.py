import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import json
from multiprocessing import Pool

import numpy as np
import pandas as pd

import common

OLD_ALIGNMENT_SHIFT = {'FITS': 99, 'TimesNet': 31, 'TranAD': 9}


def old_alignment(task):
    a, det, fn = task
    from TSB_AD.evaluation.metrics import get_metrics
    from TSB_AD.utils.slidingWindows import find_length_rank
    data, label = common.load(a.data, fn)
    s = np.load(os.path.join(a.evidence, det, fn.replace('.csv', '.npy'))).astype(np.float64).mean(1)
    s = s[np.minimum(np.arange(len(s)) + OLD_ALIGNMENT_SHIFT[det], len(s) - 1)]
    return det, get_metrics(s, label, slidingWindow=find_length_rank(data[:, 0].reshape(-1, 1), rank=1))['VUS-PR']


if __name__ == '__main__':
    p = common.parser('Appendix A.2: old-alignment re-scoring of native scores and the extraction check.')
    p.add_argument('--nproc', type=int, default=8)
    a = p.parse_args()
    fl = common.files(a)
    tasks = [(a, d, f) for d in OLD_ALIGNMENT_SHIFT for f in fl]
    tasks.sort(key=lambda t: -os.path.getsize(os.path.join(a.data, t[2])))
    with Pool(a.nproc, maxtasksperchild=1) as pool:
        R = pd.DataFrame(pool.imap_unordered(old_alignment, tasks), columns=['det', 'vus_pr'])
    S = dict(old_alignment={d: dict(shift=OLD_ALIGNMENT_SHIFT[d], files=int((R.det == d).sum()), mean_vus_pr=R.vus_pr[R.det == d].mean())
                            for d in OLD_ALIGNMENT_SHIFT})
    S['extraction_check'] = {}
    for det in sorted(os.listdir(a.evidence)):
        path = os.path.join(a.evidence, det, 'native_check.csv')
        if os.path.exists(path):
            x = pd.read_csv(path).drop_duplicates('file', keep='last')['rel_maxdiff']
            S['extraction_check'][det] = dict(files=len(x), median=x.median(), max=x.max())
    os.makedirs(a.out, exist_ok=True)
    json.dump(S, open(os.path.join(a.out, 'appendix_a.json'), 'w'), indent=1, default=float)
    print(json.dumps(S, indent=1, default=float))
