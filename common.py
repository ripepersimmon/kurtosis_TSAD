import os
import argparse

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

SEED = 2024

TABLE_DETECTORS = {
    'CNN': 'CNN_nonorm',
    'LSTMAD': 'LSTMAD_nonorm',
    'StreamVAE': 'StreamVAE',
    'OmniAnomaly': 'OmniAnomaly',
    'TranAD': 'TranAD',
    'xLSTMAD': 'xLSTMAD',
    'TimesNet': 'TimesNet',
    'FITS': 'FITS',
    'USAD': 'USAD_nonorm',
    'AnomalyTransformer': 'AnomalyTransformer_nonorm',
}

FIGURE_DETECTORS = ['CNN_nonorm', 'LSTMAD_nonorm', 'TranAD_nonorm', 'StreamVAE', 'TimesNet_nonorm',
                    'OFA_nonorm', 'xLSTMAD', 'OmniAnomaly_nonorm', 'FITS', 'USAD_nonorm']


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--data', default='data/TSB-AD-M', help='directory with the TSB-AD-M csv files')
    p.add_argument('--file-list', default='data/TSB-AD-M-Eva.csv', help='TSB-AD-M Evaluation split file list')
    p.add_argument('--evidence', default='evidence', help='channel-wise evidence: <evidence>/<detector>/<file>.npy')
    p.add_argument('--out', default='results', help='output directory')
    return p


def files(a):
    return [f for f in pd.read_csv(a.file_list)['file_name'] if os.path.exists(os.path.join(a.data, f))]


def load(data_dir, fn):
    df = pd.read_csv(os.path.join(data_dir, fn)).dropna()
    return df.iloc[:, :-1].values.astype(float), df['Label'].astype(int).to_numpy()


def train_index(fn):
    return int(fn.split('.')[0].split('_')[-3])


def source(fn):
    return fn.split('_')[1]


def metric(out, detector, score, name='VUS-PR'):
    d = pd.read_csv(os.path.join(out, 'metrics', f'{detector}.csv'))
    return d[d['score'] == score].drop_duplicates('file').set_index('file')[name]


def wilcoxon_p(d):
    d = np.asarray(d, float)
    return float(wilcoxon(d)[1]) if np.any(d != 0) else 1.0


def cluster_bootstrap_p(d, src, B=20000, seed=0):
    srcs, g = np.unique(src, return_inverse=True)
    tot, n = np.bincount(g, weights=d), np.bincount(g)
    pick = np.random.RandomState(seed).randint(0, len(srcs), (B, len(srcs)))
    cnt = np.stack([np.bincount(r, minlength=len(srcs)) for r in pick])
    m = (cnt @ tot) / (cnt @ n)
    return min(1.0, 2 * min((m <= 0).mean(), (m >= 0).mean()))


def holm(ps):
    ps = np.asarray(ps, float)
    adj, run = np.empty(len(ps)), 0.0
    for i, j in enumerate(np.argsort(ps)):
        run = max(run, min(1.0, (len(ps) - i) * ps[j]))
        adj[j] = run
    return adj


def fmt_p(p):
    return '<0.001' if p < 0.001 else f'{p:.3f}'
