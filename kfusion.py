import numpy as np
from scipy.stats import kurtosis

W, STRIDE, EPS = 100, 10, 0.05


def pool(E, W=W, stride=STRIDE):
    E = np.nan_to_num(np.asarray(E, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    T, C = E.shape
    cs = np.vstack([np.zeros((1, C)), np.cumsum(E, axis=0)])
    starts = np.arange(0, T - W + 1, stride)
    return (cs[starts + W] - cs[starts]) / W, starts


def kurtosis_weights(cm, eps=EPS):
    k = np.nan_to_num(kurtosis(cm, axis=0, fisher=True), nan=0.0)
    w = np.clip(k, 0, None) ** 0.5 + eps
    return w / w.sum()


def unpool(s, starts, T, W=W):
    sc, cnt = np.zeros(T), np.zeros(T)
    for i, v in zip(starts, s):
        sc[i:i + W] += v
        cnt[i:i + W] += 1
    return np.nan_to_num(sc / np.maximum(cnt, 1), nan=0.0, posinf=0.0, neginf=0.0)


def _top(cm, k):
    return np.sort(cm, axis=1)[:, -k:].mean(1)


RULES = {
    'kurtosis': lambda cm: (cm * kurtosis_weights(cm)).sum(1),
    'uniform': lambda cm: cm.mean(1),
    'max': lambda cm: cm.max(1),
    'top3': lambda cm: _top(cm, min(3, cm.shape[1])),
    'top10pct': lambda cm: _top(cm, max(1, int(np.ceil(0.1 * cm.shape[1])))),
}


def fuse(E, rule='kurtosis', W=W, stride=STRIDE):
    cm, starts = pool(E, W, stride)
    return unpool(RULES[rule](cm), starts, len(E), W)
