import os
import json
import argparse

import numpy as np
from scipy.stats import kurtosis

from kfusion import EPS, kurtosis_weights

C0, K, P, DELTA, T0 = 30, 2, 0.05, 3.0, 20000


def gamma2(p, delta, sigma0=1.0):
    a = p * (1 - p)
    return a * delta ** 4 * (1 - 6 * a) / (sigma0 ** 2 + a * delta ** 2) ** 2


def sample(rng, C, T=T0, p=P):
    y = rng.random(T) < p
    E = rng.normal(0.0, 1.0, (T, C))
    E[np.ix_(y, np.arange(K))] += DELTA
    return E, y


def sep(w, E, y):
    s = E @ w
    return (s[y].mean() - s[~y].mean()) / s[~y].std()


def uniform(C):
    return np.full(C, 1 / C)


def oracle(C):
    w = np.zeros(C)
    w[:K] = 1 / K
    return w


def population(C):
    w = np.r_[np.full(K, np.sqrt(gamma2(P, DELTA)) + EPS), np.full(C - K, EPS)]
    return w / w.sum()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Appendix B: Monte Carlo verification of the theoretical analysis.')
    p.add_argument('--out', default='results')
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R = {}

    u, v = np.sqrt(gamma2(P, DELTA)) + EPS, EPS
    R['closed_form'] = dict(gamma2=gamma2(P, DELTA), D_unif=DELTA * K / np.sqrt(C0), D_kurt=DELTA * K * u / np.sqrt(K * u * u + (C0 - K) * v * v),
                            D_oracle=DELTA * np.sqrt(K), mass_unif=K / C0, mass_kurt=K * u / (K * u + (C0 - K) * v))
    rng = np.random.default_rng(0)
    E, y = sample(rng, C0)
    wk = kurtosis_weights(E)
    R['simulation_seed0'] = dict(D_unif=sep(uniform(C0), E, y), D_oracle=sep(oracle(C0), E, y), D_kurt_population=sep(population(C0), E, y),
                                 D_kurt_estimated=sep(wk, E, y), mass_unif=K / C0, mass_kurt_population=population(C0)[:K].sum(),
                                 mass_kurt_estimated=wk[:K].sum())

    R['oracle_over_uniform'] = {}
    for C in [4, 8, 16, 32, 64, 128]:
        E, y = sample(rng, C)
        R['oracle_over_uniform'][C] = dict(simulated=sep(oracle(C), E, y) / sep(uniform(C), E, y), theory=np.sqrt(C / K))

    R['kurtosis_gain_vs_C'] = {}
    for C in [2, 4, 8, 16, 32, 64, 128]:
        du, dk = [], []
        for s in range(5):
            E, y = sample(np.random.default_rng(s), C)
            du.append(sep(uniform(C), E, y))
            dk.append(sep(kurtosis_weights(E), E, y))
        R['kurtosis_gain_vs_C'][C] = dict(D_unif=np.mean(du), D_kurt=np.mean(dk), gain=np.mean(dk) - np.mean(du))

    rng = np.random.default_rng(0)
    T = 2_000_000
    R['lemma1'] = []
    for p_ in [0.02, 0.05, 0.10, 0.20]:
        for d in [2.0, 3.0, 5.0]:
            yy = rng.random(T) < p_
            e = rng.normal(0, 1, T)
            e[yy] += d
            R['lemma1'].append(dict(p=p_, delta=d, closed_form=gamma2(p_, d), simulated=kurtosis(e, fisher=True)))
    R['lemma1_normal_channel'] = kurtosis(rng.normal(0, 1, T), fisher=True)

    R['estimation_noise'] = {}
    for T, reps in [(20000, 200), (100000, 100), (2000000, 10)]:
        rows = []
        for r in range(reps):
            E, y = sample(np.random.default_rng(1000 + r), C0, T)
            kh = np.nan_to_num(kurtosis(E, axis=0, fisher=True))
            rows.append([sep(kurtosis_weights(E), E, y), sep(population(C0), E, y), (kh[K:] > 0).mean(),
                         (np.clip(kh[K:], 0, None) ** 0.5 + EPS).mean() / EPS])
        m = np.mean(rows, 0)
        R['estimation_noise'][T] = dict(replications=reps, D_kurt_estimated=m[0], D_kurt_population=m[1],
                                        unaffected_frac_positive_kurtosis=m[2], unaffected_mean_weight_over_eps=m[3])

    json.dump(R, open(os.path.join(a.out, 'appendix_b.json'), 'w'), indent=1, default=float)
    print(json.dumps(R, indent=1, default=float))
