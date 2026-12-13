# Channel-wise anomaly evidence of TSB-AD detectors.
# The scoring code below is adapted from the decision_function methods of TSB-AD
# (https://github.com/TheDatumOrg/TSB-AD, commit e0975a5f7d3e65ab77e9fab24d1b5b51acda8f48),
# licensed under the Apache License 2.0 (see LICENSE-TSB-AD).
# Modification: each detector's native score is computed without its final reduction over channels.
import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import math
import random
import importlib
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from TSB_AD.utils.dataset import ForecastDataset, ReconstructDataset

import common

DETECTORS = ['CNN_nonorm', 'LSTMAD_nonorm', 'StreamVAE', 'OmniAnomaly', 'TranAD', 'xLSTMAD', 'TimesNet', 'FITS', 'USAD_nonorm',
             'AnomalyTransformer_nonorm', 'TranAD_nonorm', 'TimesNet_nonorm', 'OFA_nonorm', 'OmniAnomaly_nonorm']
FORECAST = ('CNN', 'LSTMAD')
CENTER_PAD = ('USAD', 'StreamVAE', 'TimesNet', 'FITS')


def _generate_samples_allow_empty(self, _orig=ForecastDataset._generate_samples):
    if self.sample_num == 0:
        d = self.data.shape[1]
        return torch.zeros((0, self.window_size, d)), torch.zeros((0, self.pred_len, d))
    return _orig(self)


ForecastDataset._generate_samples = _generate_samples_allow_empty


def seed_all(seed=common.SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def disable_internal_normalization(algo):
    module = importlib.import_module(f'TSB_AD.models.{algo}')
    name = 'ForecastDataset' if algo in FORECAST else 'ReconstructDataset'
    base = getattr(module, name)

    class NoNorm(base):
        def __init__(self, *args, **kwargs):
            kwargs['normalize'] = False
            super().__init__(*args, **kwargs)

    setattr(module, name, NoNorm)
    return NoNorm


def build(algo, hp, feats):
    M = importlib.import_module(f'TSB_AD.models.{algo}')
    if algo == 'CNN':
        return M.CNN(window_size=hp['window_size'], num_channel=hp['num_channel'], feats=feats, lr=hp.get('lr', 0.0008), batch_size=128)
    if algo == 'LSTMAD':
        return M.LSTMAD(window_size=hp['window_size'], pred_len=1, lr=hp['lr'], feats=feats, batch_size=128)
    if algo in ('USAD', 'TranAD', 'OmniAnomaly'):
        return getattr(M, algo)(win_size=hp['win_size'], feats=feats, lr=hp['lr'])
    if algo == 'StreamVAE':
        return M.StreamVAE(win_size=hp['win_size'], feats=feats, latent_dim=hp['latent_dim'], batch_size=hp['batch_size'], epochs=hp['epochs'],
                           patience=hp['patience'], lr=hp['lr'], validation_size=hp['validation_size'], target_kl=hp['target_kl'],
                           event_l1_weight=hp['event_l1_weight'])
    if algo == 'TimesNet':
        return M.TimesNet(win_size=hp['win_size'], enc_in=feats, lr=hp['lr'], epochs=50)
    if algo == 'FITS':
        return M.FITS(win_size=hp['win_size'], input_c=feats, lr=hp['lr'], batch_size=128)
    if algo == 'OFA':
        return M.OFA(win_size=hp['win_size'], enc_in=feats, epochs=10, batch_size=hp.get('batch_size', 64))
    if algo == 'AnomalyTransformer':
        return M.AnomalyTransformer(win_size=hp['win_size'], input_c=feats, lr=hp['lr'], batch_size=128)
    if algo == 'xLSTMAD':
        model = M.xLSTMADModule(embedding_dim=hp['embedding_dim'], window_size=hp['window_size'], lr=hp['lr'], features_no=feats)
        return M.xLSTMAD(model=model, window_size=hp['window_size'], batch_size=hp.get('batch_size', 32))
    raise ValueError(algo)


def pad_front(E, n):
    return np.vstack([np.repeat(E[:1], n, axis=0), E]) if n > 0 else E


def pad_center(E, w):
    return np.vstack([np.repeat(E[:1], math.ceil((w - 1) / 2), axis=0), E, np.repeat(E[-1:], (w - 1) // 2, axis=0)])


@torch.no_grad()
def forecast_evidence(clf, data, DS):
    loader = DataLoader(DS(data, window_size=clf.window_size, pred_len=clf.pred_len), batch_size=clf.batch_size, shuffle=False)
    clf.model.eval()
    out = []
    for x, target in loader:
        x, target = x.to(clf.device), target.to(clf.device)
        output = clf.model(x).view(-1, clf.feats * clf.pred_len)
        mse = torch.sub(output, target.view(-1, clf.feats * clf.pred_len)).pow(2)
        out.append(mse.view(-1, clf.pred_len, clf.feats).mean(1).float().cpu())
    E = torch.cat(out, 0).numpy()
    return pad_front(E, clf.window_size + clf.pred_len - 1) if len(E) < len(data) else E


@torch.no_grad()
def xlstm_evidence(clf, data, DS):
    loader = DataLoader(DS(data, window_size=clf.window_size), batch_size=4 * clf.batch_size, shuffle=False)
    m = clf.model.eval()
    dev = next(m.parameters()).device
    out = []
    for batch in loader:
        x, target = batch[0].to(dev), batch[1].to(dev)
        out.append(F.mse_loss(m(x), target, reduction='none').mean(1).float().cpu())
    E = torch.cat(out, 0).numpy()
    return pad_front(E, clf.window_size - 1) if len(E) < len(data) else E


@torch.no_grad()
def reconstruct_evidence(algo, clf, data, DS):
    if algo == 'TranAD':
        data = clf.scaler.transform(data)
    kw = {'normalize': False} if algo == 'StreamVAE' else {'stride': clf.stride} if algo == 'OFA' else {}
    loader = DataLoader(DS(data, window_size=clf.win_size, **kw), batch_size=clf.batch_size, shuffle=False)
    clf.model.eval()
    out = []
    for d, _ in loader:
        d = d.to(clf.device)
        bs = d.shape[0]
        if algo == 'USAD':
            ae1, ae2, ae2ae1 = clf.model(d)
            dv = d.view(ae2ae1.shape[0], clf.feats * clf.win_size)
            loss = 0.1 * clf.criterion(ae1, dv) + 0.9 * clf.criterion(ae2ae1, dv)
            E = loss.view(bs, clf.win_size, clf.feats).mean(1)
        elif algo == 'TranAD':
            x = d.permute(1, 0, 2)
            elem = x[-1, :, :].view(1, bs, clf.feats)
            _, z = clf.model(x, elem)
            E = F.mse_loss(z, elem, reduction='none')[0]
        elif algo == 'OmniAnomaly':
            y_pred, mu, log_std, log_det_sum, _ = clf.model(d, None)
            recon = 0.5 * clf.criterion(y_pred.view(bs, clf.win_size, clf.feats)[:, -1, :], d[:, -1, :])
            kl = 0.5 * torch.sum(mu.pow(2) + torch.exp(log_std).pow(2) - 1.0 - 2.0 * log_std, dim=-1) - log_det_sum.sum(dim=-1)
            E = recon + (clf.model.beta * kl / clf.feats).unsqueeze(-1)
        elif algo == 'StreamVAE':
            rec_mu, rec_std, _, _, _, _ = clf.model(d)
            E = (-torch.distributions.Normal(rec_mu, rec_std).log_prob(d)).mean(1)
        elif algo == 'TimesNet':
            x = d.float()
            E = torch.nn.MSELoss(reduction='none')(x, clf.model(x)).mean(1)
        elif algo == 'FITS':
            output, _ = clf.model(d[:, ::clf.DSR, :])
            E = torch.nn.MSELoss(reduction='none')(output, d).mean(1)
        elif algo == 'OFA':
            x = d.float()
            E = torch.nn.MSELoss(reduction='none')(x, clf.model(x))[:, -1, :]
        elif algo == 'AnomalyTransformer':
            from TSB_AD.models.AnomalyTransformer import my_kl_loss
            x = d.float()
            output, series, prior, _ = clf.model(x)
            series_loss = prior_loss = 0.0
            for u in range(len(prior)):
                pn = prior[u] / torch.unsqueeze(torch.sum(prior[u], dim=-1), dim=-1).repeat(1, 1, 1, clf.win_size)
                series_loss = series_loss + my_kl_loss(series[u], pn.detach()) * 50
                prior_loss = prior_loss + my_kl_loss(pn, series[u].detach()) * 50
            metric = torch.softmax(-series_loss - prior_loss, dim=-1)
            E = (metric.unsqueeze(-1) * torch.nn.MSELoss(reduction='none')(x, output))[:, -1, :]
        out.append(E.float().cpu())
    E = torch.cat(out, 0).numpy()
    if algo == 'OFA':
        acc, cnt = np.zeros((len(data), E.shape[1])), np.zeros(len(data))
        for i in range(E.shape[0]):
            acc[i * clf.stride:i * clf.stride + clf.win_size] += E[i]
            cnt[i * clf.stride:i * clf.stride + clf.win_size] += 1
        return acc / np.maximum(cnt, 1)[:, None]
    if len(E) < len(data):
        return pad_center(E, clf.win_size) if algo in CENTER_PAD else pad_front(E, clf.win_size - 1)
    return E


def run(task):
    a, name, fn = task
    dst = os.path.join(a.evidence, name, fn.replace('.csv', '.npy'))
    if os.path.exists(dst):
        return fn, 'skip', None
    try:
        algo = name.removesuffix('_nonorm')
        seed_all()
        DS = disable_internal_normalization(algo) if name.endswith('_nonorm') else (ForecastDataset if algo in FORECAST else ReconstructDataset)
        from TSB_AD.HP_list import Optimal_Multi_algo_HP_dict
        hp = Optimal_Multi_algo_HP_dict[algo]
        data, label = common.load(a.data, fn)
        train = data[:common.train_index(fn)]
        if algo == 'StreamVAE':
            mu, sd = train.mean(axis=0, keepdims=True), train.std(axis=0, keepdims=True)
            sd = np.where(sd == 0, 1e-8, sd)
            train, data = (train - mu) / sd, (data - mu) / sd
        clf = build(algo, hp, data.shape[1])
        clf.fit(train)
        state = torch.get_rng_state(), torch.cuda.get_rng_state_all()
        if algo in FORECAST:
            E = forecast_evidence(clf, data, DS)
        elif algo == 'xLSTMAD':
            E = xlstm_evidence(clf, data, DS)
        else:
            E = reconstruct_evidence(algo, clf, data, DS)
        assert E.shape == (len(label), data.shape[1]), E.shape
        E = np.nan_to_num(E.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        torch.set_rng_state(state[0])
        torch.cuda.set_rng_state_all(state[1])
        native = np.asarray(clf.decision_function(data), dtype=np.float64).ravel()
        restored = E.mean(1) * (E.shape[1] if algo in ('OmniAnomaly', 'StreamVAE') else 1)
        rel = float(np.max(np.abs(restored - native)) / (np.max(np.abs(native)) + 1e-12))
        np.save(dst, E.astype(np.float32))
        return fn, 'ok', rel
    except Exception as e:
        return fn, f'ERR {type(e).__name__}: {e}', None


if __name__ == '__main__':
    p = common.parser('Train a TSB-AD detector on each series, save its channel-wise evidence E (T x C), '
                      'and compare the restored native channel reduction of E with decision_function.')
    p.add_argument('--detector', required=True, choices=DETECTORS)
    p.add_argument('--nproc', type=int, default=1, help='parallel files; xLSTMAD requires 1')
    a = p.parse_args()
    os.makedirs(os.path.join(a.evidence, a.detector), exist_ok=True)
    tasks = [(a, a.detector, f) for f in common.files(a)]
    if a.nproc == 1:
        results = map(run, tasks)
    else:
        pool = Pool(a.nproc, maxtasksperchild=1)
        results = pool.imap_unordered(run, tasks)
    check = os.path.join(a.evidence, a.detector, 'native_check.csv')
    for i, (fn, status, rel) in enumerate(results, 1):
        if status == 'ok':
            header = not os.path.exists(check)
            with open(check, 'a') as f:
                f.write(('file,rel_maxdiff\n' if header else '') + f'{fn},{rel!r}\n')
        print(f'[{i}/{len(tasks)}] {fn} {status}', flush=True)
