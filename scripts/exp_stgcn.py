"""Deep baseline: ST-GCN (Yan et al., 2018) on the 12 canonical joints, trained under the same
leave-one-subject-out splits as the other baselines (one model per dataset and test subject, exercise as a
one-hot input; KIMORE: regression on the clinical TS). Hyperparameters fixed a priori, no tuning.
Usage: python exp_stgcn.py <dataset> <out.csv> [n_workers]"""
import sys, os, time, warnings
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dks import method as M, evalkit as E
from dks.core import resample
from dks.kin import CANON
from dks.configs import EXERCISES
from exp_main import load, gt_segs, is_ref
warnings.filterwarnings('ignore')
TLEN, EPOCHS, BATCH, LR, WD, SEED = 50, int(os.environ.get("STGCN_EPOCHS", 40)), 32, 1e-3, 1e-4, 0
EDGES = [('l_sh', 'l_el'), ('l_el', 'l_wr'), ('r_sh', 'r_el'), ('r_el', 'r_wr'), ('l_sh', 'r_sh'), ('l_hip', 'r_hip'),
         ('l_sh', 'l_hip'), ('r_sh', 'r_hip'), ('l_hip', 'l_kn'), ('l_kn', 'l_an'), ('r_hip', 'r_kn'), ('r_kn', 'r_an')]


def rep_tensor(J, s, e):
    X = np.stack([J[k][s:e + 1] for k in CANON], 1).astype(float)          # (t, 12, d)
    t = np.arange(len(X))
    for j in range(X.shape[1]):
        for d in range(X.shape[2]):
            ok = np.isfinite(X[:, j, d])
            X[:, j, d] = np.interp(t, t[ok], X[ok, j, d]) if ok.sum() > 1 else 0.0
    hip = X[:, 6:8].mean(1, keepdims=True)
    sh = X[:, 0:2].mean(1, keepdims=True)
    scale = np.median(np.linalg.norm((sh - hip)[:, 0], axis=1)) + 1e-6
    X = (X - hip[:1]) / scale                                               # first-frame mid-hip origin, torso units
    X = np.stack([np.stack([resample(X[:, j, d], TLEN) for d in range(X.shape[2])], -1) for j in range(12)], 1)
    V = np.gradient(X, axis=0)
    return np.concatenate([X, V], -1).transpose(2, 0, 1).astype(np.float32)  # (C, T, V)


def build(name):
    trials = load(name)
    recs = []
    by_ex = {}
    for t in trials:
        by_ex.setdefault(t.exercise, []).append(t)
    for ex, T in by_ex.items():
        cfg = EXERCISES[ex]
        dataset = T[0].dataset
        bank = [r for t in T for r in E.reps_from_trial(t, cfg, segs=gt_segs(t))]
        J = {t.tid + '|' + t.subject: t.J for t in T}
        for r in bank:
            r['X'] = rep_tensor(J[r['tid'] + '|' + r['subject']], r['s'], r['e']); r['role'] = 'train'
            r.pop('kp', None); r.pop('f', None)
        recs += bank
        if dataset == 'KIMORE':      # test repetitions segmented with the LOSO reference, exactly as in exp_main
            full = [r for t in T for r in E.reps_from_trial(t, cfg, segs=gt_segs(t))]
            for s in sorted({t.subject for t in T}):
                pool = [r for r in full if r['subject'] != s and is_ref(r, dataset)]
                if len(pool) < 5:
                    continue
                R = M.build_reference([r['f'] for r in pool], cfg)
                for t in T:
                    if t.subject != s:
                        continue
                    for r in E.reps_from_trial(t, cfg, R=R):
                        r['X'] = rep_tensor(t.J, r['s'], r['e']); r['role'] = 'test'
                        r.pop('kp', None); r.pop('f', None)
                        recs.append(r)
    return recs


def fit_predict(args):
    import torch, torch.nn as nn
    torch.set_num_threads(1)
    Xtr, ex_tr, ytr, Xte, ex_te, n_ex, reg = args
    torch.manual_seed(SEED); np.random.seed(SEED)
    V = len(CANON)
    A = np.eye(V)
    for a, b in EDGES:
        i, j = CANON.index(a), CANON.index(b); A[i, j] = A[j, i] = 1
    Dm = np.diag(1 / np.sqrt(A.sum(1)))
    A = torch.tensor(Dm @ A @ Dm, dtype=torch.float32)

    class Block(nn.Module):
        def __init__(s, cin, cout, stride=1):
            super().__init__()
            s.imp = nn.Parameter(torch.ones(V, V))
            s.gcn = nn.Conv2d(cin, cout, 1)
            s.tcn = nn.Sequential(nn.BatchNorm2d(cout), nn.ReLU(), nn.Conv2d(cout, cout, (9, 1), (stride, 1), (4, 0)),
                                  nn.BatchNorm2d(cout), nn.Dropout(0.25))
            s.res = (nn.Identity() if cin == cout and stride == 1 else
                     nn.Sequential(nn.Conv2d(cin, cout, 1, (stride, 1)), nn.BatchNorm2d(cout)))
        def forward(s, x):
            y = torch.matmul(s.gcn(x), A * s.imp)
            return torch.relu(s.tcn(y) + s.res(x))

    class Net(nn.Module):
        def __init__(s, cin):
            super().__init__()
            s.bn = nn.BatchNorm1d(cin * V)
            s.blocks = nn.Sequential(Block(cin, 32), Block(32, 32), Block(32, 64, 2), Block(64, 64))
            s.fc = nn.Sequential(nn.Linear(64 + n_ex, 32), nn.ReLU(), nn.Dropout(0.25), nn.Linear(32, 1))
        def forward(s, x, e):
            n, c, t, v = x.shape
            x = s.bn(x.permute(0, 1, 3, 2).reshape(n, c * v, t)).reshape(n, c, v, t).permute(0, 1, 3, 2)
            h = s.blocks(x).mean((2, 3))
            return s.fc(torch.cat([h, e], 1))[:, 0]

    Xtr, Xte = torch.tensor(Xtr), torch.tensor(Xte)
    Etr = torch.eye(n_ex)[torch.tensor(ex_tr)]; Ete = torch.eye(n_ex)[torch.tensor(ex_te)]
    y = torch.tensor(ytr, dtype=torch.float32)
    if reg:
        mu, sd = y.mean(), y.std() + 1e-6; y = (y - mu) / sd
    net = Net(Xtr.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    loss_fn = nn.MSELoss() if reg else nn.BCEWithLogitsLoss()
    g = torch.Generator().manual_seed(SEED)
    for ep in range(EPOCHS):
        net.train()
        perm = torch.randperm(len(Xtr), generator=g)
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            if len(b) < 2:
                continue
            xb = Xtr[b] * (1 + 0.1 * (torch.rand(len(b), 1, 1, 1, generator=g) - 0.5))   # scale jitter
            opt.zero_grad(); loss_fn(net(xb, Etr[b]), y[b]).backward(); opt.step()
        sched.step()
    net.eval()
    with torch.no_grad():
        out = net(Xte, Ete)
    return (out * sd + mu).numpy() if reg else torch.sigmoid(out).numpy()


def main(name, outp, nw):
    t0 = time.time()
    recs = build(name)
    kim = recs[0]['dataset'] == 'KIMORE'
    global EPOCHS
    if kim:                  # about 2,100 training repetitions per fold and 78 folds: fewer epochs
        EPOCHS = int(os.environ.get('STGCN_EPOCHS_KIM', 20))
    exs = sorted({r['exercise'] for r in recs}); exi = {e: i for i, e in enumerate(exs)}
    jobs, keys = [], []
    for s in sorted({r['subject'] for r in recs}):
        tr = [r for r in recs if r['subject'] != s and r['role'] == 'train' and
              (np.isfinite(r['clin']) if kim else True)]
        te = [r for r in recs if r['subject'] == s and r['role'] == ('test' if kim else 'train')]
        if not te or not tr:
            continue
        jobs.append((np.stack([r['X'] for r in tr]), [exi[r['exercise']] for r in tr],
                     np.array([r['clin'] if kim else r['correct'] for r in tr], float),
                     np.stack([r['X'] for r in te]), [exi[r['exercise']] for r in te], len(exs), kim))
        keys.append(te)
    print(name, len(recs), 'reps', len(jobs), 'folds', f'{time.time() - t0:.0f}s build', flush=True)
    with Pool(nw) as p:
        preds = p.map(fit_predict, jobs, chunksize=1)
    rows = [dict(exercise=r['exercise'], subject=r['subject'], tid=r['tid'], rep=r['rep'], s=r['s'], e=r['e'],
                 b_stgcn=float(v)) for te, pr in zip(keys, preds) for r, v in zip(te, pr)]
    pd.DataFrame(rows).to_csv(outp, index=False)
    print(name, f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 4)
