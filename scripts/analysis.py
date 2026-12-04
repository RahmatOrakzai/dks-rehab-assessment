"""Statistics, tables and figures for the paper. Usage: python analysis.py <results dir> <figures dir>"""
import sys, os, json, warnings
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dks.evalkit import icc_2_1, holm
warnings.filterwarnings('ignore')

RES, FIG = sys.argv[1], sys.argv[2]
os.makedirs(FIG, exist_ok=True)
B = 2000
rng = np.random.default_rng(1)
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.spines.top': False, 'axes.spines.right': False})

METHODS = [('dks', 'DKS (proposed, training-free)'), ('dks_cal', 'DKS, calibrated (monotone LR)'),
           ('b_angle_dtw', 'Angle DTW, 1-NN'), ('b_guo_fused', 'Keypoint+angle DTW (Guo-style)'),
           ('b_kp_dtw', 'Keypoint DTW, 1-NN'), ('b_ncc_kp', 'Keypoint NCC (previous system)'),
           ('sup_lr', 'Supervised LR on kinematic features')]
COMP = ['amplitude', 'end_range', 'shape', 'tempo', 'smoothness', 'secondary', 'compensation', 'posture']
PCOMP = COMP[:-1]        # angle-level perturbations act on the configured angles only
out = {}
# figure-only labels matching the paper (tables keep the METHODS labels)
FIG_METHOD = {'b_guo_fused': 'Keypoint+angle DTW (after Guo et al.)', 'dks': 'DKS (proposed)',
              'dks_cal': 'DKS, calibrated variant', 'sup_lr': 'Supervised (logistic regression)'}
FIG_SOURCE = {'UI-PRMD (Vicon)': 'UI-PRMD', 'REHAB24-6 (mocap 3D)': 'R24 3D', 'REHAB24-6 (mocap→cam 17, 2D)': 'R24 c17-proj',
              'REHAB24-6 (mocap→cam 18, 2D)': 'R24 c18-proj', 'REHAB24-6 (MediaPipe, cam 17)': 'R24 MP-c17',
              'REHAB24-6 (MediaPipe, cam 18)': 'R24 MP-c18'}
EX_NAME = {'u_deep_squat': 'Deep squat', 'u_hurdle_step': 'Hurdle step', 'u_inline_lunge': 'Inline lunge',
           'u_side_lunge': 'Side lunge', 'u_sit_to_stand': 'Sit-to-stand', 'u_aslr': 'Active SLR',
           'u_sh_abduction': 'Shoulder abduction', 'u_sh_extension': 'Shoulder extension',
           'u_sh_rotation': 'Shoulder int./ext. rot.', 'u_sh_scaption': 'Shoulder scaption',
           'r_arm_abduction': 'Arm abduction', 'r_arm_vw': 'Arm VW', 'r_pushup': 'Push-up',
           'r_leg_abduction': 'Leg abduction', 'r_lunge': 'Lunge', 'r_squat': 'Squat'}


def per_ex_auc(df, col):
    v = []
    for _, g in df.groupby('exercise'):
        m = np.isfinite(g[col])
        if g.correct[m].nunique() == 2:
            v.append(roc_auc_score(g.correct[m], g[col][m]))
    return np.mean(v) if v else np.nan


def _wauc(y, s, w):
    """Weighted Mann-Whitney AUC (ties count 1/2), O(n log n)."""
    m = np.isfinite(s) & (w > 0)
    y, s, w = y[m], s[m], w[m]
    wp, wn = w[y == 1].sum(), w[y == 0].sum()
    if wp == 0 or wn == 0:
        return np.nan
    o = np.argsort(s, kind='mergesort')
    s, y, w = s[o], y[o], w[o]
    uniq, start = np.unique(s, return_index=True)
    neg_w = np.add.reduceat(np.where(y == 0, w, 0.0), start)
    pos_w = np.add.reduceat(np.where(y == 1, w, 0.0), start)
    neg_below = np.cumsum(neg_w) - neg_w
    return float(np.sum(pos_w * (neg_below + 0.5 * neg_w)) / (wp * wn))


def boot_auc(df, cols):
    """Subject-cluster bootstrap of macro AUC for several columns (paired): resampling subjects with
    replacement is implemented as integer frequency weights."""
    subs = np.array(sorted(df.subject.unique()))
    point = np.array([per_ex_auc(df, c) for c in cols])
    exs = [(g.correct.values, g.subject.map({s: i for i, s in enumerate(subs)}).values,
            {c: g[c].values.astype(float) for c in cols}) for _, g in df.groupby('exercise')]
    bs = []
    for _ in range(B):
        cnt = np.bincount(rng.integers(0, len(subs), len(subs)), minlength=len(subs))
        bs.append([np.nanmean([_wauc(y, S[c], cnt[si].astype(float)) for y, si, S in exs]) for c in cols])
    return point, np.array(bs)


def load(name):
    f = os.path.join(RES, f'e2_{name}.csv')
    if not os.path.exists(f):
        return None
    d = pd.read_csv(f).replace([np.inf, -np.inf], np.nan)
    return d


# ----------------------------------------------------------------------------- E2: correctness AUC
rows = []
for name, label in [('uiprmd', 'UI-PRMD (Vicon)'), ('rehab3d', 'REHAB24-6 (mocap 3D)'),
                    ('rehab_c17', 'REHAB24-6 (mocap→cam 17, 2D)'), ('rehab_c18', 'REHAB24-6 (mocap→cam 18, 2D)'),
                    ('rehab_mp17', 'REHAB24-6 (MediaPipe, cam 17)'), ('rehab_mp18', 'REHAB24-6 (MediaPipe, cam 18)')]:
    df = load(name)
    if df is None:
        continue
    cols = [c for c, _ in METHODS if c in df]
    pt, bs = boot_auc(df, cols)
    i0 = cols.index('dks')
    pv = []
    for j, c in enumerate(cols):
        diff = bs[:, i0] - bs[:, j]
        p = 2 * min((diff <= 0).mean(), (diff >= 0).mean()) if j != i0 else np.nan
        pv.append(p)
    adj = np.full(len(cols), np.nan)
    m = [j for j in range(len(cols)) if j != i0]
    adj[m] = holm([pv[j] for j in m])
    for j, c in enumerate(cols):
        lo, hi = np.nanpercentile(bs[:, j], [2.5, 97.5])
        rows.append(dict(data=label, method=dict(METHODS)[c], key=c, auc=pt[j], lo=lo, hi=hi,
                         diff_vs_dks=pt[i0] - pt[j], p_holm=adj[j]))
    # component and ablation AUCs
    abl = ['dks', 'dks7', 'dks_dba', 'dks_oneref', 'dks_mean', 'dks_min', 'abl_with_ts', 'abl_sec_peak'] + [f'abl_no_{k}' for k in COMP] + [f'c_{k}' for k in COMP]
    out[f'ablation_{name}'] = {c: per_ex_auc(df, c) for c in abl if c in df}
    out[f'per_ex_{name}'] = {c: {ex: (roc_auc_score(g.correct, g[c]) if g.correct.nunique() == 2 and np.isfinite(g[c]).all() else np.nan)
                                 for ex, g in df.groupby('exercise')} for c in cols + [f'c_{k}' for k in COMP]}
    out[f'n_{name}'] = dict(reps=len(df), subjects=int(df.subject.nunique()), exercises=int(df.exercise.nunique()),
                            correct=int(df.correct.sum()))
auc_tab = pd.DataFrame(rows)
auc_tab.to_csv(os.path.join(FIG, 'table_auc.csv'), index=False)
print(auc_tab.round(3).to_string())

# ----------------------------------------------------------------------------- E1: KIMORE clinical scores
kim = load('kimore')
if kim is not None:
    cols = [c for c, _ in METHODS if c in kim] + [f'c_{k}' for k in COMP]
    tr = kim.groupby(['exercise', 'subject', 'tid']).agg({**{c: 'mean' for c in cols}, 'clin': 'first',
                                                          'group': 'first', 'rep': 'size'}).reset_index()
    tr = tr[np.isfinite(tr.clin)]
    krows = []

    def rho_all(d, c):
        return np.mean([spearmanr(g[c], g.clin, nan_policy='omit')[0] for _, g in d.groupby('exercise')])
    base_cols = [c for c, _ in METHODS if c in tr]
    subs = np.array(sorted(tr.subject.unique()))
    exk = []
    for _, g in tr.groupby('exercise'):
        rows_of = [np.where(g.subject.values == su)[0] for su in subs]
        exk.append((g.clin.values, {c: g[c].values for c in base_cols}, rows_of))
    from scipy.stats import rankdata

    def _sp(a, b):
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() < 4:
            return np.nan
        return np.corrcoef(rankdata(a[m]), rankdata(b[m]))[0, 1]
    bs = []
    for _ in range(B):
        pick = rng.integers(0, len(subs), len(subs))
        vals = []
        for clin, S, rows_of in exk:
            idx = np.concatenate([rows_of[i] for i in pick])
            vals.append([_sp(S[c][idx], clin[idx]) for c in base_cols])
        bs.append(np.nanmean(np.array(vals), 0))
    bs = np.array(bs)
    i0 = base_cols.index('dks')
    pv = [2 * min(((bs[:, i0] - bs[:, j]) <= 0).mean(), ((bs[:, i0] - bs[:, j]) >= 0).mean()) for j in range(len(base_cols))]
    adj = np.full(len(base_cols), np.nan)
    m = [j for j in range(len(base_cols)) if j != i0]
    adj[m] = holm([pv[j] for j in m])
    for j, c in enumerate(base_cols):
        per = {ex: spearmanr(g[c], g.clin, nan_policy='omit')[0] for ex, g in tr.groupby('exercise')}
        lo, hi = np.nanpercentile(bs[:, j], [2.5, 97.5])
        krows.append(dict(method=dict(METHODS)[c], key=c, mean_rho=rho_all(tr, c), lo=lo, hi=hi,
                          p_holm=adj[j], **{ex: v for ex, v in per.items()}))
    for k, col in [(k, f'c_{k}') for k in COMP]:
        per = {ex: spearmanr(g[col], g.clin, nan_policy='omit')[0] for ex, g in tr.groupby('exercise')}
        krows.append(dict(method=f'component: {k}', key=col, mean_rho=np.nanmean(list(per.values())), **per))
    ablk = [c for c in ['dks', 'dks7', 'dks_dba', 'dks_oneref', 'dks_mean', 'dks_min', 'abl_with_ts', 'abl_sec_peak']
            + [f'abl_no_{k}' for k in COMP] if c in kim]
    tra = kim.groupby(['exercise', 'subject', 'tid']).agg({**{c: 'mean' for c in ablk + [f'c_{k}' for k in COMP]}, 'clin': 'first'}).reset_index()
    tra = tra[np.isfinite(tra.clin)]
    out['ablation_kimore'] = {c: rho_all(tra, c) for c in ablk + [f'c_{k}' for k in COMP]}
    ktab = pd.DataFrame(krows)
    ktab.to_csv(os.path.join(FIG, 'table_kimore.csv'), index=False)
    print(ktab.round(3).to_string())
    # healthy vs patient
    tr['patient'] = tr.group.isin(['BackPain', 'Parkinson', 'Stroke']).astype(int)
    out['kimore_n'] = dict(trials=len(tr), subjects=int(tr.subject.nunique()), reps=int(tr.rep.sum()))
    out['kimore_patient_auc'] = {c: np.mean([roc_auc_score(1 - g.patient, g[c]) for _, g in tr.groupby('exercise')
                                             if g.patient.nunique() == 2]) for c in base_cols}
    out['kimore_reps_per_trial'] = tr.rep.describe().to_dict()

# ----------------------------------------------------------------------------- E3: perturbation specificity
pf = os.path.join(RES, 'e3_perturb.csv')
if os.path.exists(pf):
    pe = pd.read_csv(pf)
    kinds = [('rom', 'Range scale α'), ('tempo', 'Duration scale'), ('compensation', 'Compensation (°)'),
             ('secondary', 'Secondary (°)'), ('tremor', 'Tremor (°)')]
    fig, ax = plt.subplots(1, 5, figsize=(7.2, 1.9), sharey=True)
    cols_c = plt.cm.tab10(np.arange(8))
    for i, (k, lab) in enumerate(kinds):
        g = pe[pe.kind == k].groupby('level')[PCOMP].mean()
        for j, c in enumerate(PCOMP):
            ax[i].plot(g.index, g[c], marker='o', ms=2, lw=0.9, color=cols_c[j], label=c.replace('_', ' '))
        ax[i].set_xlabel(lab)
        if k == 'rom':
            ax[i].invert_xaxis()
    ax[0].set_ylabel('Mean score')
    ax[-1].legend(fontsize=6, frameon=False, bbox_to_anchor=(1.0, 1.0), loc='upper left')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'fig_dose_response.pdf'), bbox_inches='tight'); fig.savefig(os.path.join(FIG, 'fig_dose_response.png'), dpi=200, bbox_inches='tight')
    # specificity matrix: drop from baseline at a clinically meaningful level
    lv = {'rom': 0.6, 'tempo': 2.0, 'compensation': 15, 'secondary': 15, 'tremor': 4}
    base = pe[((pe.kind == 'rom') & (pe.level == 1.0))][PCOMP].mean()
    S = pd.DataFrame({k: base - pe[(pe.kind == k) & (pe.level == lv[k])][PCOMP].mean() for k in lv}).T
    S.index = [f'{k} ({lv[k]})' for k in lv]
    S.to_csv(os.path.join(FIG, 'table_specificity.csv'))
    print(S.round(3))
    out['specificity'] = S.round(3).to_dict()

# ----------------------------------------------------------------------------- E5: counting
cnt_rows = []
for name, label in [('uiprmd', 'UI-PRMD (Vicon)'), ('rehab3d', 'REHAB24-6 (mocap 3D)'),
                    ('rehab_mp17', 'REHAB24-6 (MediaPipe, cam 17)'), ('rehab_mp18', 'REHAB24-6 (MediaPipe, cam 18)')]:
    f = os.path.join(RES, f'e5_{name}.csv')
    if not os.path.exists(f):
        continue
    c = pd.read_csv(f)
    for m, ml in [('dks_ref', 'DKS, reference-adaptive'), ('dks_self', 'DKS, self-adaptive'),
                  ('acf', 'Autocorrelation (Chander-style)'), ('fixed_prom', 'Fixed 2° prominence (previous system)')]:
        for span in ([''] + (['_span'] if f'{m}_span' in c else [])):
            e = (c[m + span] - c['gt']).abs()
            bsm = [e.sample(len(e), replace=True, random_state=i).mean() for i in range(500)]
            cnt_rows.append(dict(data=label, method=ml, window='annotated span' if span else 'whole recording',
                                 n=len(c), MAE=e.mean(), lo=np.percentile(bsm, 2.5), hi=np.percentile(bsm, 97.5),
                                 OBO=(e <= 1).mean(), exact=(e == 0).mean(), MRE=(e / c['gt']).mean()))
cnt_tab = pd.DataFrame(cnt_rows)
cnt_tab.to_csv(os.path.join(FIG, 'table_counting.csv'), index=False)
print(cnt_tab.round(3).to_string())

# ----------------------------------------------------------------------------- E4: agreement across pose sources
ref = load('rehab3d')
agree = []
if ref is not None:
    for name, label in [('rehab_c17', 'mocap→cam 17 (2D)'), ('rehab_c18', 'mocap→cam 18 (2D)'),
                        ('rehab_mp17', 'MediaPipe cam 17'), ('rehab_mp18', 'MediaPipe cam 18')]:
        d = load(name)
        if d is None:
            continue
        m = ref.merge(d, on=['tid', 'rep'], suffixes=('_3d', '_x'))
        for c in ['dks'] + [f'c_{k}' for k in COMP]:
            x, y = m[f'{c}_3d'].values, m[f'{c}_x'].values
            ok = np.isfinite(x) & np.isfinite(y)
            agree.append(dict(source=label, score=c, n=int(ok.sum()), icc=icc_2_1(x[ok], y[ok]),
                              rho=spearmanr(x[ok], y[ok])[0], bias=float(np.mean(y[ok] - x[ok])),
                              loa=float(1.96 * np.std(y[ok] - x[ok]))))
        if 'rom_3d' in m:
            x, y = m['rom_3d'].values, m['rom_x'].values
            agree.append(dict(source=label, score='primary ROM (deg)', n=len(x), icc=icc_2_1(x, y),
                              rho=spearmanr(x, y)[0], bias=float(np.mean(y - x)), loa=float(1.96 * np.std(y - x))))
    for a_, b_, label in [('rehab_c17', 'rehab_mp17', 'MediaPipe vs. projection, cam 17'), ('rehab_c18', 'rehab_mp18', 'MediaPipe vs. projection, cam 18')]:
        da_, db_ = load(a_), load(b_)
        if da_ is None or db_ is None:
            continue
        m = da_.merge(db_, on=['tid', 'rep'], suffixes=('_3d', '_x'))
        for c in ['dks', 'primary ROM (deg)']:
            col = 'rom' if c == 'primary ROM (deg)' else c
            x, y = m[f'{col}_3d'].values, m[f'{col}_x'].values
            ok = np.isfinite(x) & np.isfinite(y)
            agree.append(dict(source=label, score=c, n=int(ok.sum()), icc=icc_2_1(x[ok], y[ok]), rho=spearmanr(x[ok], y[ok])[0],
                              bias=float(np.mean(y[ok] - x[ok])), loa=float(1.96 * np.std(y[ok] - x[ok]))))
    ag = pd.DataFrame(agree)
    ag.to_csv(os.path.join(FIG, 'table_agreement.csv'), index=False)
    print(ag.round(3).to_string())

# noise curves
nz = []
for f in sorted(os.listdir(RES)):
    if f.startswith('e4n_') and f.endswith('.csv'):
        _, name, sig, drop = f[:-4].split('_')
        d = pd.read_csv(os.path.join(RES, f)).replace([np.inf, -np.inf], np.nan)
        cl = load(name)
        mm = cl.merge(d, on=['tid', 'rep'], suffixes=('_c', '_n'))
        row = dict(data=name, sigma_cm=float(sig), dropout=float(drop),
                   icc_dks=icc_2_1(mm.dks_c, mm.dks_n), icc_angle_dtw=np.nan)
        for c, _ in METHODS:
            if c in d:
                row[f'auc_{c}'] = per_ex_auc(d, c)
        nz.append(row)
for name in ['uiprmd', 'rehab3d']:
    cl = load(name)
    if cl is not None:
        row = dict(data=name, sigma_cm=0.0, dropout=0.0, icc_dks=1.0)
        for c, _ in METHODS:
            if c in cl:
                row[f'auc_{c}'] = per_ex_auc(cl, c)
        nz.append(row)
if nz:
    nzt = pd.DataFrame(nz).sort_values(['data', 'dropout', 'sigma_cm'])
    nzt.to_csv(os.path.join(FIG, 'table_noise.csv'), index=False)
    print(nzt.round(3).to_string())

json.dump(out, open(os.path.join(FIG, 'summary.json'), 'w'), indent=1, default=float)

# ----------------------------------------------------------------------------- figures: AUC overview
if len(auc_tab):
    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    datas = list(dict.fromkeys(auc_tab.data))
    keys = [k for k, _ in METHODS]
    mk = dict(dks='o', dks_cal='s', b_angle_dtw='^', b_guo_fused='v', b_kp_dtw='<', b_ncc_kp='>', sup_lr='D')
    colr = dict(dks='#c0392b', dks_cal='#e67e22', b_angle_dtw='#2980b9', b_guo_fused='#16a085', b_kp_dtw='#8e44ad',
                b_ncc_kp='#7f8c8d', sup_lr='#2c3e50')
    for i, d in enumerate(datas):
        g = auc_tab[auc_tab.data == d]
        for j, k in enumerate(keys):
            r = g[g.key == k]
            if not len(r):
                continue
            y = i + (j - (len(keys) - 1) / 2) * 0.09
            ax.errorbar(r.auc, y, xerr=[[r.auc.iloc[0] - r.lo.iloc[0]], [r.hi.iloc[0] - r.auc.iloc[0]]], fmt=mk[k],
                        color=colr[k], ms=3.5, lw=0.8, label=FIG_METHOD.get(k, dict(METHODS)[k]) if i == 0 else None)
    ax.set_yticks(range(len(datas))); ax.set_yticklabels([FIG_SOURCE.get(d, d) for d in datas], fontsize=6.5)
    ax.invert_yaxis(); ax.axvline(0.5, color='0.6', lw=0.6, ls=':')
    ax.set_xlabel('Macro ROC-AUC (95% subject-cluster bootstrap CI)')
    ax.legend(fontsize=5.5, frameon=False, loc='upper center', bbox_to_anchor=(0.45, -0.22), ncol=2)
    fig.savefig(os.path.join(FIG, 'fig_auc.pdf'), bbox_inches='tight'); fig.savefig(os.path.join(FIG, 'fig_auc.png'), dpi=200, bbox_inches='tight')

# component AUC heat map (interpretability: which component carries the error signal per exercise)
for name in ['uiprmd', 'rehab3d']:
    k = f'per_ex_{name}'
    if k in out:
        H = pd.DataFrame({c: out[k][f'c_{c}'] for c in COMP}).T
        H.columns = [EX_NAME.get(c, c) for c in H.columns]
        fig, ax = plt.subplots(figsize=(3.5, 1.9 if name == 'rehab3d' else 2.3))
        im = ax.imshow(H.values, cmap='RdBu_r', vmin=0.2, vmax=0.8, aspect='auto')
        ax.set_yticks(range(len(H))); ax.set_yticklabels([c.replace('_', ' ') for c in H.index], fontsize=6)
        ax.set_xticks(range(H.shape[1])); ax.set_xticklabels(H.columns, rotation=45, ha='right', fontsize=6)
        for i in range(H.shape[0]):
            for j in range(H.shape[1]):
                ax.text(j, i, f'{H.values[i, j]:.2f}', ha='center', va='center', fontsize=4.8,
                        color='white' if abs(H.values[i, j] - 0.5) > 0.18 else 'black')   # legible on dark cells
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02).ax.tick_params(labelsize=5)
        fig.savefig(os.path.join(FIG, f'fig_components_{name}.pdf'), bbox_inches='tight')
        fig.savefig(os.path.join(FIG, f'fig_components_{name}.png'), dpi=200, bbox_inches='tight')

# ----------------------------------------------------------------------------- E3b: joint-level perturbation, detection AUC
kf = os.path.join(RES, 'e3b_perturb_kp.csv')
if os.path.exists(kf):
    kp = pd.read_csv(kf).replace([np.inf, -np.inf], np.nan)
    cols = ['dks', 'b_angle_dtw', 'b_guo_fused', 'b_kp_dtw', 'b_ncc_kp', 'amplitude', 'shape']
    rows3 = []
    base = kp[kp.alpha == 1.0]
    for a in sorted(kp.alpha.unique())[:-1]:
        pert = kp[kp.alpha == a]
        m = base.merge(pert, on=['dataset', 'exercise', 'tid', 'rep'], suffixes=('_0', '_a'))
        row = dict(alpha=a, rom_ratio=float(np.nanmedian(m['rom_a'].values / m['rom_0'].values)))
        for c in cols:
            v = []
            for _, g in m.groupby('exercise'):
                y = np.r_[np.ones(len(g)), np.zeros(len(g))]
                s = np.r_[g[f'{c}_0'], g[f'{c}_a']]
                ok = np.isfinite(s)
                v.append(roc_auc_score(y[ok], s[ok]))
            row[c] = np.mean(v)
        rows3.append(row)
    kt = pd.DataFrame(rows3)
    kt.to_csv(os.path.join(FIG, 'table_kp_perturb.csv'), index=False)
    print(kt.round(3).to_string())
    fig, ax = plt.subplots(figsize=(3.4, 2.0))
    lab = dict(dks='DKS', b_angle_dtw='Angle DTW', b_guo_fused='Kp+angle DTW', b_kp_dtw='Keypoint DTW',
               b_ncc_kp='Keypoint NCC (prev.)', amplitude='DKS amplitude comp.', shape='DKS shape comp.')
    for c in cols:
        ax.plot(kt.alpha, kt[c], marker='o', ms=3, lw=1.6 if c == 'dks' else 0.9,
                ls='--' if c in ('amplitude', 'shape') else '-', label=lab[c])
    ax.invert_xaxis(); ax.axhline(0.5, color='0.6', lw=0.6, ls=':')
    ax.set_xlabel('Joint excursion scale α'); ax.set_ylabel('AUC: original vs. reduced')
    ax.legend(fontsize=5.5, frameon=False, loc='center left', bbox_to_anchor=(1, 0.5))
    fig.savefig(os.path.join(FIG, 'fig_kp_perturb.pdf'), bbox_inches='tight'); fig.savefig(os.path.join(FIG, 'fig_kp_perturb.png'), dpi=200, bbox_inches='tight')

# ----------------------------------------------------------------------------- agreement by camera view (REHAB24-6)
segf = os.path.join(os.environ.get('DKS_DATA', 'data'), 'rehab', 'Segmentation.csv')
if ref is not None and os.path.exists(segf):
    sg = pd.read_csv(segf, sep=';')
    sg['rep'] = sg.groupby('video_id').cumcount()
    orient = sg[['video_id', 'rep', 'cam17_orientation']].rename(columns={'video_id': 'tid'})
    view = {'c17': {'front': 'frontal', 'half-profile': 'oblique', 'profile': 'sagittal'},
            'c18': {'front': 'sagittal', 'half-profile': 'oblique', 'profile': 'frontal'}}
    vrows = []
    for name in ['rehab_c17', 'rehab_c18', 'rehab_mp17', 'rehab_mp18']:
        d = load(name)
        if d is None:
            continue
        m = ref.merge(d, on=['tid', 'rep'], suffixes=('_3d', '_x')).merge(orient, on=['tid', 'rep'])
        m['view'] = m.cam17_orientation.map(view['c' + name[-2:]])
        for (ex, v), g in m.groupby(['exercise_3d', 'view']):
            if len(g) < 15:
                continue
            vrows.append(dict(source=name, exercise=ex, view=v, n=len(g), icc_dks=icc_2_1(g.dks_3d, g.dks_x),
                              icc_rom=icc_2_1(g.rom_3d, g.rom_x), rom_bias=float((g.rom_x - g.rom_3d).mean()),
                              auc_x=roc_auc_score(g.correct_3d, g.dks_x) if g.correct_3d.nunique() == 2 else np.nan,
                              auc_3d=roc_auc_score(g.correct_3d, g.dks_3d) if g.correct_3d.nunique() == 2 else np.nan))
    vt = pd.DataFrame(vrows)
    vt.to_csv(os.path.join(FIG, 'table_view.csv'), index=False)
    print(vt.round(2).to_string())
    print(vt.groupby(['source', 'view'])[['icc_dks', 'icc_rom']].median().round(2))
json.dump(out, open(os.path.join(FIG, 'summary.json'), 'w'), indent=1, default=float)
