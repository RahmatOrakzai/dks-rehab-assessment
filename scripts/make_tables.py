"""Turn analysis CSVs into LaTeX tables (numbers in the paper come only from here and from fill_numbers.py).
Usage: python make_tables.py <figs dir> <paper dir> [<results dir>] [<rating analysis dir>]
The results dir (default: results_final next to the figs dir) is used for the MediaPipe-vs-projection
component ICCs and for the count of non-finite noise-run distances; the rating dir (default:
rating_study/analysis_PT1_PT3_PT4) for the clinician table."""
import sys, os, json, glob
import numpy as np, pandas as pd

F, P = sys.argv[1], sys.argv[2]
ROOT = os.path.dirname(os.path.abspath(F))
RES = sys.argv[3] if len(sys.argv) > 3 else os.path.join(ROOT, 'results_final')
RSD = sys.argv[4] if len(sys.argv) > 4 else os.path.join(ROOT, 'rating_study', 'analysis_PT1_PT3_PT4')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.makedirs(os.path.join(P, 'tables'), exist_ok=True)


def w(name, s):
    open(os.path.join(P, 'tables', name), 'w').write(s)


def num(x, nd=2):
    """Number with a math minus and no negative zero; '--' for missing values."""
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return '--'
    s = f'{x:.{nd}f}'
    if s.startswith('-'):
        s = s[1:] if float(s) == 0 else '$-$' + s[1:]
    return s


def snum(x, nd=0):
    """Signed number (bias) with a math minus or plus."""
    s = num(x, nd)
    return s if s.startswith('$-$') else ('$+$' + s if float(f'{x:.{nd}f}') != 0 else s)


def pfmt(p):
    if not np.isfinite(p):
        return '--'
    return '$<$0.01' if p < 0.01 else f'{p:.2f}'


SHORT = {'UI-PRMD (Vicon)': 'UI-PRMD', 'REHAB24-6 (mocap 3D)': 'R24 3D', 'REHAB24-6 (mocap→cam 17, 2D)': 'c17-proj',
         'REHAB24-6 (mocap→cam 18, 2D)': 'c18-proj', 'REHAB24-6 (MediaPipe, cam 17)': 'MP-c17',
         'REHAB24-6 (MediaPipe, cam 18)': 'MP-c18', 'uiprmd': 'UI-PRMD', 'rehab3d': 'R24 3D'}
METHOD = {'dks': 'DKS', 'dks_cal': 'DKS, calibrated variant', 'b_angle_dtw': 'Angle DTW', 'b_guo_fused': 'Keypoint+angle DTW',
          'b_kp_dtw': 'Keypoint DTW', 'b_ncc_kp': 'Keypoint NCC (previous system)', 'sup_lr': 'Supervised'}

# ---- main AUC table
a = pd.read_csv(os.path.join(F, 'table_auc.csv'))
datas = list(dict.fromkeys(a.data))
keys = list(dict.fromkeys(a.key))
s = ('\\begin{table*}[t]\\centering\\caption{Correct-vs-incorrect discrimination (macro ROC-AUC over exercises, leave-one-subject-out). '
     'Brackets: 95\\,\\% subject-cluster bootstrap CI. $p$: Holm-corrected paired bootstrap test of the difference to DKS (six comparisons per set). '
     'Bold: highest per set. UI-PRMD was the development set on which the design of DKS was selected (Section~\\ref{sec:protocol}), so its values are optimistic; all other columns are held out. '
     'Supervised: logistic regression on kinematic features; keypoint+angle DTW after Guo et al.~\\cite{guo2025}.}\\label{tab:auc}\n')
s += '\\setlength{\\tabcolsep}{2.2pt}\\scriptsize\n\\begin{tabular}{l' + 'cc' * len(datas) + '}\\toprule\n'
s += 'Method' + ''.join(f' & \\multicolumn{{2}}{{c}}{{{SHORT.get(d, d)}}}' for d in datas) + '\\\\\n'
s += ''.join(f'\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}' for i in range(len(datas))) + '\n'
s += ' ' + ' & AUC [CI] & $p$' * len(datas) + '\\\\\\midrule\n'
for m in keys:
    s += METHOD.get(m, m)
    for d in datas:
        r = a[(a.data == d) & (a.key == m)]
        if len(r):
            r = r.iloc[0]
            best = r.auc >= a[a.data == d].auc.max() - 1e-9
            v = num(r.auc)
            v = f'\\textbf{{{v}}}' if best else v
            s += f' & {v} [{num(r.lo)},{num(r.hi)}] & {pfmt(r.p_holm) if m != "dks" else ""}'
        else:
            s += ' & -- & --'
    s += '\\\\\n'
s += '\\bottomrule\\end{tabular}\\end{table*}\n'
w('tab_auc.tex', s)

# ---- KIMORE
k = pd.read_csv(os.path.join(F, 'table_kimore.csv'))
exs = ['k_arm_lift', 'k_trunk_tilt', 'k_trunk_rot', 'k_pelvis_rot', 'k_squat']
hdr = ['Arm lift', 'Trunk tilt', 'Trunk rot.', 'Pelvis rot.', 'Squat']
COMPN = {'amplitude': 'amplitude', 'end_range': 'end range', 'shape': 'shape', 'tempo': 'tempo', 'smoothness': 'smoothness',
         'secondary': 'secondary', 'compensation': 'compensation', 'posture': 'posture'}
s = ('\\begin{table*}[t]\\centering\\caption{KIMORE: Spearman $\\rho$ between trial score and clinical total score (TS), per exercise and averaged '
     '(95\\,\\% subject-cluster bootstrap CI; Holm-corrected $p$ vs.\\ DKS). Supervised: ridge regression. The lower block gives each DKS component on its own.}\\label{tab:kimore}\n')
s += '\\setlength{\\tabcolsep}{2.2pt}\\footnotesize\n\\begin{tabular}{l' + 'c' * 5 + 'cc}\\toprule\n'
s += 'Method & ' + ' & '.join(hdr) + ' & Mean [CI] & $p$\\\\\\midrule\n'
for _, r in k.iterrows():
    if r.key.startswith('c_'):
        name = '\\quad ' + COMPN[r.key[2:]]
    else:
        name = METHOD.get(r.key, r.method)
    if r.key == 'c_amplitude':
        s += '\\midrule\\multicolumn{8}{l}{\\emph{DKS components}}\\\\\n'
    cis = f' [{num(r.lo)},{num(r.hi)}]' if np.isfinite(r.get('lo', np.nan)) else ''
    s += name + ''.join(f' & {num(r[e])}' for e in exs) + f' & {num(r.mean_rho)}{cis} & {pfmt(r.p_holm) if r.key != "dks" else ""}\\\\\n'
s += '\\bottomrule\\end{tabular}\\end{table*}\n'
w('tab_kimore.tex', s.replace(' & --\\\\', ' & \\\\'))

# ---- counting (rows: counters; columns: data and window)
c = pd.read_csv(os.path.join(F, 'table_counting.csv'))
CNTN = {'DKS, self-adaptive': 'DKS, self-adaptive', 'DKS, reference-adaptive': 'DKS, reference-adaptive',
        'Autocorrelation (Chander-style)': 'Autocorrelation', 'Fixed 2° prominence (previous system)': 'Fixed 2$^\\circ$ prominence'}
colsC = [(d, wnd) for d in dict.fromkeys(c.data) for wnd in ['whole recording', 'annotated span']
         if len(c[(c.data == d) & (c.window == wnd)]) and (wnd == 'whole recording' or 'mocap 3D' in d)]
nrec = {d: int(c[c.data == d].n.iloc[0]) for d in dict.fromkeys(c.data)}
s = ('\\begin{table*}[t]\\centering\\caption{Repetition counting on unsegmented recordings ($n$: recordings; span: within the annotated span of R24 3D): '
     'mean absolute error with 95\\,\\% CI from an i.i.d.\\ bootstrap over recordings (500 resamples), and exact-count rate. '
     'Autocorrelation adapted from Chander et al.~\\cite{chander2025}; fixed prominence as in~\\cite{ullah2025}. Bold: lowest MAE per column.}\\label{tab:count}\n')
s += '\\setlength{\\tabcolsep}{3pt}\\scriptsize\n\\begin{tabular}{l' + 'rc' * len(colsC) + '}\\toprule\n'
s += 'Counter' + ''.join(f' & \\multicolumn{{2}}{{c}}{{{SHORT.get(d, d)}{" span" if wnd == "annotated span" else ""} ($n={nrec[d]}$)}}' for d, wnd in colsC) + '\\\\\n'
s += ''.join(f'\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}' for i in range(len(colsC))) + '\n'
s += ' ' + ' & MAE [CI] & Exact' * len(colsC) + '\\\\\\midrule\n'
for m in CNTN:
    s += CNTN[m]
    for d, wnd in colsC:
        r = c[(c.data == d) & (c.window == wnd) & (c.method == m)]
        if not len(r):
            s += ' & -- & --'
            continue
        r = r.iloc[0]
        best = r.MAE <= c[(c.data == d) & (c.window == wnd)].MAE.min() + 1e-9
        v = f'\\textbf{{{num(r.MAE)}}}' if best else num(r.MAE)
        s += f' & {v} [{num(r.lo)},{num(r.hi)}] & {num(r.exact)}'
    s += '\\\\\n'
s += '\\bottomrule\\end{tabular}\\end{table*}\n'
w('tab_count.tex', s)

# ---- ablation (all columns from the final method's deviation tables)
sm = json.load(open(os.path.join(F, 'summary.json')))
rows = [('DKS (six scored components, geometric mean)', 'dks'),
        ('\\quad with tempo and smoothness aggregated', 'abl_with_ts'),
        ('\\quad secondary from peak/trough only', 'abl_sec_peak'),
        ('\\quad both of the above, no posture', 'dks7')] + \
       [(f'\\quad without {x.replace("_", " ")}', f'abl_no_{x}') for x in
        ['amplitude', 'end_range', 'shape', 'secondary', 'compensation', 'posture']] + \
       [('\\quad DBA instead of median template', 'dks_dba'), ('\\quad reference from one subject only', 'dks_oneref'),
        ('\\quad arithmetic mean of components', 'dks_mean'), ('\\quad minimum component', 'dks_min')]
cols = [('uiprmd', 'UI-PRMD$^\\dagger$'), ('rehab3d', 'R24 3D'), ('rehab_c17', 'c17-proj'), ('rehab_c18', 'c18-proj'),
        ('rehab_mp17', 'MP-c17'), ('rehab_mp18', 'MP-c18'), ('kimore', 'KIMORE $\\rho$')]
cols = [c_ for c_ in cols if f'ablation_{c_[0]}' in sm]
s = ('\\begin{table*}[t]\\centering\\caption{Ablation (macro ROC-AUC; KIMORE: mean Spearman $\\rho$ with the clinical score). Each row changes one design choice of DKS; '
     'the lower block scores each component on its own. Only DKS, the next three rows and the row without posture were development candidates; the other rows are post-hoc analyses. $^\\dagger$Development set.}\\label{tab:abl}\n')
s += '\\setlength{\\tabcolsep}{3pt}\\footnotesize\n\\begin{tabular}{l' + 'c' * len(cols) + '}\\toprule\nVariant & ' + ' & '.join(c_[1] for c_ in cols) + '\\\\\\midrule\n'
for lab, key in rows:
    s += lab + ''.join(f' & {num(sm[f"ablation_{c_}"].get(key, np.nan))}' for c_, _ in cols) + '\\\\\n'
s += '\\midrule\n'
for x in ['amplitude', 'end_range', 'shape', 'tempo', 'smoothness', 'secondary', 'compensation', 'posture']:
    s += f'only {x.replace("_", " ")}' + ''.join(f' & {num(sm[f"ablation_{c_}"].get("c_" + x, np.nan))}' for c_, _ in cols) + '\\\\\n'
s += '\\bottomrule\\end{tabular}\\end{table*}\n'
w('tab_abl.tex', s)

# ---- specificity
sp = pd.read_csv(os.path.join(F, 'table_specificity.csv'), index_col=0)
s = ('\\begin{table}[t]\\centering\\caption{Specificity: mean drop of each scalar component (columns) under each angle-level perturbation (rows) '
     'relative to the unperturbed correct repetitions of UI-PRMD and REHAB24-6. Negative: the component rose. Bold: drop above 0.1. '
     'The secondary column is the peak/trough term.}\\label{tab:spec}\n')
s += '\\setlength{\\tabcolsep}{2pt}\\scriptsize\n\\begin{tabular}{l' + 'c' * sp.shape[1] + '}\\toprule\nPerturbation & ' + ' & '.join(
    {'amplitude': 'Ampl.', 'end_range': 'End', 'shape': 'Shape', 'tempo': 'Tempo', 'smoothness': 'Smooth', 'secondary': 'Sec.',
     'compensation': 'Comp.'}[c_] for c_ in sp.columns) + '\\\\\\midrule\n'
lab = {'rom': 'Range $\\times$0.6', 'tempo': 'Duration $\\times$2', 'compensation': 'Comp.\\ +15$^\\circ$',
       'secondary': 'Sec.\\ +15$^\\circ$', 'tremor': 'Tremor 4$^\\circ$'}
for i, r in sp.iterrows():
    s += lab[i.split(' ')[0]] + ''.join(f' & {"\\textbf{" + num(v) + "}" if v > 0.1 else num(v)}' for v in r.values) + '\\\\\n'
s += '\\bottomrule\\end{tabular}\\end{table}\n'
w('tab_spec.tex', s)

# ---- agreement
COMPS = ['c_amplitude', 'c_end_range', 'c_shape', 'c_smoothness', 'c_secondary', 'c_compensation', 'c_posture']
if os.path.exists(os.path.join(F, 'table_agreement.csv')):
    from dks.evalkit import icc_2_1             # read-only use of the package's ICC
    g = pd.read_csv(os.path.join(F, 'table_agreement.csv'))
    srcs = list(dict.fromkeys(g.source))
    SRCN = {'mocap→cam 17 (2D)': 'c17-proj vs.\\ 3D', 'mocap→cam 18 (2D)': 'c18-proj vs.\\ 3D', 'MediaPipe cam 17': 'MP-c17 vs.\\ 3D',
            'MediaPipe cam 18': 'MP-c18 vs.\\ 3D', 'MediaPipe vs. projection, cam 17': 'MP-c17 vs.\\ c17-proj',
            'MediaPipe vs. projection, cam 18': 'MP-c18 vs.\\ c18-proj'}
    extra = {}                                   # component ICCs MediaPipe vs. projection, from the result files
    for cam, src in [('17', 'MediaPipe vs. projection, cam 17'), ('18', 'MediaPipe vs. projection, cam 18')]:
        fa, fb = os.path.join(RES, f'e2_rehab_c{cam}.csv'), os.path.join(RES, f'e2_rehab_mp{cam}.csv')
        if os.path.exists(fa) and os.path.exists(fb):
            m = pd.read_csv(fa).merge(pd.read_csv(fb), on=['tid', 'rep'], suffixes=('_p', '_m'))
            for c_ in COMPS:
                x, y = m[f'{c_}_p'].values, m[f'{c_}_m'].values
                ok = np.isfinite(x) & np.isfinite(y)
                extra[(src, c_)] = icc_2_1(x[ok], y[ok])
    nrep = int(g.n.max())
    s = (f'\\begin{{table*}}[t]\\centering\\caption{{Agreement of REHAB24-6 repetition-level results between pose sources ({nrep:,} repetitions, annotated windows). '
         'Rows 1--4: against the 3D motion-capture scores; rows 5--6: MediaPipe against the exact 2D projection of the motion-capture skeleton into the same camera, '
         'which isolates estimator error from viewing geometry. ICC(2,1), with Bland--Altman bias $\\pm$ 1.96\\,SD in brackets for the score and the primary range.}\\label{tab:agree}\n')
    s += '\\setlength{\\tabcolsep}{3pt}\\footnotesize\n\\begin{tabular}{lcc' + 'c' * len(COMPS) + '}\\toprule\n'
    s += 'Sources & DKS score & Primary range & ' + ' & '.join(COMPN[x[2:]].replace('compensation', 'comp.').replace('smoothness', 'smooth.').replace('secondary', 'sec.') for x in COMPS) + '\\\\\\midrule\n'
    for src in srcs:
        def cell(sc, deg=False):
            r = g[(g.source == src) & (g.score == sc)]
            if not len(r):
                return '--'
            r = r.iloc[0]
            return f'{num(r.icc)} ({snum(r.bias, 0)}$\\pm${r.loa:.0f}$^\\circ$)' if deg else f'{num(r.icc)} ({snum(r.bias, 2)}$\\pm${r.loa:.2f})'
        s += SRCN.get(src, src) + ' & ' + cell('dks') + ' & ' + cell('primary ROM (deg)', True)
        for c_ in COMPS:
            r = g[(g.source == src) & (g.score == c_)]
            s += ' & ' + (num(r.icc.iloc[0]) if len(r) else num(extra.get((src, c_), np.nan)))
        s += '\\\\\n'
    s += '\\bottomrule\\end{tabular}\\end{table*}\n'
    w('tab_agree.tex', s)

# ---- agreement by camera view (primary range)
if os.path.exists(os.path.join(F, 'table_view.csv')):
    v = pd.read_csv(os.path.join(F, 'table_view.csv'))
    EXN = {'r_arm_abduction': 'Arm abduction', 'r_arm_vw': 'Arm VW', 'r_pushup': 'Push-up', 'r_leg_abduction': 'Leg abduction',
           'r_lunge': 'Lunge', 'r_squat': 'Squat'}
    INPLANE = {'r_arm_abduction': 'frontal', 'r_arm_vw': 'frontal', 'r_leg_abduction': 'frontal', 'r_lunge': 'sagittal',
               'r_squat': 'sagittal', 'r_pushup': 'sagittal'}
    VAB = {'frontal': 'front', 'sagittal': 'side', 'oblique': 'obl.'}
    other = {'frontal': 'sagittal', 'sagittal': 'frontal', 'oblique': 'oblique'}
    s = ('\\begin{table}[t]\\centering\\caption{REHAB24-6 primary range by camera view: ICC(2,1) with the 3D range, for the exact projections (with the mean range bias, projection minus 3D, in degrees) and for MediaPipe. '
         'Views derived from the dataset\'s camera-17 orientation annotation (camera 18 taken as the complementary view). '
         '$^\\ast$Motion in the image plane of that camera.}\\label{tab:view}\n')
    s += '\\setlength{\\tabcolsep}{2pt}\\scriptsize\n\\begin{tabular}{lrlcclcc}\\toprule\n'
    s += ' & & \\multicolumn{3}{c}{Camera 17} & \\multicolumn{3}{c}{Camera 18}\\\\\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\n'
    s += 'Exercise & $n$ & view & proj. & MP & view & proj. & MP\\\\\\midrule\n'
    for ex in EXN:
        for v17 in ['frontal', 'oblique', 'sagittal']:
            r17 = v[(v.source == 'rehab_c17') & (v.exercise == ex) & (v.view == v17)]
            if not len(r17):
                continue
            v18 = other[v17]

            def g_(src, view):
                r = v[(v.source == src) & (v.exercise == ex) & (v.view == view)]
                if not len(r):
                    return '--'
                b = r.rom_bias.iloc[0]
                return num(r.icc_rom.iloc[0]) + (f' ({"+" if round(b) > 0 else "$-$" if round(b) < 0 else ""}{abs(b):.0f})' if src in ('rehab_c17', 'rehab_c18') else '')
            mk = lambda vv: VAB[vv] + ('$^\\ast$' if INPLANE[ex] == vv else '')
            s += (f'{EXN[ex]} & {int(r17.n.iloc[0])} & {mk(v17)} & {g_("rehab_c17", v17)} & {g_("rehab_mp17", v17)} & '
                  f'{mk(v18)} & {g_("rehab_c18", v18)} & {g_("rehab_mp18", v18)}\\\\\n')
    s += '\\bottomrule\\end{tabular}\\end{table}\n'
    w('tab_view.tex', s)

# ---- noise
if os.path.exists(os.path.join(F, 'table_noise.csv')):
    n = pd.read_csv(os.path.join(F, 'table_noise.csv'))
    bad = 0                                       # repetitions without a finite keypoint-DTW distance in any noise run
    for f in glob.glob(os.path.join(RES, 'e4n_*.csv')):
        d = pd.read_csv(f, usecols=lambda x: x in ('b_kp_dtw',))
        if 'b_kp_dtw' in d:
            bad = max(bad, int((~np.isfinite(d.b_kp_dtw.astype(float))).sum()))
    note = (f' For keypoint DTW, at most {bad} repetitions per run without a finite distance are excluded.' if bad else '')
    s = ('\\begin{table}[t]\\centering\\caption{Synthetic pose error (temporally correlated noise of standard deviation $\\sigma_n$ per axis; '
         'Drop: dropout in 150\\,ms bursts covering about 18\\,\\% of the frames): ICC(2,1) of DKS scores with the clean scores, and macro AUC of five of the methods '
         '(reference built from equally degraded data).' + note + '}\\label{tab:noise}\n')
    s += '\\setlength{\\tabcolsep}{2pt}\\scriptsize\n\\begin{tabular}{lcccccccc}\\toprule\nData & $\\sigma_n$ (cm) & Drop & ICC DKS & DKS & Ang.\\ DTW & Kp DTW & Kp NCC & Superv.\\\\\\midrule\n'
    last = None
    for _, r in n.iterrows():
        if last is not None and r.data != last:
            s += '\\midrule\n'
        s += (f'{SHORT.get(r.data, r.data) if r.data != last else ""} & {r.sigma_cm:.0f} & {"yes" if r.dropout > 0 else "no"} & {num(r.icc_dks)} & {num(r.auc_dks)} & '
              f'{num(r.auc_b_angle_dtw)} & {num(r.auc_b_kp_dtw)} & {num(r.auc_b_ncc_kp)} & {num(r.auc_sup_lr)}\\\\\n')
        last = r.data
    s += '\\bottomrule\\end{tabular}\\end{table}\n'
    w('tab_noise.tex', s)

# ---- clinician rating study
WORDS = {2: 'two', 3: 'three', 4: 'four', 5: 'five', 6: 'six', 7: 'seven', 8: 'eight', 9: 'nine', 10: 'ten'}
if os.path.exists(os.path.join(RSD, 'rho.csv')):
    rho = pd.read_csv(os.path.join(RSD, 'rho.csv'))
    dvm = pd.read_csv(os.path.join(RSD, 'dks_vs_methods.csv'))
    rs = json.load(open(os.path.join(RSD, 'summary.json')))
    srcs = ['rehab3d', 'rehab_c17', 'rehab_c18', 'rehab_mp17', 'rehab_mp18']
    SN = {'rehab3d': 'R24 3D', 'rehab_c17': 'c17-proj', 'rehab_c18': 'c18-proj', 'rehab_mp17': 'MP-c17', 'rehab_mp18': 'MP-c18'}
    meth = ['dks', 'dks_cal', 'sup_lr', 'b_guo_fused', 'b_angle_dtw', 'b_kp_dtw', 'b_ncc_kp']
    MS = dict(METHOD, b_ncc_kp='Keypoint NCC', dks_cal='DKS, calibrated')
    s = (f'\\begin{{table}}[t]\\centering\\caption{{Spearman $\\rho$ between method score and the mean quality rating of {WORDS.get(len(rs["raters"]), str(len(rs["raters"])))} physiotherapists '
         f'({rs["n_items"]} REHAB24-6 clips, {rs["n_subjects"]} subjects), per pose source; DKS with 95\\,\\% subject-cluster bootstrap CI. '
         '$^\\ast$Difference to DKS significant after Holm correction over 30 comparisons.}\\label{tab:rating}\n')
    s += '\\setlength{\\tabcolsep}{2.5pt}\\scriptsize\n\\begin{tabular}{l' + 'c' * len(srcs) + '}\\toprule\nMethod & ' + ' & '.join(SN[x] for x in srcs) + '\\\\\\midrule\n'
    for m in meth:
        s += MS[m]
        for x in srcs:
            r = rho[(rho.source == x) & (rho.method == m)].iloc[0]
            star = ''
            if m != 'dks':
                p_ = dvm[(dvm.source == x) & (dvm.method == m)].p_holm
                star = '$^\\ast$' if len(p_) and p_.iloc[0] < 0.05 else ''
            best = r.rho >= rho[rho.source == x].rho.max() - 1e-9
            s += ' & ' + (f'\\textbf{{{num(r.rho)}}}' if best else num(r.rho)) + star
        s += '\\\\\n'
        if m == 'dks':
            s += ' ' + ''.join(f' & {{\\tiny[{num(rho[(rho.source == x) & (rho.method == m)].rho_lo.iloc[0])}, '
                               f'{num(rho[(rho.source == x) & (rho.method == m)].rho_hi.iloc[0])}]}}' for x in srcs) + '\\\\\n'
    s += '\\bottomrule\\end{tabular}\\end{table}\n'
    w('tab_rating.tex', s)
print('tables written')
