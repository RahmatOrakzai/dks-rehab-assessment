"""Figures 2-5 of the paper from the result tables (Figure 1: make_pipeline_fig.py).
  fig_label_efficiency  AUC against the number of other people whose repetitions are available
  fig_components        AUC of each component per exercise, REHAB24-6 motion capture, population reference
  fig_dose_response     component scores under graded angle-level perturbations
  fig_range_reduction   detection of a joint-level reduction of the range of motion, all methods
Usage: python scripts/make_paper_figures.py <results dir> <out dir>"""
import os, sys
import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from sklearn.metrics import roc_auc_score

mpl.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.linewidth': .6, 'pdf.fonttype': 42,
                     'axes.edgecolor': '#444444', 'xtick.major.width': .6, 'ytick.major.width': .6,
                     'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'axes.titlesize': 7.5, 'axes.labelsize': 7})
BLUE, RED, GRAY, LIGHT, INK = '#1f5fa8', '#c0392b', '#7f8c8d', '#b9bec4', '#222222'
COMP = [('amplitude', 'Amplitude'), ('end_range', 'End range'), ('shape', 'Shape'), ('secondary', 'Secondary'),
        ('compensation', 'Compensation'), ('posture', 'Posture'), ('tempo', 'Tempo*'), ('smoothness', 'Smoothness*')]


def save(fig, out, name):
    fig.savefig(os.path.join(out, name + '.pdf'), bbox_inches='tight', pad_inches=.02)
    plt.close(fig)


def clean(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color='#e5e7ea', lw=.5); ax.set_axisbelow(True)


def label_efficiency(res, out):
    tab = pd.read_csv(os.path.join(res, 'personal_checks', 'table_personal.csv'))
    fig, axes = plt.subplots(1, 2, figsize=(5.52, 2.6), sharey=True)
    for ax, src, lab, title in ((axes[0], 'rehab3d', 'R24 3D', 'Motion capture (R24 3D)'),
                                (axes[1], 'rehab_mp17', 'MP-c17', 'MediaPipe video (MP-c17)')):
        c = pd.read_csv(os.path.join(res, 'personal_checks', f'table_curve_{src}.csv'))
        full = tab[tab.source == lab].set_index('method').auc
        n = list(c.n) + [9]
        ax.plot(n, list(c.stgcn) + [full['st_loso']], 'o-', color=RED, lw=1.2, ms=3.5, label='ST-GCN (labeled data of $n$ people)')
        ax.plot(n, list(c.dks_personal) + [full['pmix_dks']], 's-', color=BLUE, lw=1.2, ms=3.5, label='DKS, personal reference')
        ax.plot(n, list(c.dks_population) + [full['loso_dks']], '^--', color=GRAY, lw=1, ms=3.5, label='DKS, population reference')
        ax.axhline(full['pers_b_angle_dtw'], color='black', lw=1, ls=':', label='Angle DTW, personal reference')
        ax.set_xscale('log', base=2); ax.set_xticks(n, [str(x) for x in n]); ax.minorticks_off()
        ax.set_xlabel('Other people ($n$)'); ax.set_title(title); ax.set_ylim(.55, .88); ax.grid(alpha=.3, lw=.5)
    axes[0].set_ylabel('Macro AUC'); fig.tight_layout()
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(.5, .02), ncol=2, frameon=False, fontsize=6.5)
    save(fig, out, 'fig_label_efficiency')


def components(res, out):
    d = pd.read_csv(os.path.join(res, 'e2_rehab3d.csv'))
    ex = [('r_arm_abduction', 'Arm\nabduction'), ('r_arm_vw', 'Arm VW'), ('r_pushup', 'Push-up'),
          ('r_leg_abduction', 'Leg\nabduction'), ('r_lunge', 'Lunge'), ('r_squat', 'Squat')]
    by = {e: d[d.exercise == e] for e, _ in ex}
    H = np.array([[roc_auc_score(by[e].correct, by[e]['c_' + c]) for e, _ in ex] for c, _ in COMP])
    cm = LinearSegmentedColormap.from_list('div', ['#b8501f', '#f0efec', BLUE])
    fig, ax = plt.subplots(figsize=(4.7, 2.75)); ys = [0, 1, 2, 3, 4, 5, 6.25, 7.25]
    for i, y in enumerate(ys):
        for j, v in enumerate(H[i]):
            ax.add_patch(plt.Rectangle((j + .02, y + .03), .96, .94, color=cm(np.clip((v - .1) / .8, 0, 1)), lw=0))
            ax.text(j + .5, y + .5, f'{v:.2f}', ha='center', va='center', color='white' if abs(v - .5) > .25 else INK)
    ax.set_xlim(0, 6); ax.set_ylim(8.3, 0); ax.tick_params(length=0)
    ax.set_xticks(np.arange(6) + .5, [l for _, l in ex]); ax.set_yticks([y + .5 for y in ys], [l for _, l in COMP])
    ax.spines[:].set_visible(False)
    cb = fig.colorbar(mpl.cm.ScalarMappable(mpl.colors.Normalize(.1, .9), cm), ax=ax, fraction=.035, pad=.02, ticks=[.1, .3, .5, .7, .9])
    cb.set_label('AUC'); cb.outline.set_visible(False)
    save(fig, out, 'fig_components')


def dose_response(res, out):
    d = pd.read_csv(os.path.join(res, 'e3_perturb.csv'))
    panels = [('rom', 'Range', 'Scaling factor α', ['amplitude', 'end_range']), ('tempo', 'Duration', 'Scaling factor', ['tempo']),
              ('compensation', 'Compensation', 'Added angle (°)', ['compensation']),
              ('secondary', 'Secondary', 'Added angle (°)', ['secondary']), ('tremor', 'Tremor', 'Amplitude (°)', ['smoothness'])]
    names = [c for c, _ in COMP if c != 'posture']
    fig, axes = plt.subplots(1, 5, figsize=(6.6, 1.75), sharey=True)
    for ax, (kind, title, xl, target) in zip(axes, panels):
        m = d[d.kind == kind].groupby('level')[names].mean()
        for c in names:
            if c not in target:
                ax.plot(m.index, m[c], color=LIGHT, lw=1)
        for c, ls, mk, mf in zip(target, ['-', '--'], ['o', 's'], [BLUE, 'white']):
            ax.plot(m.index, m[c], color=BLUE, lw=1.6, ls=ls, marker=mk, ms=3, mfc=mf)
        ax.set_title(title); ax.set_xlabel(xl); ax.set_ylim(0, 1.02); clean(ax)
        if kind == 'rom':
            ax.invert_xaxis()
    axes[0].set_ylabel('Mean component score'); fig.tight_layout(w_pad=.6)
    h = [Line2D([], [], color=BLUE, lw=1.6, marker='o', ms=3, label='Corresponding component (amplitude for range)'),
         Line2D([], [], color=BLUE, lw=1.6, ls='--', marker='s', ms=3, mfc='white', label='End range'),
         Line2D([], [], color=LIGHT, lw=1, label='Other components')]
    fig.legend(handles=h, loc='upper center', bbox_to_anchor=(.5, .03), ncol=3, frameon=False, fontsize=6.5)
    save(fig, out, 'fig_dose_response')


def range_reduction(res, out):
    d = pd.read_csv(os.path.join(res, 'e3b_perturb_kp.csv')).replace([np.inf, -np.inf], np.nan)
    series = [('amplitude', 'DKS, amplitude component', BLUE, '--', 's', 'white'), ('dks', 'DKS, overall score', BLUE, '-', 's', BLUE),
              ('b_angle_dtw', 'Angle DTW', INK, '-', 'o', INK), ('b_guo_fused', 'Keypoint+angle DTW', '#8a6d00', '-', 'D', 'white'),
              ('b_kp_dtw', 'Keypoint DTW', '#1a9468', '-', '^', '#1a9468'), ('b_ncc_kp', 'Keypoint NCC', RED, '-', 'v', RED)]
    base, rows = d[d.alpha == 1], []
    for a in (.8, .6, .4):
        m = base.merge(d[d.alpha == a], on=['dataset', 'exercise', 'tid', 'rep'], suffixes=('_0', '_a')); r = dict(alpha=a)
        for c, *_ in series:
            v = []
            for _, g in m.groupby('exercise'):
                y = np.r_[np.ones(len(g)), np.zeros(len(g))]; s = np.r_[g[c + '_0'], g[c + '_a']]; ok = np.isfinite(s)
                v.append(roc_auc_score(y[ok], s[ok]))
            r[c] = np.mean(v)
        rows.append(r)
    t = pd.DataFrame(rows); print(t.round(3).to_string(index=False))
    fig, ax = plt.subplots(figsize=(4.6, 2.1))
    for c, lab, col, ls, mk, mf in series:
        ax.plot(t.alpha, t[c], color=col, ls=ls, marker=mk, mfc=mf, ms=4, lw=1.4, label=lab)
    ax.axhline(.5, color='#888888', lw=.7, ls=':'); ax.set_xlim(.82, .38); ax.set_ylim(.45, 1.02); ax.set_xticks([.8, .6, .4])
    ax.set_xlabel('Scaling factor α of the joint displacement'); ax.set_ylabel('AUC (original vs. reduced)'); clean(ax)
    ax.legend(loc='center left', bbox_to_anchor=(1.01, .5), frameon=False)
    save(fig, out, 'fig_range_reduction')


if __name__ == '__main__':
    res, out = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    for f in (label_efficiency, components, dose_response, range_reduction):
        f(res, out)
