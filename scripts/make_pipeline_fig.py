"""Fig. 1: DKS pipeline. Usage: python scripts/make_pipeline_fig.py <out dir>"""
import sys, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
boxes = ['Pose source\nVicon, Kinect,\nmocap, MediaPipe', 'Canonical joints\n12 keypoints\n+ up vector',
         'Joint angles\nEq. (1),\n4 Hz low-pass', 'Repetitions\nprominence from\nclip or reference',
         'Components vs.\nreference\n($\\mathcal{P}$, $\\mathcal{Q}$)', 'Score + feedback\ngeometric mean,\nweakest component']
fig, ax = plt.subplots(figsize=(7.16, 1.7))
ax.set_xlim(0, 6); ax.set_ylim(0, 1.7); ax.axis('off')
for i, t in enumerate(boxes):
    ax.add_patch(FancyBboxPatch((i + 0.05, 0.42), 0.86, 0.7, boxstyle='round,pad=0.02', fc='#eaf1fb', ec='#2c5d9c', lw=0.8))
    ax.text(i + 0.48, 0.77, t, ha='center', va='center', fontsize=5.6, family='serif')
    if i < 5:
        ax.annotate('', xy=(i + 1.04, 0.77), xytext=(i + 0.93, 0.77), arrowprops=dict(arrowstyle='->', lw=0.8))
ax.text(3, 1.42, 'Personal set $\\mathcal{P}$: three correct repetitions of the patient (medians, templates)\n'
        'Population set $\\mathcal{Q}$: correct repetitions of other people (robust scales only); no training, no error labels',
        ha='center', fontsize=6.3, family='serif')
ax.text(4.48, 0.22, 'scored: amplitude · end range · shape · secondary · compensation · posture\n'
        'feedback only: tempo · smoothness', ha='center', va='center', fontsize=5.8, family='serif', style='italic')
fig.savefig(os.path.join(out, 'fig_pipeline.pdf'), bbox_inches='tight')
fig.savefig(os.path.join(out, 'fig_pipeline.png'), dpi=200, bbox_inches='tight')
