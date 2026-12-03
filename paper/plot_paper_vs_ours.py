import csv, sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
rows = list(csv.DictReader(open(sys.argv[1])))
models = ['wav2vec2-base', 'HuBERT-base', 'wav2vec2-large', 'HuBERT-large']
plt.rcParams.update({'font.size': 15})
fig, axs = plt.subplots(2, 4, figsize=(19.2, 8.4), sharey='row')
for i, an in enumerate(['phone', 'word']):
    for j, m in enumerate(models):
        r = [x for x in rows if x['model'] == m and x['analysis'] == an]
        L = [int(x['stage'][1:]) for x in r]
        ax = axs[i, j]
        ax.plot(L, [float(x['paper']) for x in r], '-', color='#B8B8B8', lw=9, solid_capstyle='round', label='paper (from the PDF)')
        ax.plot(L, [float(x['authors_code']) for x in r], '--', color='#D9601A', lw=2.5, label="authors' code (on our server)")
        ax.plot(L, [float(x['ours']) for x in r], 'o-', color='#1F5FA0', lw=2, ms=5, label='ours')
        ax.set_title(f'{m}: CCA-{an}'); ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True)); ax.grid(alpha=.3); ax.set_ylim(0, 1)
        if i == 1: ax.set_xlabel('layer')
        if j == 0: ax.set_ylabel('PWCCA')
axs[0, 0].legend(loc='lower right', fontsize=13)
fig.tight_layout(); fig.savefig(sys.argv[2], dpi=100)
