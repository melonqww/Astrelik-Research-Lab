"""Visualize completed, audited comparison; no data or inference are modified."""
import csv
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT=Path(__file__).resolve().parents[1]
LABELS={'baseline':'Обычная модель','repeat':'Повтор слоя','two_attempts':'Две обычные попытки'}
COLORS={'baseline':'#4161b5','repeat':'#db8057','two_attempts':'#3b9378'}

def main(source,output):
    with (source/'metrics.csv').open(encoding='utf-8',newline='') as f:
        rows={(x['model'],x['mode']):x for x in csv.DictReader(f) if x['family']=='all'}
    with (source/'paired.csv').open(encoding='utf-8',newline='') as f:
        pairs=list(csv.DictReader(f))
    if not pairs:raise ValueError('Missing paired comparisons')
    models=['0.8B','2B'];modes=['baseline','repeat','two_attempts']
    if set(rows)!={(m,k) for m in models for k in modes}:raise ValueError('Missing or unexpected metrics')
    tasks={int(x['tasks']) for x in rows.values()};groups={int(x['groups']) for x in rows.values()}
    if len(tasks)!=1 or len(groups)!=1:raise ValueError('Unexpected data shape')
    ntasks=tasks.pop();ngroups=groups.pop()
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,2,figsize=(11.6,5.2),layout='constrained')
    fig.suptitle('Рекуррентность и ограничение времени',fontsize=15,fontweight='bold',x=.06,ha='left')
    y_positions=[5.0,2.0]
    for ax in axes:ax.set_axisbelow(True);ax.grid(axis='x',color='#e5e9f0',linewidth=.8)
    for j,model in enumerate(models):
        for i,mode in enumerate(modes):
            y=y_positions[j]-i*.65;row=rows[(model,mode)];correct=int(row['correct']);seconds=float(row['wall_seconds_median'])
            axes[0].barh(y,correct,height=.48,color=COLORS[mode]);axes[0].text(correct+.25,y,f'{correct}/{ngroups}',va='center',fontsize=9)
            axes[1].barh(y,seconds,height=.48,color=COLORS[mode]);axes[1].text(seconds+1,y,f'{seconds:.1f} с',va='center',fontsize=9)
    for ax in axes:ax.set_yticks([4.35,1.35],models)
    axes[0].set_xlim(0,ngroups*1.18);axes[0].set_xlabel('Строго верных ответов');axes[0].set_title('Качество',loc='left',fontweight='bold')
    xmax=max(float(x['wall_seconds_median']) for x in rows.values());axes[1].set_xlim(0,max(3,xmax*1.2));axes[1].set_xlabel('Медиана времени группы, с');axes[1].set_title('Фактически использованное время',loc='left',fontweight='bold')
    fig.legend(handles=[Patch(color=COLORS[m],label=LABELS[m]) for m in modes],loc='lower center',bbox_to_anchor=(.5,-.09),ncol=3,frameon=False,fontsize=9)
    fig.text(.06,-.13,f'{ntasks} задач; {ngroups} ответов на режим включают повторные seed. Равный потолок времени не равен равным FLOP.',fontsize=9,color='#505866')
    output.mkdir(parents=True,exist_ok=True)
    for ext in ['png','svg']:fig.savefig(output/f'results.{ext}',dpi=180,bbox_inches='tight',facecolor='white')
    plt.close(fig)

if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
