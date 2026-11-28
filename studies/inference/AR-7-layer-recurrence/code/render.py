"""Render the primary AR-7 figure from the regraded CSV table."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]

def main():
    with (ROOT/'metrics/three-seed.csv').open(encoding='utf-8',newline='') as source:
        rows={(r['model'],r['mode']):r for r in csv.DictReader(source)}
    models=['0.8B','2B'];colors=['#4161b5','#da8157']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,
                         'axes.spines.right':False,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,2,figsize=(11,4.6),layout='constrained')
    fig.suptitle('AR-7 · Повторение слоя Qwen3.5',fontsize=16,fontweight='bold',x=.055,ha='left')
    for ax in axes:ax.set_axisbelow(True);ax.grid(axis='x',color='#e8ebf1',linewidth=.8)
    for j,model in enumerate(models):
        for i,mode in enumerate(['baseline','repeat']):
            y=3-j*2-i*.65;value=int(rows[(model,mode)]['correct'])
            axes[0].barh(y,value,height=.48,color=colors[i]);axes[0].text(value+.25,y,f'{value}/24',va='center',fontsize=10)
    axes[0].set_yticks([2.675,.675],['0.8B','2B']);axes[0].set_xlim(0,26.7);axes[0].set_xticks([0,6,12,18,24]);axes[0].set_xlabel('Завершённые верные ответы из 24');axes[0].set_title('Строгая оценка',loc='left',fontweight='bold')
    for j,model in enumerate(models):
        row=rows[(model,'repeat')]
        for i,key in enumerate(['paired_gains','paired_losses']):
            y=3-j*2-i*.65;value=int(row[key]);axes[1].barh(y,value,height=.48,color=colors[i]);axes[1].text(value+.15,y,str(value),va='center',fontsize=10)
    axes[1].set_yticks([2.675,.675],['0.8B','2B']);axes[1].set_xlim(0,12);axes[1].set_xticks([0,3,6,9,12]);axes[1].set_xlabel('Парные исходы из 24');axes[1].set_title('Изменения относительно baseline',loc='left',fontweight='bold')
    from matplotlib.patches import Patch
    axes[0].legend(handles=[Patch(color=colors[0],label='Обычная модель'),Patch(color=colors[1],label='Повтор слоя')],loc='center right',frameon=False,fontsize=9)
    axes[1].legend(handles=[Patch(color=colors[0],label='Выигрыш'),Patch(color=colors[1],label='Потеря')],loc='center right',frameon=False,fontsize=9)
    fig.text(.055,-.04,'8 синтетических задач × 3 seed; 24 ответа — не 24 независимые задачи. Экспериментальный результат.',fontsize=9,color='#505866')
    for suffix in ['png','svg']:fig.savefig(ROOT/f'figures/primary.{suffix}',dpi=180,bbox_inches='tight',facecolor='white')
    svg=ROOT/'figures/primary.svg'
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text(encoding='utf-8').splitlines())+'\n', encoding='utf-8')
    plt.close(fig)

if __name__=='__main__':main()
