"""Create a compact technical chart from independently audited reader answers."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
with (ROOT/'metrics/reader_answers.csv').open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
policies=['append_first','append_latest_scoped','replace_latest']
labels=['Первая версия','Последняя по ключу','Замена по ключу']
colors=['#c5784f','#3b779f','#4f977c']
fig,axs=plt.subplots(1,2,figsize=(11,5),layout='constrained',sharey=True)
for ax,model in zip(axs,['Qwen3.5-0.8B','Qwen3.5-2B']):
    for i,policy in enumerate(policies):
        for j,(kind,role) in enumerate([('update','incoming'),('coexist','unaffected')]):
            subset=[r for r in rows if (r['model'],r['kind'],r['role'],r['policy'])==(model,kind,role,policy)]
            if len(subset)!=6:raise ValueError('unexpected panel')
            score=sum(r['correct']=='True' for r in subset)
            x=j+(i-1)*0.23;ax.bar(x,score,width=.22,color=colors[i],label=labels[i] if j==0 else None)
            ax.text(x,score+.09,str(score),ha='center',fontsize=9)
    ax.set_title(model,fontweight='bold');ax.set_ylim(0,7);ax.set_yticks(range(7));ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    ax.set_xticks([0,1],['Обновлённый факт','Другой факт\nпри сосуществовании'])
axs[0].set_ylabel('Точных ответов из 6')
fig.suptitle('Ответы модели по извлечённой записи',fontweight='bold',fontsize=14)
fig.legend(*axs[0].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False)
out=ROOT/'figures';out.mkdir(parents=True,exist_ok=True)
for ext in ('png','svg'):fig.savefig(out/f'reader.{ext}',dpi=180)
