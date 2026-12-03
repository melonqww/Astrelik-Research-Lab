"""Render technical chart from the published CSV files."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
def read(name):
    with (ROOT/'metrics'/name).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
r=read('retrieval.csv');a=read('reader.csv')
names=['bm25','embedding','qwen-0.8b','qwen-2b'];labels=['BM25','Qwen3-Embedding','Qwen3.5-0.8B','Qwen3.5-2B'];colors=['#c1794d','#4a91a0','#5275b8','#775b9b']
panels=[[sum(x['method']==n and x['hit1']=='True' for x in r) for n in names],
        [sum(x['method']==n and x['false_answer']=='True' for x in r) for n in names],
        [sum(x['method']==n and x['strict_exact']=='True' for x in a) for n in names]]
fig,axes=plt.subplots(1,3,figsize=(12,4.9),layout='constrained')
for ax,values,limit,title,suffix in zip(axes,panels,[15,3,18],['Нашли запись','Выдали запись без ответа','Точный ответ читателя'],['/15','/3','/18']):
    ys=list(range(4));ax.barh(ys,values,color=colors);ax.invert_yaxis();ax.set_xlim(0,limit*1.22)
    for y,x in enumerate(values):ax.text(x+.12,y,f'{x}{suffix}',va='center',fontsize=9)
    ax.set_yticks(ys,labels if ax is axes[0] else []);ax.set_title(title,fontsize=11,loc='left',fontweight='bold');ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
fig.suptitle('Поиск и ответы по памяти: ограниченный набор',fontweight='bold',fontsize=14)
fig.text(.5,-.045,'18 синтетических сценариев; 15 ответимых и 3 без ответа. Читатель одинаковый: Qwen3.5-2B.',ha='center',fontsize=9)
for ext in ('png','svg'):fig.savefig(ROOT/'figures'/f'retrieval.{ext}',dpi=180,bbox_inches='tight')
