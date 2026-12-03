"""Render audited v4 summaries, no model calls."""
import json,os,tempfile
from pathlib import Path
P=Path(__file__).resolve().parents[1]
plot_cache=tempfile.TemporaryDirectory(prefix='ar9-plot-')
os.environ['MPLCONFIGDIR']=plot_cache.name
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
r=json.loads((P/'metrics/summary.json').read_text(encoding='utf-8'))
assert r['audit']=='passed'
fig,ax=plt.subplots(1,3,figsize=(13,4.8),layout='constrained');styles=[('bm25','BM25','#b5633f','o'),('qwen-0.8b','Qwen3.5-0.8B','#3074ac','s'),('qwen-2b','Qwen3.5-2B','#7351a1','^')]
for name,label,color,marker in styles:
 rows=sorted([x for x in r['summary'] if x['method']==name and x['split']=='eval'],key=lambda x:x['messages'])
 for panel,key in zip(ax,['hit1','false_selection','reader_exact']):
  panel.plot([0,1],[x[key] for x in rows],label=label,color=color,marker=marker,linewidth=1.8,markersize=7,linestyle='--' if name=='bm25' else '-')
for panel,title,limit,denom in zip(ax,['Попадание в основную разметку','Ложный выбор при отсутствии факта','Строгое совпадение ответа'],[16,4,20],[16,4,20]):
 panel.set_title(title,fontsize=11);panel.set_xticks([0,1],['128','256']);panel.set_xlim(-.1,1.1);panel.set_ylim(-.5,limit+.5);panel.set_ylabel(f'Случаев из {denom}');panel.set_xlabel('Уникальных сообщений');panel.grid(axis='y',alpha=.2);panel.yaxis.set_major_locator(MaxNLocator(integer=True))
ax[0].legend(loc='lower left',fontsize=9)
fig.suptitle('Поиск в диалоговой памяти',fontsize=16)
fig.supxlabel('Одна оценочная история; размеры повторяют те же вопросы. Читатель — Qwen3.5-2B.',fontsize=9)
(P/'figures').mkdir(exist_ok=True)
for ext in ['png','svg']:fig.savefig(P/f'figures/memory.{ext}',dpi=180)
print('figures saved')

plt.close(fig)
plot_cache.cleanup()

import json,os,tempfile
from pathlib import Path
P=Path(__file__).resolve().parents[1];tmp=tempfile.TemporaryDirectory(prefix='ar9-review-');os.environ['MPLCONFIGDIR']=tmp.name
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
w=json.loads((P/'metrics/alternative-witnesses.json').read_text(encoding='utf-8'));r=json.loads((P/'metrics/reader-review.json').read_text(encoding='utf-8'))
fig,ax=plt.subplots(1,2,figsize=(10,4.6),layout='constrained')
for name,label,color,mark in [('bm25','BM25','#b5633f','o'),('qwen-0.8b','Qwen3.5-0.8B','#3074ac','s'),('qwen-2b','Qwen3.5-2B','#7351a1','^')]:
 for a,doc,key in [(ax[0],w,'extended_hit1'),(ax[1],r,'accepted')]:
  rs=sorted([x for x in doc['summary'] if x['method']==name],key=lambda x:x['messages']);a.plot([0,1],[x[key] for x in rs],color=color,marker=mark,label=label,linestyle='--' if name=='bm25' else '-')
for a,title,n in zip(ax,['Поиск с двумя дополнительными свидетельствами','Ответы: явный авторский разбор'],[16,20]):
 a.set_title(title,fontsize=11);a.set_xticks([0,1],['128','256']);a.set_ylim(-.5,n+.5);a.set_xlim(-.1,1.1);a.set_ylabel(f'Случаев из {n}');a.set_xlabel('Уникальных сообщений');a.grid(axis='y',alpha=.2);a.yaxis.set_major_locator(MaxNLocator(integer=True))
ax[0].legend(loc='lower left',fontsize=9);fig.suptitle('Дополнительная проверка интерпретации',fontsize=15);fig.supxlabel('Разбор после просмотра; авторская проверка без независимого рецензирования.',fontsize=9)
for ext in ['png','svg']:fig.savefig(P/f'figures/review.{ext}',dpi=180)
plt.close(fig);tmp.cleanup();print('review figures saved')

# Keep generated SVG path coordinates intact while removing export whitespace.
for svg in (P/'figures').glob('*.svg'):
    svg.write_bytes(('\n'.join(line.rstrip() for line in svg.read_text(encoding='utf-8').splitlines())+'\n').encode('utf-8'))
