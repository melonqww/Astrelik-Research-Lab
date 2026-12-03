"""Bounded hierarchical selection. Model views contain no labels or split."""
def view(question,records):
 return {'question':question,'records':[{k:r[k] for k in ('id','order','text')} for r in records]}
def select_hierarchical(case,search,group_size=4):
 if group_size<2:raise ValueError('group_size must be >=2')
 current=list(case['records']);traces=[];level=0
 if len({r['id'] for r in current})!=len(current):raise ValueError('duplicate IDs')
 while len(current)>group_size:
  winners=[]
  for offset in range(0,len(current),group_size):
   group=current[offset:offset+group_size];r=search(view(case['question'],group),len(traces))
   chosen=r['selected'];assert chosen is None or chosen in {x['id'] for x in group}
   traces.append({'level':level,'kind':'group','candidate_ids':[x['id'] for x in group],'result':r})
   if chosen is not None:winners.append(next(x for x in group if x['id']==chosen))
  current=winners;level+=1
 if current:
  r=search(view(case['question'],current),len(traces));chosen=r['selected'];assert chosen is None or chosen in {x['id'] for x in current}
  traces.append({'level':level,'kind':'final','candidate_ids':[x['id'] for x in current],'result':r})
 else:chosen=None
 return chosen,traces
