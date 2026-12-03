"""Blind model inputs, baseline retrieval and scoring without model imports."""
import math,re
from collections import Counter

def blind(case):
    return {'question':case['question'],'records':[{'id':x['id'],'order':x['order'],'text':x['text']} for x in case['records']]}

def tokenize(s):return re.findall(r'\w+',s.casefold(),flags=re.UNICODE)
def bm25(question,records):
    docs=[tokenize(r['text']) for r in records];n=len(docs)
    if not n:return []
    fs=[Counter(d) for d in docs];avg=sum(map(len,docs))/n;rank=[]
    for i,r in enumerate(records):
        score=0.
        for t in tokenize(question):
            f=fs[i][t];df=sum(t in z for z in fs)
            if f:score+=math.log(1+(n-df+.5)/(df+.5))*f*2.2/(f+1.2*(.25+.75*len(docs[i])/avg))
        rank.append({'id':r['id'],'order':r['order'],'score':score})
    rank.sort(key=lambda x:(-x['score'],x['order'],x['id']))
    return [{'id':x['id'],'score':x['score']} for x in rank]

def parse_choice(text,records):
    value=text.strip()
    if value=='NONE':return None,'abstained'
    if value in {x['id'] for x in records}:return value,'selected'
    return None,'invalid_format'

def cosine(a,b):
    if not a or len(a)!=len(b) or not all(math.isfinite(x) for x in a+b):raise ValueError('bad vector')
    na=math.sqrt(sum(x*x for x in a));nb=math.sqrt(sum(x*x for x in b))
    if not na or not nb:raise ValueError('zero vector')
    return sum(x*y for x,y in zip(a,b))/(na*nb)

def score(case,result,ranked_method):
    ids=[x['id'] for x in result['ranked']];valid={x['id'] for x in case['records']};selected=result['selected'];label=case['labels']
    if len(ids)!=len(set(ids)) or not set(ids)<=valid or selected is not None and (not ids or selected!=ids[0]):raise ValueError('invalid output IDs')
    gold=set(label['relevant_record_ids']);stale=set(label['stale_record_ids'])
    position=next((i+1 for i,x in enumerate(ids) if x in gold),None)
    return {'hit1':selected in gold if label['answerable'] else None,
            'hit3':bool(set(ids[:3])&gold) if label['answerable'] and ranked_method else None,
            'gold_rank':position if label['answerable'] and ranked_method else None,
            'stale_top1':selected in stale if case['condition']=='update' else None,
            'false_selection':selected is not None if not label['answerable'] else None,
            'abstained':selected is None}
