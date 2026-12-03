"""Model-free contracts, BM25 ranking and scoring; no dataset runs on import."""
import math
import re
from collections import Counter

def tokens(text):return re.findall(r'\w+',text.casefold(),flags=re.UNICODE)

def blind(case):
    return {'question':case['question'], 'records':[{'id':r['id'],'text':r['text'],'order':r['order']} for r in case['records']]}

def bm25(question,records,k1=1.2,b=0.75):
    docs=[tokens(r['text']) for r in records];n=len(docs)
    if not n:return []
    counts=[Counter(d) for d in docs]; avg=sum(map(len,docs))/n
    result=[]
    for index,doc in enumerate(docs):
        score=0.0
        for term in tokens(question):
            df=sum(term in x for x in counts)
            freq=counts[index][term]
            if not freq:continue
            idf=math.log(1+(n-df+0.5)/(df+0.5))
            score+=idf*freq*(k1+1)/(freq+k1*(1-b+b*len(doc)/avg))
        result.append({'id':records[index]['id'],'score':score,'order':records[index]['order']})
    result.sort(key=lambda x:(-x['score'],x['order'],x['id']))
    return [{'id':x['id'],'score':x['score']} for x in result]

def decode_choice(text,records):
    s=text.strip()
    if s=='NONE':return None, 'abstained'
    if s in {r['id'] for r in records}:return s,'selected'
    return None,'invalid_format'

def score_case(case,ranked,selected,supports_top3=True):
    ids={r['id'] for r in case['records']}
    if selected is not None and selected not in ids:raise ValueError('Selected record is not in case')
    if len(ranked)!=len(set(ranked)) or any(x not in ids for x in ranked):raise ValueError('Invalid ranking')
    label=case['labels'];rel=set(label['relevant_record_ids']);stale=set(label['stale_record_ids'])
    return {'answerable':label['answerable'],'hit1':selected in rel if label['answerable'] else None,
            'hit3':bool(set(ranked[:3]) & rel) if label['answerable'] and supports_top3 else None,
            'stale_top1':selected in stale if case['condition']=='update' else None,
            'abstained':selected is None, 'false_answer':selected is not None if not label['answerable'] else None}
