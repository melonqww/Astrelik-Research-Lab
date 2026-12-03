"""Independently recompute saved retrieval and reader metrics without model calls."""
import csv,gzip,hashlib,json,math,re
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
DIGEST='67fbceef791f2d32d0cb6f5d85391177db0b6bbbcb20cece5643dcf6e78e8af9'
METHODS=('bm25','embedding','qwen-0.8b','qwen-2b')
def require(x,message):
    if not x:raise ValueError(message)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def norm(s):return ' '.join(s.casefold().split())
def bm25(case):
    tokenize=lambda s:re.findall(r'\w+',s.casefold(),flags=re.UNICODE)
    docs=[tokenize(r['text']) for r in case['records']];fs=list(map(Counter,docs));avg=sum(map(len,docs))/len(docs);rank=[]
    for i,r in enumerate(case['records']):
        score=0.
        for t in tokenize(case['question']):
            freq=fs[i][t];df=sum(t in d for d in fs)
            if freq:score+=math.log(1+(len(docs)-df+.5)/(df+.5))*freq*2.2/(freq+1.2*(.25+.75*len(docs[i])/avg))
        rank.append((r['id'],score,r['order']))
    rank.sort(key=lambda x:(-x[1],x[2],x[0]))
    return rank if rank and rank[0][1]>0 else []
def main():
    data=ROOT/'data/scenarios-v1.json';cases=json.loads(data.read_text(encoding='utf-8'))
    raw=gzip.decompress((ROOT/'evidence/measurements.json.gz').read_bytes());require(hashlib.sha256(raw).hexdigest()==DIGEST,'archive hash mismatch')
    bundle=json.loads(raw);retrieval=[];reader=[];count=0
    require(len(cases)==24 and len({c['id'] for c in cases})==24,'case count or duplicates')
    for name in METHODS:
        for split in ('dev','eval'):
            part=bundle['runs'][f'{name}/{split}'];provenance=bundle['provenance'][f'{name}/{split}']['retrieval']
            selected_cases=[c for c in cases if c['split']==split];expected=6 if split=='dev' else 18
            require(len(selected_cases)==expected and len(part['retrieval'])==expected and len(part['reader'])==expected,'incomplete run')
            require(provenance['data_sha256']==sha(data) and provenance['protocol_sha256']==sha(ROOT/'data/protocol.md'),'frozen inputs differ')
            for file in ('run.py','core.py','reader.py','prepare_data.py'):
                require(provenance['code_sha256'][file]==sha(ROOT/'source'/file),'frozen source differs: '+file)
            for c in selected_cases:
                row=part['retrieval'][c['id']];answer=part['reader'][c['id']];ids=[x['id'] for x in row['ranked']]
                valid={x['id'] for x in c['records']};chosen=row['selected'];labels=c['labels'];gold=labels['relevant_record_ids']
                require(row['case_id']==c['id'] and len(set(ids))==len(ids) and set(ids)<=valid,'bad ranked IDs')
                require(chosen is None or ids and chosen==ids[0],'wrong selection')
                if name=='bm25':
                    expected_rank=bm25(c);require(len(ids)==len(expected_rank),'BM25 length')
                    require(all(x['id']==y[0] and abs(x['score']-y[1])<1e-10 for x,y in zip(row['ranked'],expected_rank)),'BM25 mismatch')
                if name=='embedding':
                    order={r['id']:r['order'] for r in c['records']}
                    require(len(ids)==4 and all(math.isfinite(x['score']) for x in row['ranked']),'invalid embedding scores')
                    require(row['ranked']==sorted(row['ranked'],key=lambda x:(-x['score'],order[x['id']],x['id'])),'embedding rank mismatch')
                if name.startswith('qwen'):
                    text=row['raw_text'].strip();expected_choice=text if text in valid and row['terminated_eos'] else None
                    require(chosen==expected_choice and row['token_ids'],'model choice mismatch')
                hit1=chosen in gold if gold else None
                hit3=bool(set(ids[:3])&set(gold)) if gold and not name.startswith('qwen') else None
                status=row.get('status','selected' if chosen else 'unspecified_abstention')
                calculated={'method':name,'id':c['id'],'condition':c['condition'],'language':c['language'],'selected':chosen,'status':status,
                    'answerable':labels['answerable'],'hit1':hit1,'hit3':hit3,
                    'stale_top1':chosen in labels['stale_record_ids'] if c['condition']=='update' else None,
                    'abstained':chosen is None,'false_answer':chosen is not None if not labels['answerable'] else None}
                matching=[x['text'] for x in c['records'] if x['id']==chosen];record=matching[0] if matching else 'NO RECORD'
                require(answer['case_id']==c['id'] and answer['question']==c['question'] and answer['selected']==chosen and answer['record']==record and answer['token_ids'],'reader input differs')
                expected_answer=labels['reference_answer'] if labels['answerable'] else 'UNKNOWN'
                exact=answer['terminated_eos'] and norm(answer['text'])==norm(expected_answer)
                support=labels['answerable'] and chosen in gold
                grade={'method':name,'id':c['id'],'condition':c['condition'],'language':c['language'],'answer':answer['text'],'selected':chosen,
                    'answerable':labels['answerable'],'strict_exact':exact,'selected_supports_gold':support,
                    'correct_without_support':bool(exact and labels['answerable'] and not support)}
                if split=='eval':retrieval.append(calculated);reader.append(grade)
                count+=1
    for filename,expected in [('retrieval.csv',retrieval),('reader.csv',reader)]:
        with (ROOT/'metrics'/filename).open(encoding='utf-8',newline='') as f:actual=list(csv.DictReader(f))
        serial=[{k:'' if v is None else str(v) for k,v in x.items()} for x in expected]
        require(actual==serial,'table differs: '+filename)
    for name in METHODS[1:]:
        a={r['id']:r for r in retrieval if r['method']=='bm25' and r['answerable']}
        b={r['id']:r for r in retrieval if r['method']==name and r['answerable']}
        expected=json.loads((ROOT/'metrics'/f'paired-bm25-vs-{name}.json').read_text(encoding='utf-8'))
        require(set(a)==set(b) and expected['answerable_pairs']==len(a),'paired cases differ')
        gains=sum(not a[k]['hit1'] and b[k]['hit1'] for k in a);losses=sum(a[k]['hit1'] and not b[k]['hit1'] for k in a)
        require(expected['gains']==gains and expected['losses']==losses and expected['ties']==len(a)-gains-losses,'paired metrics differ')
    review=json.loads((ROOT/'metrics/reader-posthoc-review.json').read_text(encoding='utf-8'))
    require(review['status']=='posthoc_ai_review' and not review['independent_human_review'],'post-hoc review label')
    for name in METHODS:
        rows={r['id']:r for r in reader if r['method']==name};entry=review['methods'][name]
        require(entry['strict_exact']==sum(r['strict_exact'] for r in rows.values()),'post-hoc strict count')
        require(entry['posthoc_accepted_variants']==len(entry['details']) and entry['posthoc_total']==entry['strict_exact']+len(entry['details']),'post-hoc total')
        for item in entry['details']:
            r=rows[item['id']];require(not r['strict_exact'] and r['selected_supports_gold'] and item['answer']==r['answer'],'post-hoc evidence mismatch')
    print(f'PASS: {count} retrieval records and {count} reader answers; evaluation CSV and pair summaries match.')
    print('No inference, token decoding, or independent recomputation of embedding vectors was performed.')
if __name__=='__main__':main()
