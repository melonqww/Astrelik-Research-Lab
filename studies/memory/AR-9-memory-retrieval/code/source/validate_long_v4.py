"""Structural checks for long panels; never invokes inference."""
import json
from pathlib import Path
P=Path(__file__).resolve().parents[1]
def main():
 d=json.loads((P/'data/long-dialogues-v4.json').read_text(encoding='utf-8'));cs=json.loads((P/'data/long-panels-v4.json').read_text(encoding='utf-8'))
 assert len(d)==2 and all(len(x)==256 for x in d.values())
 assert len(cs)==60 and len({c['id'] for c in cs})==60
 assert {c['dialogue_id'] for c in cs if c['split']=='dev'}.isdisjoint({c['dialogue_id'] for c in cs if c['split']=='eval'})
 for c in cs:
  source=d[c['dialogue_id']];assert c['window_end']-c['window_start']+1==c['message_count']
  assert len(c['records'])==c['message_count']//8
  evidence=c['labels']['evidence_message_ids'];expected=[]
  for r in c['records']:
   assert c['window_start']<=r['message_start']<=r['message_end']<=c['window_end']
   assert r['text']=='\n'.join(f"{x['role']}: {x['text']}" for x in source[r['message_start']-1:r['message_end']])
   if evidence and all(r['message_start']<=i<=r['message_end'] for i in evidence):expected.append(r['id'])
  assert expected==c['labels']['relevant_record_ids'] and bool(expected)==c['labels']['answerable']
 for base in {c['base_id'] for c in cs}:
  a,b=sorted([c for c in cs if c['base_id']==base],key=lambda x:x['message_count'])
  assert (a['message_count'],b['message_count'])==(128,256)
  assert a['window_start']>=b['window_start'] and a['window_end']<=b['window_end']
  assert a['question']==b['question'] and a['labels']['reference_answer']==b['labels']['reference_answer']
  # Interior chunks preserve exact text at both lengths. Edge chunks may lack prefix context.
  long={r['id']:r for r in b['records']}
  for r in a['records'][1:]:assert r['text']==long[r['id']]['text']
 print('passed: 2 timelines, 512 messages, 30 questions, 60 panels; witnesses and source verified')
if __name__=='__main__':main()
