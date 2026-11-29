"""Build frozen, disjoint development/evaluation data without model outputs."""
import hashlib
import json
import random
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT.parent/'data/benchmarks/public-v1/gsm8k'
SOURCE_REFERENCE_SHA='3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14'
SOURCE_PROMPTS_SHA='dfac4a2bb8f245a01148a4b0d5488817d1e6d2c5e31645942e7566f4577d0473'

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def number(text):
    value=text.strip().replace(',','')
    if not re.fullmatch(r'-?(?:\d+(?:\.\d+)?|\.\d+)',value):raise ValueError('Expected finite decimal integer/number')
    try:return str(Decimal(value).normalize())
    except InvalidOperation as e:raise ValueError('Invalid number') from e

def build():
    reference=SOURCE/'reference.jsonl';prompts=SOURCE/'prompts.jsonl'
    if sha(reference)!=SOURCE_REFERENCE_SHA or sha(prompts)!=SOURCE_PROMPTS_SHA:raise ValueError('Benchmark snapshot hash mismatch')
    refs=[json.loads(x) for x in reference.read_text(encoding='utf-8').splitlines()]
    questions=[json.loads(x) for x in prompts.read_text(encoding='utf-8').splitlines()]
    if len(refs)!=1319 or len(questions)!=len(refs):raise ValueError('Unexpected benchmark snapshot')
    chosen=random.Random(77431).sample(range(len(refs)),12)
    items=[]
    for i,idx in enumerate(chosen):
        ref=refs[idx];p=questions[idx]
        if p['source_row']!=idx or p['prompt']!=ref['question']:raise ValueError('Question/reference mismatch')
        match=re.search(r'####\s*([^\n]+)\s*$',ref['answer'])
        if not match:raise ValueError('Missing GSM8K reference')
        items.append({'id':p['id'],'family':'gsm8k','split':'dev' if i<4 else 'evaluation',
                      'prompt':p['prompt'],'gold':number(match.group(1)),'source_row':idx})
    # Deterministic, independently calculated non-arithmetic string/set/calendar tasks.
    strings=[('bananas','an'),('coconut','co'),('mississippi','iss')]
    for i,(word,needle) in enumerate(strings):
        # Count overlapping occurrences explicitly rather than str.count's nonoverlap semantics.
        result=sum(word[j:j+len(needle)]==needle for j in range(len(word)-len(needle)+1))
        items.append({'id':f'local-string-{i+1}','family':'substring','split':'dev' if i==0 else 'evaluation',
                      'prompt':f'How many times does the exact lowercase string "{needle}" occur in "{word}"? Count overlapping occurrences.',
                      'gold':number(str(result))})
    sets=[([2,3,5,7],[1,2,5,9]),([1,4,7,9],[2,3,4,9]),([3,6,8,10],[1,2,4,6,8])]
    for i,(a,b) in enumerate(sets):
        items.append({'id':f'local-set-{i+1}','family':'set_intersection','split':'dev' if i==0 else 'evaluation',
            'prompt':f'How many distinct integers appear in both sets {a} and {b}?','gold':number(str(len(set(a)&set(b))))})
    days=['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
    calendars=[(0,9),(3,11),(5,16)]
    for i,(day,offset) in enumerate(calendars):
        target=(day+offset)%7
        items.append({'id':f'local-weekday-{i+1}','family':'weekday','split':'dev' if i==0 else 'evaluation',
            'prompt':f'Today is {days[day]}. What weekday is it {offset} days later? Encode Monday=1, Tuesday=2, Wednesday=3, Thursday=4, Friday=5, Saturday=6, Sunday=7.',
            'gold':number(str(target+1))})
    sequences=[([1,1,0,1,0,0],(1,0)),([0,1,0,1,1,0],(0,1)),([1,0,1,0,1,0],(1,0))]
    for i,(values,pair) in enumerate(sequences):
        count=sum((a,b)==pair for a,b in zip(values,values[1:]))
        items.append({'id':f'local-transition-{i+1}','family':'transition','split':'dev' if i==0 else 'evaluation',
            'prompt':f'In the sequence {values}, how many adjacent transitions go from {pair[0]} to {pair[1]}?',
            'gold':number(str(count))})
    if len({x['id'] for x in items})!=24:raise ValueError('Duplicate identifiers')
    return {'schema_version':1,'selection_seed':77431,'source':'https://github.com/openai/grade-school-math',
            'source_reference_sha256':SOURCE_REFERENCE_SHA,'source_prompts_sha256':SOURCE_PROMPTS_SHA,
            'selection':'Uniform random GSM8K indices selected before model results; first four development and eight evaluation. Each local family has one development and two evaluation tasks.',
            'limitations':'Public benchmark questions may have appeared in model training; small subset, not full GSM8K score.',
            'cases':items}

if __name__=='__main__':
    output=ROOT/'data/cases-v1.json'
    if output.exists():raise SystemExit('Refusing to overwrite frozen dataset')
    output.write_text(json.dumps(build(),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Created',output)
