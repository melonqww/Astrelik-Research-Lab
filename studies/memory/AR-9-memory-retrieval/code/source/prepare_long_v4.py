"""Prepare two 256-message timelines and fixed nested 128/256-message panels."""
import json,hashlib
from pathlib import Path
P=Path(__file__).resolve().parents[1]
def read_exchanges(f):
 out=[]
 for line in f.read_text(encoding='utf-8-sig').splitlines():
  if not line.strip() or line.startswith('#'):continue
  assert line.count('|')==1
  out.extend({'role':role,'text':text} for role,text in zip(('user','assistant'),line.split('|')))
 return out
# Question, reference, exact required messages; spans are deliberately sparse.
DEV=[
('Когда обещали передать ключи от новой квартиры?','В пятницу после обеда',['Ключи обещали отдать в пятницу после обеда.']),
('Какие полки выбраны для кухни?','Зелёные',['Для кухни я выбрал зелёные полки.']),
('Какую базу хотят попробовать для прототипа поиска?','SQLite',['Делаем инструмент для поиска заметок.','Для прототипа попробую SQLite.']),
('Какой чай рассказчик обычно пьёт на работе?','Чёрный чай',['На работе я обычно пью чёрный чай.']),
('Что сестра просила привезти?','Старый фотоальбом',['Сестра просила привезти старый фотоальбом.']),
('На чём рассказчик в итоге решил ехать к сестре?','На автобусе',['Сестра пригласила меня к себе на выходные.','Возьму автобус в субботу утром.']),
('На какой день в итоге запланирована прогулка на набережную?','На воскресенье',['Нет, теперь пойду на набережную в воскресенье.']),
('Сколько копий старых снимков сделано?','Две копии на разных дисках',['С камерой теперь тоже всё хорошо.','Да, сделал две копии на разных дисках.']),
('Какой марки ноутбук рассказчика?','UNKNOWN',[]),('Как зовут собаку рассказчика?','UNKNOWN',[])]
EVAL=[
('Какую длину провода для настольной лампы планировали первоначально?','Два метра',['Провод для настольной лампы оказался слишком коротким.','Лучше заменю провод целиком, оставлю два метра.']),
('Какую длину провода для лампы выбрали после замера стола?','Три метра',['После замера стола решил взять для лампы провод длиной три метра вместо двух.']),
('Сколько сахара требовал первый рецепт яблочного пирога?','Сто граммов',['По рецепту нужно сто граммов сахара.']),
('Сколько сахара записали для следующего яблочного пирога после встречи?','Семьдесят граммов',['Для следующего яблочного пирога записали семьдесят граммов сахара вместо ста.']),
('На какой день перенесли первую встречу кулинарного клуба?','На субботу',['Нет, перенесли встречу клуба на субботу.']),
('На какой день и время назначили следующую встречу клуба?','На воскресенье в двенадцать',['Следующую встречу клуба назначили на воскресенье в двенадцать.']),
('Кто собирался помогать с уборкой после первой встречи с пирогом?','Маша и Олег',['После встречи нужно убрать кухню.','Маша и Олег остаются со мной.']),
('Кто останется убирать после приготовления супа?','Лена и Олег',['После приготовления супа останутся убирать Лена и Олег.']),
('Из-за кого исключили орехи из пирога?','Из-за Лены: у неё аллергия на орехи',['У Лены аллергия на орехи, так что не добавляем.']),
('К какому дню мастер обещал закончить ремонт радиоприёмника?','К пятнице',['Обещал закончить ремонт радиоприёмника к пятнице.']),
('Какую неисправность радиоприёмника назвал мастер?','Изношен регулятор громкости',['Мастер сказал, что у радиоприёмника изношен регулятор громкости.']),
('Куда в итоге положили большие ключи?','В синюю металлическую коробку',['Да, большие ключи положил в синюю металлическую коробку.']),
('Кто заберёт ключи от общей кухни в воскресенье?','Маша',['Ключи от общей кухни в воскресенье заберёт Маша.']),
('На какой основе решили готовить тыквенный суп?','На овощном бульоне',['Да, для тыквенного супа будем использовать овощной бульон.']),
('Сколько человек записалось на встречу с супом?','Девять',['На следующую встречу клуба с тыквенным супом записались девять человек.']),
('Сколько экземпляров рецепта распечатают для встречи с супом?','Двенадцать',['Для встречи с супом распечатаю двенадцать экземпляров рецепта.']),
('Сколько заплатили за аренду общей кухни?','UNKNOWN',[]),('Сколько лет другу, который помогал в мастерской?','UNKNOWN',[]),
('Какая марка камеры у рассказчика?','UNKNOWN',[]),('Сколько стоил новый патрон для лампы?','UNKNOWN',[])]
def main():
 base=json.loads((P/'data/messages-draft.json').read_text(encoding='utf-8'));extra=json.loads((P/'data/dialogues-v2.json').read_text(encoding='utf-8'))
 follow=read_exchanges(P/'data/long-followup-v4.txt')
 # Make the attendance statement independently interpretable within a chunk.
 for r in follow:
  if r['text']=='Теперь записались девять человек.':r['text']='На следующую встречу клуба с тыквенным супом записались девять человек.'
 dialogs={'home':base,'club_workshop':extra['workshop']+extra['cooking']+follow};assert all(len(x)==256 for x in dialogs.values())
 panels=[];review=[]
 for key,split,specs in [('home','dev',DEV),('club_workshop','eval',EVAL)]:
  src=dialogs[key]
  for j,(q,answer,required) in enumerate(specs,1):
   evidence=[]
   for text in required:
    matches=[i for i,r in enumerate(src) if r['text']==text];assert len(matches)==1,(key,text,matches);evidence.append(matches[0]+1)
   anchor=max(evidence) if evidence else (j*37)%256+1
   # Subject-setting distant utterances may be farther than one chunk. Mark
   # the sufficient local span in the review below before any model run.
   if key=='home' and j==3:evidence=[i+1 for i,r in enumerate(src) if r['text'] in ['Для прототипа попробую SQLite.','Планируешь полнотекстовый поиск?']]
   if key=='home' and j==6:evidence=[i+1 for i,r in enumerate(src) if r['text'] in ['Возьму автобус в субботу утром.','Есть другой удобный вариант?']]
   if key=='home' and j==8:evidence=[i+1 for i,r in enumerate(src) if r['text'] in ['Да, сделал две копии на разных дисках.','Удалось сохранить старые снимки?']]
   for n in (128,256):
    start=max(0,min(((anchor-1-n//2)//8)*8,256-n));end=start+n;rs=[]
    for offset in range(start,end,8):
     lo=max(start,offset-8);hi=min(end,offset+8)
     rs.append({'id':f'c{offset//8+1:03d}','order':len(rs)+1,'message_start':lo+1,'message_end':hi,'text':'\n'.join(f"{r['role']}: {r['text']}" for r in src[lo:hi])})
    gold=[r['id'] for r in rs if evidence and all(r['message_start']<=i<=r['message_end'] for i in evidence)]
    assert not evidence or gold,(key,j,evidence)
    panels.append({'id':f'{key}-q{j:02d}-n{n}','base_id':f'{key}-q{j:02d}','dialogue_id':key,'split':split,'message_count':n,'window_start':start+1,'window_end':end,
      'question':q,'records':rs,'labels':{'answerable':bool(evidence),'reference_answer':answer,'evidence_message_ids':evidence,'relevant_record_ids':gold}})
   review.append({'id':f'{key}-q{j:02d}','question':q,'answer':answer,'evidence_message_ids':evidence,'evidence_text':[src[i-1]['text'] for i in evidence]})
 for name,doc in [('long-dialogues-v4.json',dialogs),('long-panels-v4.json',panels),('long-annotation-v4.json',review)]:
  f=P/'data'/name
  if f.exists():raise FileExistsError(f)
  raw=(json.dumps(doc,ensure_ascii=False,indent=2)+'\n').encode();f.write_bytes(raw);print(name,hashlib.sha256(raw).hexdigest())
if __name__=='__main__':main()
