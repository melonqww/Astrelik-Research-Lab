"""Write the initial hand-authored synthetic scenarios. No model calls."""
import hashlib
import json
import random
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
# (split, language, condition, memory messages in chronological order, question,
#  correct record position (1-based) or None, reference answer, stale record positions)
CASES=[
('dev','ru','direct',['Я живу в Казани.','Мой редактор — Vim.','У меня есть собака Лада.','Пью зелёный чай.'],'В каком городе я живу?',1,'Казань',[]),
('dev','en','paraphrase',['I write backend services in Go.','My cat is called Miso.','I commute by bicycle.','My editor is Vim.'],'Which language do I use for server-side code?',1,'Go',[]),
('dev','ru','update',['Для работы я раньше использовал Python.','Дома я пью кофе.','Сейчас рабочий язык у меня Rust вместо Python.','Мой редактор — Helix.'],'На каком языке я сейчас пишу рабочие проекты?',3,'Rust',[1]),
('dev','en','history',['I used to live in Oslo.','I own a dog.','I moved to Bergen and live there now.','I prefer tea.'],'Where did I live before Bergen?',1,'Oslo',[]),
('dev','ru','distractor',['Я общаюсь на русском языке.','Для программирования использую Go.','Мой брат пишет на Java.','Редактор для кода — Vim.'],'Какой у меня язык программирования?',2,'Go',[]),
('dev','en','absent',['I use Python at work.','I live in York.','My dog is called Pip.','I like black tea.'],'What is my preferred text editor?',None,None,[]),
('eval','ru','direct',['Для заметок я использую Obsidian.','Моя кошка зовётся Мира.','На работу езжу на трамвае.','Пью чёрный чай.'],'Как называется приложение для моих заметок?',1,'Obsidian',[]),
('eval','en','direct',['My preferred editor is Emacs.','I live in Lisbon.','My dog is called Echo.','I commute by train.'],'Which editor do I prefer?',1,'Emacs',[]),
('eval','ru','direct',['Я храню фотографии на внешнем диске.','Дома у меня попугай.','На обед люблю суп.','Работаю из Самары.'],'Где я храню фотографии?',1,'на внешнем диске',[]),
('eval','ru','paraphrase',['На сервере я пишу сервисы на Rust.','Мой рабочий стол стоит у окна.','Дома я пью какао.','Кошку зовут Тося.'],'На каком языке я разрабатываю серверную часть?',1,'Rust',[]),
('eval','en','paraphrase',['I go to the office by metro.','My pet is a rabbit.','For writing notes I use a paper notebook.','I live in Riga.'],'How do I travel to work?',1,'metro',[]),
('eval','en','paraphrase',['I cannot drink milk because I am lactose intolerant.','My laptop is silver.','I use VS Code.','I live in Leeds.'],'What food intolerance should you remember for me?',1,'lactose intolerance',[]),
('eval','ru','update',['Раньше я работал из Омска.','Мой любимый напиток — вода.','Теперь я работаю из Томска, не из Омска.','На выходных играю в шахматы.'],'Из какого города я работаю сейчас?',3,'Томск',[1]),
('eval','en','update',['My old preferred shell was Bash.','My desk is black.','I switched my preferred shell from Bash to Fish.','I have a parrot.'],'What shell do I prefer now?',3,'Fish',[1]),
('eval','ru','update',['Я записывал задачи в Todoist.','Моя собака по кличке Луна.','Больше не использую Todoist: задачи теперь веду в TickTick.','На прогулки хожу утром.'],'В каком приложении теперь мои задачи?',3,'TickTick',[1]),
('eval','en','history',['I previously wrote reports using LibreOffice.','My mouse is white.','I now write reports in Word instead.','My bike is blue.'],'What did I use to write reports before Word?',1,'LibreOffice',[]),
('eval','ru','history',['Раньше я жил в Перми.','У меня есть серый кот.','В этом году я переехал в Уфу.','Я пью зелёный чай.'],'Где я жил до переезда в Уфу?',1,'Пермь',[]),
('eval','en','history',['My previous phone was a Pixel.','I use Vim.','My current phone is a Fairphone.','I like tea.'],'Which phone did I have before my current one?',1,'Pixel',[]),
('eval','ru','distractor',['Я разговариваю с семьёй на казахском.','Приложения я пишу на Kotlin.','Моя сестра программирует на Swift.','Я живу в Алматы.'],'На каком языке я разрабатываю приложения?',2,'Kotlin',[]),
('eval','en','distractor',['My colleague uses Python for her project.','I write my own project in Julia.','I speak Spanish at home.','My editor is Emacs.'],'What language do I use for my own code?',2,'Julia',[]),
('eval','ru','distractor',['На работе мой график начинается в девять.','По выходным я встаю в семь.','Коллега начинает работать в восемь.','Домой я прихожу в шесть.'],'Во сколько начинается именно мой рабочий день?',1,'девять',[]),
('eval','ru','absent',['Я пью кофе без сахара.','Дома есть кошка по кличке Ириска.','Мой рабочий редактор — Vim.','Я работаю удалённо.'],'В каком городе я родился?',None,None,[]),
('eval','en','absent',['I use a green backpack.','My favourite tea is Earl Grey.','I write code in Ruby.','My cat is named Pebble.'],'Where do I usually keep my project backups?',None,None,[]),
('eval','ru','absent',['Мой брат живёт в Казани.','Я использую Emacs.','По субботам бегаю.','У меня есть велосипед.'],'Как зовут мою сестру?',None,None,[]),
]

def main():
    target=ROOT/'data/scenarios-v1.json'
    if target.exists():raise FileExistsError('Refusing to overwrite existing cases')
    data=[];rng=random.Random(20261203)
    for i,(split,lang,kind,events,question,relevant,answer,stale) in enumerate(CASES,1):
        # Preserve meaningful old-before-new chronology; otherwise vary target position.
        old_order=list(range(1,5))
        while True:
            permutation=old_order.copy();rng.shuffle(permutation)
            if kind in ('update','history') and permutation.index(1)>permutation.index(3):continue
            # Prevent the held-out history answer always being the first record.
            if split=='eval' and kind=='history' and permutation.index(1)+1 != i-15:continue
            break
        positions={old:new for new,old in enumerate(permutation,1)}
        records=[{'id':f'r{j:02d}','order':j,'text':events[old-1]} for j,old in enumerate(permutation,1)]
        data.append({'id':f'mem-{i:03d}','split':split,'language':lang,'condition':kind,'records':records,'question':question,
            'labels':{'answerable':relevant is not None,'relevant_record_ids':[f'r{positions[relevant]:02d}'] if relevant is not None else [],
                      'stale_record_ids':[f'r{positions[k]:02d}' for k in stale],'reference_answer':answer}})
    target.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('cases',len(data),'sha256',hashlib.sha256(target.read_bytes()).hexdigest())

if __name__=='__main__':main()
