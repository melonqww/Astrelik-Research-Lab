"""Fixed prompt constants shared by tokenizer sizing and later inference."""
SYSTEM='Select the one memory record that best answers the question. If the answer is not in the records, reply NONE. Reply only with the record ID or NONE, with no explanation.'
EMBED_INSTRUCTION='Instruct: Given a user question, retrieve the memory record that answers the question\nQuery: '
def messages(view):
    body='Records (oldest to newest):\n'+'\n'.join(r['id']+': '+r['text'] for r in view['records'])+'\nQuestion: '+view['question']
    return [{'role':'system','content':SYSTEM},{'role':'user','content':body}]
