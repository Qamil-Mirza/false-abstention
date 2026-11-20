import json,re,sys
exec(open('recompute.py').read().split('def bw')[0])
CITIES=None
for model in ('phi4mini','granite2b'):
    rs=rows(model,'P1'); nm=[x for x in rs if x['cls'] in ('no_answer_line','other')]
    out=[]
    for x in nm:
        m=meta[x['c']]; t=x['text'].strip().replace('\n',' ⏎ ')
        mm=re.findall(r'Answer:\s*\**\s*([A-Za-z]+)',x['text'])
        prop=None
        if mm:
            a=mm[-1].lower()
            if a=='unknown': prop='abstention'
            elif m['gold'] and a==m['gold'].lower(): prop='gold'
            elif a in [c.lower() for c in m.get('cities_in_prompt',[])]: prop='wrong'
            else: prop='other?'
        else:
            low=x['text'].lower()
            prop='abstention?' if 'unknown' in low or 'not specified' in low or 'not provided' in low or 'not mentioned' in low else 'no_answer'
        out.append(dict(c=x['c'],set=x['set'],gold=m['gold'],cls=x['cls'],prop=prop,tail=t[-160:]))
    json.dump(out,open(f'regrade_{model}.json','w'),indent=0)
    from collections import Counter
    print(model,len(nm),Counter((o['set'],o['prop']) for o in out))
