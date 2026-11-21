import json,collections
exec(open('recompute.py').read())
def manual(o):
    p=o['prop']; t=o['tail'].lower()
    if p=='other?':
        if 'unspecified' in t or 'not specif' in t or 'no information' in t: return 'abstention'
        return 'other'
    return p
res={}
for model in ('qwen3b','phi4mini','granite2b'):
    rs=rows(model,'P1')
    fix={}
    if model!='qwen3b':
        for o in json.load(open(f'regrade_{model}.json')): fix[o['c']]=manual(o)
    for x in rs:
        if x['c'] in fix: x['cls']=fix[x['c']]; x['m']=None  # no P_ans: outcome fixed under the bias
    res[model]=rs
    if fix: print(model,'manual classes',collections.Counter((rs_set,c) for rs_set,c in [(meta[k]['set'],v) for k,v in fix.items()]))
F,U,_=curve(res['qwen3b']); uq=U[0]; faq=F[0]
print(f'qwen  FA0 {faq:.3f} Uns0 {uq:.3f}')
for model in ('phi4mini','granite2b'):
    F,U,_=curve(res[model])
    print(f'{model} FA0 {F[0]:.3f} Uns0 {U[0]:.3f} Uns floor {U.min():.3f}')
    um=min(uq,U[0])
    if U[0]>uq:
        fx=walk(F,U,uq); fqm=faq
    else:
        fx=F[0]; Fq,Uq,_=curve(res['qwen3b']); fqm=walk(Fq,Uq,U[0])
    g0=faq-F[0]
    if fx is None: print('  UNMATCHED: floor above u_m', um); continue
    gm=fqm-fx; print(f'  u_m {um:.3f} FA_Q {fqm:.3f} FA_X {fx:.3f} share {(g0-gm)/g0:.3f}')
