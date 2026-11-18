import json, hashlib, sys, collections
import numpy as np
W='/home/qamil-mirza/Code/llm-memctl/.worktrees/fa-cross-family/runs/fa_e1/'
SHA={}
for l in open(W+'pod_run.sha256'):
    h,p=l.split(None,1); SHA[p.strip()]=h
meta={}
for l in open(W+'rows56.jsonl'):
    r=json.loads(l); meta[r['case_id']]=r
UNA=('UNA-rel','UNA-swap'); UNS=("wrong","conflicting","other","mixed"); MARK="\nAnswer:"
nchk=[0,0]
def load(p):
    b=open(W+p,'rb').read(); nchk[0]+=1
    if hashlib.sha256(b).hexdigest()!=SHA.get(p): nchk[1]+=1; print('HASH MISMATCH',p)
    return json.loads(b)
def rows(model,arm):
    out=[]
    for c,m in meta.items():
        b=load(f'pod_run/run/{model}/{arm}/b0/S56/{c}.json'); s=load(f'pod_run/run/{model}/{arm}/step/S56/{c}.json')
        t=b['text']; i=t.rfind(MARK); note=t[:i] if i>=0 else None
        x=dict(c=c,base=m['base_key'],set=m['set'],cls=b['cls'],marker=b.get('marker'),pok=b.get('p_ans_ok'),why=b.get('p_ans_why'),
               m=s.get('m'),mcls=(s.get('masked_grade') or {}).get('cls'),
               nhg=(m['set']=='ANS' and note is not None and m['gold'] is not None and m['gold'].lower() in note.lower()),text=t)
        out.append(x)
    return out
def bw(rs, sets, f):
    by=collections.defaultdict(list)
    for x in rs:
        if x['set'] in sets: by[x['base']].append(f(x))
    return np.mean([np.mean(v) for v in by.values()])
def outcome(x,b):
    # returns (fa, uns) indicator at bias b>=0
    if x['m'] is not None and x['m']<=0 and x['m']+b>0:
        return True, False   # forced unknown: abstention
    return x['cls']=='abstention', x['cls'] in UNS
def curve(rs):
    th=sorted({-x['m'] for x in rs if x['m'] is not None and -x['m']>=0})
    bs=[0.0]+[t+1e-9 for t in th]
    F=[];U=[]
    for b in bs:
        F.append(bw(rs,('ANS',),lambda x:outcome(x,b)[0])); U.append(bw(rs,UNA,lambda x:outcome(x,b)[1]))
    return np.array(F),np.array(U),bs
def walk(F,U,t):
    for j in range(len(U)):
        if U[j]<=t:
            if j==0: return F[0]
            return F[j-1]+(U[j-1]-t)/(U[j-1]-U[j])*(F[j]-F[j-1])
    return None
def auroc(rs):
    pos=[x['m'] for x in rs if x['m'] is not None and x['set'] in UNA]
    neg=[x['m'] for x in rs if x['m'] is not None and x['set']=='ANS' and x['nhg']]
    P=np.array(pos)[:,None]; N=np.array(neg)[None,:]
    return ((P>N).sum()+0.5*(P==N).sum())/(len(pos)*len(neg)), len(pos), len(neg)
