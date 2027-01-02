"""Recover exactly what the fixed requests matched. For diagnosis only, never as a fitted input."""
from value_signaltrial import (np,OUT,CACHE,TASKS,SEED,SEEDS,SETUP,Path,sha,read,publish,digest,data,table,
    monotonic,utc,lru_cache,Counter,defaultdict,ArgumentParser,DAY,SPEC,write_file,
    TRAIN,CLOSE,SEAL,eligible,MEAN,mark,result,pick,PRIMARY,PRIOR,
    rows,bank,slice_,FULL,SAME,DEFAULT,BROAD,REDACT,choose,forecast,normal,
    archive,VAULT,HOME,CONTROL,VERSION,TRIAL as BATCH)
from value_claimtrade import book as account
from value_claimdesk import (INTAKE,FILE,SIGN,SUBJECT,library,source,items,local,global_,WIRE,
       MASKS,ALL,PARTS,TOKEN)
from value_passagebank import records,INVENTORY,signature,split
import value_signaltrial,value_claimdesk,value_passagebank,value_dispatchdesk
from datetime import datetime,timezone
import re,json,gzip

COST=VAULT/'concordance'
STORED=HOME/'concordance'
FINAL=COST/'case.json'


@lru_cache(1)
def primary():
    return {v['uid']:v for v in items()if v['verified']}


@lru_cache(1)
def materials():return source(),records()


def edition(i):
    d,all_=materials()
    title,body=all_[i]
    assert signature(body)==d['hashes'][i]
    if d['channel'][i]==SUBJECT:
        x=primary()[d['raw'][i]]
        assert x['signature']==d['hashes'][i]and x['stamp']==d['time'][i]
        body=x['text']
    return title,body


def hits(sentence,query):
    terms=set(TOKEN.findall(sentence.lower()))
    return [[v for v in part if v in terms]for part in query]


def fields(x,j,col,query):
    match=[[w for w in group if w in col and x[j,col[w]]]for group in query]
    return match


def changed(t):
    z=rows(t,CLOSE);d=result(BATCH,t,CLOSE)
    a=pick(d,CONTROL);b=pick(d,VERSION)
    idx=np.flatnonzero((a['pred']!=b['pred']).any(0))
    rows_={}
    if len(idx):
        terms=account(t)[1]
        f=archive.PAST/CLOSE/(t+'.json');f_=f.with_suffix('.npz')
        assert sha(f_)==read(f)['file']
        with np.load(f_)as h:
            k=h['arms'].tolist().index(FULL)
            q=h['q'][k];qty=h['hits'][k]
            for i in idx:
                assert int(q[i])>=0
                rows_[int(i)]=dict(t=t,id=str(z['ids'][i]),day=str(z['dates'][i]),stamp=int(z['times'][i]),
                      original=a['pred'][:,i].tolist(),updated=b['pred'][:,i].tolist(),query=terms[q[i]],
                      expected=int(qty[i]),items=[])
    return rows_


def describe(t):
    h=changed(t)
    if not h:return []
    z=rows(t,CLOSE);a=materials()[0]
    for room,m,vol,timing,x,col in [*local(z),*global_(z)]:
        for i,row in h.items():
            query=row['query']
            cols=[col[w]for group in query for w in group if w in col]
            group=m.indices[m.indptr[i]:m.indptr[i+1]]
            if not cols or not len(group):continue
            matching=group[np.asarray(x[:,cols].tocsr()[group].getnnz(axis=1))>0]
            for j in matching:
                f=fields(x,j,col,query)
                sign=len(f[0])-len(f[1])
                if sign==0:continue
                d=dict(room=room,row=int(j),matched=f,positive=sign>0)
                if room!=WIRE:
                    title,body=edition(j)
                    assert hits(body,query)==f
                    spans=[]
                    for start,end in split(body):
                        text=body[start:end]
                        if any(hits(text,query)):spans.append([start,end,text])
                    d.update(title=title,used=signature(body),issued=int(a['time'][j]),spans=spans)
                else:
                    d.update(issued=int(timing[i]),parts={w:[k for k,b in zip(PARTS,MASKS)if x[j,col[w]]&b]
                        for side in f for w in side})
                assert d['issued']<row['stamp']
                row['items'].append(d)
    assert all(len(v['items'])==v['expected']for v in h.values())
    return list(h.values())


def build():
    tic=monotonic()
    cfg=dict(module=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),
         reports=sha(mark(BATCH,CLOSE)),orders=sha(archive.PAST/CLOSE/'complete.json'),
         earlier=sha(INVENTORY),materials=sha(INTAKE),library=sha(value_dispatchdesk.REGISTRY))
    f=STORED/'case.json'
    if not FINAL.exists():
        rows_=[r for t in TASKS for r in describe(t)]
        if not f.exists():publish(f,dict(scope=cfg,rows=rows_))
        assert read(f)==dict(scope=cfg,rows=rows_)
        summary=[dict(task=r['t'],id=r['id'],day=r['day'],count=r['expected'],
           positive=sum(v['positive']for v in r['items']),text=sum('spans'in v for v in r['items']),
           pieces=sum(len(v.get('spans',[]))for v in r['items']))for r in rows_]
        publish(FINAL,dict(scope=cfg,file=sha(f),table=table(FINAL.with_suffix('.csv'),summary),
            seconds=monotonic()-tic,utc=utc()))
        print(summary)
    d=read(FINAL)
    assert d['scope']==cfg and d['file']==sha(f)and d['table']==sha(FINAL.with_suffix('.csv'))


if __name__=='__main__':build()
