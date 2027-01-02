"""A diagnostic for missing referents, based on names repeated in a topic and its search phrase."""
from value_cluestory import (np,Path,sha,read,publish,table,utc,TASKS,SEED,SEEDS,ArgumentParser,
    Counter,monotonic,FIELD,PUBLIC,DECLINE,FOLDER,FOUNDATION,ISSUER,TEXT,TOPIC,QUOTE,BOTH,NAME,
    info,baseline,offset,TURN,values,config,doc,data,score,path)
import value_cluestory
import re

DONE=FOLDER/'observed_names.json'
REGEX=re.compile(r'\b[A-Za-z][A-Za-z0-9]*(?:&[A-Za-z]+)?\b')
FILLERS={'of','the','for','and','in','on','to','at'}
ENTITY=re.compile(r'^[A-Z]')
SHORT=re.compile(r'^[A-Z0-9&]{2,9}$')


def named(text):
    words=REGEX.findall(text)
    out=set()
    for i,w in enumerate(words):
        if SHORT.fullmatch(w):out.add((w.lower(),))
        if not ENTITY.match(w):continue
        for j in range(i+1,min(len(words),i+6)):
            if words[j]in FILLERS:continue
            if not ENTITY.match(words[j]):break
            out.add(tuple(v.lower()for v in words[i:j+1]))
    return out


def refine(s):
    return ' '.join(w.lower()for w in REGEX.findall(s))


def refers(x,y):
    if x==y:return True
    if len(x)==1 and len(y)>1:
        k=x[0]
        return len(k)>=2 and (''.join(a[0]for a in y)==k or
                 ''.join(a[0]for a in y if a not in FILLERS)==k)
    return False


def concepts(a,b):
    # Both halves must independently identify the same name. No hand-built list of places or assets.
    u=named(a);v=named(b)
    out=set()
    for x in u:
        for y in v:
            if refers(x,y)or refers(y,x):
                out.add(tuple(sorted({' '.join(x),' '.join(y)})))
    return tuple(sorted(out))


def contains(s,key):
    doc_=' '+refine(s)+' '
    return bool(key)and any(' '+name+' 'in doc_ for group in key for name in group)


def audit(t):
    z=info(t,FOUNDATION)
    rows=baseline()[t];ix=offset(t,TURN)
    v=values(ISSUER,FOUNDATION,t,config);h=data(ISSUER,FOUNDATION,t,config)
    out=[]
    for i in ix:
        q=rows.get(str(z['ids'][i]),{}).get(NAME,{})
        if q.get('status')not in (FIELD,PUBLIC):continue
        refs=concepts(q['topic'],q['phrase'])
        for j,variant in enumerate(TEXT):
            has=h['take'][i,j]>=0
            m=doc(h,i,j)if has else dict(issuer='',headline='',excerpt='')
            head=m['issuer']+' '+m['headline']
            s=v['rating'][i,j]
            f=contains(head+' '+m['excerpt'],refs)
            out.append(dict(task=t,index=int(i),variant=variant,names=';'.join('/'.join(x)for x in refs),
               asked=int(bool(refs)),available=int(has),source=m['issuer'],found=int(f),
               in_header=int(contains(head,refs)),in_body=int(contains(m['excerpt'],refs)),
               clear=int(has and s.argmax()<len(s)-2),off=int(has and s.argmax()==len(s)-1)))
    return out


def run():
    start=monotonic()
    cfg=dict(code=sha(Path(__file__)),method=sha(Path(value_cluestory.__file__)),
        input=sha(path(TURN)),reader=sha(score(ISSUER,FOUNDATION)),seed=SEED,seeds=list(SEEDS))
    if not DONE.exists():
        out=[]
        for t in TASKS:
            rows=audit(t)
            out.extend(rows)
            v=[r for r in rows if r['variant']==BOTH]
            print(t,len(v),*[sum(r[k]for r in v)for k in ('asked','found','clear')],flush=True)
        publish(DONE,dict(cfg=cfg,table=table(DONE.with_suffix('.csv'),out),
           seconds=monotonic()-start,utc=utc()))
    v=read(DONE)
    assert v['cfg']==cfg and v['table']==sha(DONE.with_suffix('.csv'))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['audit'])
    p.parse_args()
    run()
