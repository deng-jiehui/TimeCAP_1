"""Before reading or fitting: distinguish an eligible name match from a missing release or expired window."""
from value_meetingverify import (SEED,SEEDS,PATH,SHELF,Path,read,publish,table,digest,sha,utc,
      monotonic,lru_cache,Counter,ArgumentParser,LIFE,INDEX,corpus,visible,normalized)
from value_clueanchor import (concepts,contains,info,baseline,offset,TURN,TASKS,NAME,DECLINE,
      FIELD,PUBLIC,FOUNDATION,path,refine)
from value_linebook import (index,edition,TRAIN,library,source,np,PROOF,INTAKE,DAY)
from value_speechbank import ids,SIGN
from value_wirepages import admitted,corpus as bullets,READY
import value_clueanchor,value_meetingverify,value_linebook,value_speechbank,value_wirepages

SCOPE=PATH/'reach.json'
SHORT='usual'
LONG='seven'
SOURCES=(SHORT,LONG)


def original(t,s,i):
    """The actual earlier legal view. Additional days cannot make a document usable at a new clock."""
    z=info(t,s);g=index();tag=t+'_'+TRAIN
    k=z['source'][i]
    a,b=g[tag+'_ptr'][k:k+2]
    return g[tag+'_idx'][a:b]


@lru_cache(1)
def valid():
    keep=library()[0];h=index();d=source()
    assert len(keep)==len(h['issued'])==len(d['time'])
    np.testing.assert_equal(h['issued'],d['time'])
    return keep


def eligible(t,s,i,cut,period):
    assert period in SOURCES
    if period==SHORT:return original(t,s,i)
    d=source();z=info(t,s)
    assert cut==z['times'][i]
    j=ids(d,z['ids'][i],cut)
    take=(d['time'][j]>=cut-LIFE)&valid()[j]
    candidates=sorted(j[take].tolist(),key=lambda w:(-int(d['time'][w]),str(d['refs'][w])))
    chosen=[];seen=set()
    for k in candidates:
        key=d['hashes'][k]
        if key not in seen:chosen.append(k)
        seen.add(key)
    return np.array(chosen,int)


def attached(clock,span,new):
    # Common recency assumption for the same dated public PDFs, independent of the predicted task.
    return [j for j in visible(new,clock)if new[j]['published']>=clock-span]


@lru_cache(20000)
def original_name(j,terms):
    title,body=edition(j)
    first=contains(index()['sender'][j],terms)
    head=contains(title,terms)
    return first,head,first or head or contains(body,terms)


def find(t):
    rows=baseline()[t];z=info(t,FOUNDATION);current=corpus();doc,seen=bullets();out=[]
    for i in offset(t,TURN):
        q=rows.get(str(z['ids'][i]),{}).get(NAME,{})
        if q.get('status')not in (FIELD,PUBLIC):continue
        names=concepts(q['topic'],q['phrase'])
        cut=int(z['times'][i]);span=max(DAY,int(z['end'][i]-z['start'][i]))
        hit=any(contains(doc[j]['subject']+' '+doc[j]['body'],names)for j in admitted(doc,seen,cut))if names else False
        for name in SOURCES:
            old=eligible(t,FOUNDATION,i,cut,name)
            added=attached(cut,span if name==SHORT else LIFE,current)
            assert np.all(index()['issued'][old]<cut)
            issuer=title=body=issue=more=0
            if names:
                for j in old:
                    x,y,b=original_name(int(j),names)
                    issuer+=x;title+=y;body+=b
                for j in added:
                    r=current[j]
                    issue+=contains(r['issuer'],names)
                    more+=contains(r['issuer']+' '+r['title']+' '+r['body'],names)
            out.append(dict(task=t,index=int(i),window=name,named=int(bool(names)),names=';'.join(
                '/'.join(u)for u in names),clock=cut,usual=len(old),extra=len(added),
                issuer=issuer,title=title,anywhere=body,new_issuer=issue,new_any=more,
                summary=int(hit),found=int(hit or body>0),joint=int(hit or body+more>0)))
    return out


def spec():
    return dict(seed=SEED,seeds=list(SEEDS),compiler=sha(Path(__file__)),index=sha(INDEX),
       previous=[sha(f)for f in (PROOF,SIGN,INTAKE,path(TURN),READY)],
       methods=[sha(Path(m.__file__))for m in (value_clueanchor,value_meetingverify,value_linebook,
                                             value_speechbank,value_wirepages)])


def audit():
    cfg=spec();tic=monotonic()
    if not SCOPE.exists():
        results=[]
        for t in TASKS:
            records=find(t);results+=records
            for name in SOURCES:
                q=[x for x in records if x['window']==name and x['named']]
                print(utc(),t,name,len(q),*[sum(r[k]>0 for r in q)for k in
                     ('issuer','new_issuer','found','joint')],round(monotonic()-tic,2),flush=True)
        publish(SCOPE,dict(cfg=cfg,table=table(SCOPE.with_suffix('.csv'),results),
              utc=utc(),seconds=monotonic()-tic))
    d=read(SCOPE)
    assert d['cfg']==cfg and sha(SCOPE.with_suffix('.csv'))==d['table']


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['audit'])
    p.parse_args();audit()
