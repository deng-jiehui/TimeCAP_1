"""One paid lookup after reconsideration. Reuse all first answers and the sealed, reader-independent values."""
from value_boundaryappeal import (np,ArgumentParser,Path,Counter,sha,read,digest,publish,table,utc,
       lru_cache,monotonic,SEED,SEEDS,TASKS,CLOSE,PHASES,FITSTAGES,disclosed,history_costs,opportunity,
       current,TERMS,REPLAY,registry,FIRST,WORDS,FACTUAL,MAIN,ACCEPT,IDLE,READY,THIRD,issued,verified,
       certificate2,decisions,receipt3,third,path,amounts,assemble,cases,metadata,bound,book,review,
       patch,contextmanager)
from value_boundaryorders import (ANCHOR,BASELINE,MATCH,AUTO,FALLBACK,RAW,FORCE,TOGETHER,ORIGINAL,
                                  NAMES,HARD,TWO,CALENDARS)
from value_boundaryreader import effects as primary,ASK,ARCHIVE as PREVIOUS
from value_family import evaluate,pairs
import value_boundaryreader as reader
import value_boundaryfactor as factor
import value_boundaryorders as first_orders
import value_boundaryappeal,value_boundaryretry

TRIAL='boundaryround'
ROOT=THIRD/'orders'
ARCHIVE=THIRD/'reports'
UNCHANGED='no_appeal'
WITHOUT='unprotected'
SELECTION='only_choice'
ABSTAIN='stop'
REJECT='rejection'
CHANGED='amendment'
HOLD='stop_only'
OLD='from_previous_'


def effects():
    out=primary()+[BASELINE+','+','.join(ANCHOR+k for k in (UNCHANGED,WITHOUT,HOLD)),
         ANCHOR+HOLD+','+ANCHOR+AUTO,
         ANCHOR+MATCH+','+ANCHOR+HOLD,ANCHOR+UNCHANGED+','+ANCHOR+OLD+FACTUAL]
    pairs(out)
    return out


def direct(item):
    return item['term']if item['yes']else -1


def combine(original,previous,recent,catalogue):
    # Same exact-resolution rules apply on both sides of each intervention.
    index=verified(original,catalogue)
    first=verified(previous,catalogue)
    new=verified(recent,catalogue)
    return index|new,first,new


def adjust(op,shown,previous,raw,proposals,score,reports):
    n=len(score)
    empty=lambda:np.full(n,-1,int)
    hold=op[AUTO].copy()
    other={k:empty()for k in (WITHOUT,UNCHANGED,OLD+FACTUAL)}
    for i,row in proposals.items():
        eligible=lambda j:j if j>=0 and score[i,j]>0. else -1
        initial=previous[i]
        other[OLD+FACTUAL][i]=eligible(direct(initial[FACTUAL]))
        other[UNCHANGED][i]=eligible(direct(initial[MAIN]))
        other[WITHOUT][i]=eligible(direct(raw[i][MAIN]))
        a=row[MAIN];k=op[ASK][i];matched=op[MATCH][i]
        abstain=a['status']==IDLE
        if abstain:hold[i]=-1
        if abstain:group=ABSTAIN
        elif k<0:group=REJECT
        elif shown[i]==1:group=SELECTION
        elif k!=matched:group=CHANGED
        else:group='same_choice'
        if shown[i]==1 and k>=0:assert k==matched
        reports.append(dict(position=i,examples=shown[i],group=group,stopped=abstain,original=other[UNCHANGED][i],
               new=k,automatic=op[AUTO][i],prior=initial[MAIN]['term'],offered=raw[i][MAIN]['term'],
               corrected=a['term'],raw=other[WITHOUT][i],exact=row[FACTUAL]['exact'],action=a['action'],
               declined=a['reason'],draft_status=row[FACTUAL]['status']))
    op[HOLD]=hold
    op.update(other)
    assert np.array_equal(op[HOLD]>=0,(op[AUTO]>=0)&
                 np.array([i not in proposals or proposals[i][MAIN]['status']!=IDLE for i in range(n)]))
    return op


def reserve(t,s):
    z=current(t,s);p=z['p'].mean(0)
    h=disclosed(t,s)
    if h:assert max(h['end'])<min(z['times'])
    old=decisions(s)[t];recent=third(s)[t];support=cases(s)[t];original=bound(s)[t]
    assert set(original)==set(recent)==set(support)==set(old)
    if h:score=history_costs(h,p)
    else:score={k:np.zeros((len(p),0))for k in ('score','raw')}
    q={};shown={};prior={};raw={}
    for key,g in support.items():
        i=int(key)
        assert g['id']==str(z['ids'][i])and g['cut']==z['times'][i]
        q[i],prior[i],_=combine(original[key],old[key],recent[key],registry()[t])
        assert set(q[i])==set(NAMES)
        assert prior[i][MAIN]==g['previous']and review(prior[i][MAIN],score['score'][i])==g['rejection']
        shown[i]=len(g['alternatives']);raw[i]=recent[key]
    ops,rows,shared=assemble(opportunity(t,s),q,score['score'],score['raw'])
    extras=[]
    ops=adjust(ops,shown,prior,raw,q,score['score'],extras)
    return dict(ids=digest(z['ids'].tolist()),choices={k:v.tolist()for k,v in ops.items()},
           strengths=amounts(h).tolist(),common=shared.tolist()),rows,extras


def docket(s):return ROOT/s/'complete.json'


def spec(s):
    return dict(seed=SEED,seeds=list(SEEDS),context=metadata(s),phase=s,treatment=BASELINE,suite=effects(),
      previous=[sha(issued(s)),sha(certificate2(s))],current=sha(receipt3(s)),cases=sha(path(s,REPLAY)),
      records=[sha(book(x))for x in FITSTAGES],code=sha(Path(__file__)),modules=[sha(Path(m.__file__))for m in
                  (reader,first_orders,factor,value_boundaryappeal,value_boundaryretry)])


def run(s):
    tic=monotonic();cfg=spec(s);f=docket(s)
    if f.exists():checked(s);return
    all_={};records=[];detail=[]
    for t in TASKS:
        x,plans,out=reserve(t,s)
        records.extend(dict(task=t,**r)for r in plans)
        detail.extend(dict(task=t,**r)for r in out)
        all_[t]=x
        print(utc(),t,dict(Counter(r['group']for r in out)),flush=True)
    publish(f,dict(spec=cfg,orders=all_,hash=digest(all_),table=table(f.with_suffix('.csv'),records),
       details=table(f.parent/'detail.csv',detail),utc=utc(),seconds=monotonic()-tic))


@lru_cache(2)
def checked(s):
    f=docket(s);a=read(f)
    assert a['spec']==spec(s)and a['hash']==digest(a['orders'])
    assert sha(f.with_suffix('.csv'))==a['table']and sha(f.parent/'detail.csv')==a['details']
    return a['orders']


def orders(t,s):
    u=checked(s)[t]
    assert u['ids']==digest(current(t,s)['ids'].tolist())
    return ({k:np.asarray(v,int)for k,v in u['choices'].items()},np.asarray(u['strengths']).reshape(-1,2),
              np.asarray(u['common'],bool))


def schedules():
    for label,prefix in (('original',ACCEPT),('settled',None),('available',TOGETHER)):
        names=[ANCHOR+prefix+k for k in TWO]if prefix else [
              ANCHOR+ASK,ANCHOR+ACCEPT+FACTUAL,ANCHOR+UNCHANGED,ANCHOR+OLD+FACTUAL]
        yield (reader.PRIMARY,'field',TOGETHER if label=='available'else label),names


def measure(s,step):
    if step=='orders':run(s)
    elif step=='read':
        with patch.multiple(reader,TRIAL=TRIAL,ARCHIVE=ARCHIVE,orders=orders,docket=docket,effects=effects):
            reader.run(s)
    elif step=='inference':
        assert s==CLOSE
        evaluate(TRIAL,'mechanism',effects())
    else:
        assert s==CLOSE and step=='components'
        with patch.multiple(factor,TRIAL=TRIAL,LEDGER=ARCHIVE,schedules=schedules):factor.run()


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('phase',choices=PHASES)
    p.add_argument('step',choices=('orders','read','inference','components'))
    a=p.parse_args();measure(a.phase,a.step)
