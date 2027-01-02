"""Common action space. One edition pair per request, all aligned claims, no future issuer selection."""
from value_issuename import (SEED,SEEDS,TASKS,SPEC,np,sha,Path,read,publish,digest,ArgumentParser,table,
    utc,monotonic,lru_cache,Counter,defaultdict,save_npz,EARLY,TRAIN,CLOSE,PHASES,FITSTAGES,informative,
    state,clean,query,signature,normalize,indices,ENOUGH,MAXIMUM,TOL,EPSILON,UNIT,PRIOR,PRIMARY,CLOUD,
    ROUTES,base,metadata,HOME,TEXT,MEASURE,NOW,DELAYED,DELAYS,CLOCK,ROOT,SETTLE,HEADING,CURRENT,
    CHANGE,FIELDS,ALLOWED,address,book,path,records,FINAL,plan,lexicon,FACT,HIDE,FLIP,UPDATED,BLIND,
    REVERSE,CUE,PARENT,SECOND,receipt,READY,IDLE,cutoff,CARDS,ANSWERS,registry,marker,vectors,judgments)
from value_releasedpairs import (features,receipt as headers,archive as texts,DIM)
from value_wholeissue import library,returns,centered
from value_pairindex import ASK,NEWEST,DENSE,CONDITIONAL,order,bank,correct,passage,score,value,coefficient
from value_pairpolicy import ATLAS,HYPOTHESES,MAIN
import value_issuename,value_wholeissue,value_pairindex,value_releasedpairs

AUTO=(ASK,NEWEST,DENSE,CONDITIONAL)
ADMIT='yes'
OPEN='unbound'
CONFIRM='hard'
ORIGINAL='missing_contract'
RULES=(ADMIT,OPEN,CONFIRM,ORIGINAL)
LANGUAGE=(FACT,FACT+CUE,UPDATED,MAIN,HIDE,HIDE+CUE,BLIND,BLIND+CUE,FLIP,FLIP+CUE,REVERSE,REVERSE+CUE)
LOTS=ROOT/'rollout'


def maxpool(terms,weights):
    assert terms.ndim==2 and len(terms)==len(weights)>0 and np.all(weights>0.)
    return normalize(np.average(terms.astype(float),weights=weights,axis=0))


@lru_cache(14)
def context(t,s,mode=NOW):
    z=state(t,s);d=records(t,s,mode);series=registry()[0][t]
    a=library(t,s,mode);rows=book(t,s,mode)
    np.testing.assert_array_equal(d['ix'],a['ix'])
    np.testing.assert_array_equal(d['clocks'],z['times'][d['ix']])
    assert len(rows)==len(d['pos'])
    vocab=vectors();items=features(t,s,mode)
    table_=np.zeros((len(rows),DIM));active=np.zeros(len(rows),bool)
    units=np.zeros(len(rows),int)
    for j,q in enumerate(rows):
        h=digest(list(address(q)))
        assert h==d['identity'][j] and q['date']==d['pos'][j] and q['clock']<d['clocks'][q['date']]
        if h not in series:continue
        active[j]=True
        heading=vocab[signature(series[h])]
        ids=np.asarray(q['pieces'],int)
        units[j]=max(len(ids),1)
        if len(ids):
            p=np.searchsorted(a['slots'],ids)
            np.testing.assert_array_equal(a['slots'][p],ids)
            weights=a['stop'][p]-a['start'][p]
            excerpt=maxpool(items['after'][ids]+items['added'][ids],weights)
        else:
            assert q['kind']==SETTLE
            excerpt=heading
        table_[j]=normalize(heading.astype(float)+excerpt.astype(float))
    count=np.diff(d['ptr'])
    weight=np.divide(1.,count,out=np.zeros(len(count)),where=count>0)[d['pos']]
    b=dict(task=t,s=s,z=z,d=d,ix=d['ix'],ptr=d['ptr'],pos=d['pos'],v=table_,active=active,
           units=units,weight=weight,contract=np.array([x['kind']==SETTLE for x in rows],bool))
    if s in FITSTAGES and t in informative():b['y']=a['y']
    return b


def allowed(b,q,rule):
    assert rule in RULES
    if rule==OPEN:return b['active'].copy()
    flag=CONFIRM if rule==CONFIRM else ADMIT
    eligible={h for h in registry()[0][b['task']]if judgments()[b['task'],q,h][flag]}
    cap=b['active']&np.isin(b['d']['identity'],list(eligible))
    if rule==ORIGINAL:cap&=~b['contract']
    return cap


def select(b,score_,mask):
    assert np.isfinite(score_).all() and score_.shape==mask.shape==b['active'].shape
    assert np.all(~mask|b['active'])
    out=np.full(len(b['ix']),-1,int)
    for i,(lo,hi)in enumerate(zip(b['ptr'],b['ptr'][1:])):
        options=lo+np.flatnonzero(mask[lo:hi])
        if len(options):out[i]=options[np.argmax(score_[options])]
    return out


def match(b,q,operator=ADMIT):
    if q['status']!=READY:return np.full(len(b['ix']),-1,int)
    v=lexicon()[signature(query(q['query']))]
    return select(b,b['v']@v,allowed(b,q['query'],operator))


def gradient(b,mask,view,category):
    assert b['s']in FITSTAGES
    pos=b['pos'];d=b['d'];ok=d['served'][pos]&b['active']&mask[pos]
    g=returns(b['z'],b['ix'][pos],d[view],b['y'][pos])[0]
    if category is not None:g*=d[view].argmax(1)==category
    # Recenter within the admitted set for automation. No unseen issuer votes in an earlier fit.
    num=np.bincount(pos,weights=ok.astype(float),minlength=len(mask))
    amount=np.bincount(pos,weights=ok*g,minlength=len(mask))
    rel=(g-amount[pos]/np.maximum(num[pos],1.))*ok/np.maximum(num[pos],1.)
    return rel@b['v']


def directions(a,b,paid,view,category):
    return np.stack([normalize(gradient(a,a['d']['served'],view,j)+gradient(b,paid,view,j))
                     for j in (None,category)])


def automatic(b,vec):
    q=bank()[signature(query(SPEC[b['task']]['question']))]
    return {k:select(b,b['v']@v,b['active'])for k,v in zip(AUTO,(q,np.zeros_like(q),*vec))}


def current(s,mode):
    return dict(issues=sha(path(s,mode)),embeddings=sha(headers(s)),text=sha(texts(s)),profile=mode)


def config():
    return dict(program=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),catalog=sha(CARDS),
      lookup=sha(ANSWERS),features=sha(marker()),language=sha(FINAL),topics=sha(receipt(SECOND)),
      stages=[current(s,NOW)for s in FITSTAGES],dependencies=[sha(Path(m.__file__))for m in
        (value_issuename,value_wholeissue,value_pairindex,value_releasedpairs)])
