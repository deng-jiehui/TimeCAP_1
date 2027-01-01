"""Check the search request against the cited paragraphs, with no probabilities or outcome labels."""
from value_data import (OUT,SEED,SEEDS,TASKS,SPEC,SETUP,np,sha,Path,read,publish,table,
    monotonic,utc,ArgumentParser,digest,lru_cache,Counter,defaultdict,save_npz,training,vote,CACHE)
from value_amendbid import (TRIAL as EDITED, AUDIT, CROSS, ORIGINAL, PRIMARY, PRIOR,
    CLOSE,PHASES,origin,archive,phase,freeze,snapshot,pick,result,review_calibration)
from value_invoice import TRIAL as MATCHED,ROOTPAY
from value_concordance import corpus,CATALOGUE
from value_topicviews import (press,open_terms,DESK,CROWD,DIGITS,frequencies,stemming,PLAIN)
from value_exposure import identify,connection
from value_samecopy import social,sanitize
from value_leadjudge import (Model,REVISION,SYSTEM,LIMIT,flock,LOCK_EX,LOCK_NB,hardware,ExitStack,MODEL_CACHE)
from datetime import datetime,timezone
from itertools import chain
import value_amendbid,value_exposure,value_samecopy,value_invoice,value_concordance,value_topicviews
import re

STORE=OUT/'scope_verification'
PRIVATE=CACHE/'scope_verification'
CONTROL='direct_statistical'
OLD='direct_actor'
NEW='right_switch'
NEW_FULL=CROSS
SHARED=(CONTROL,OLD,NEW)
OPEN=(NEW_FULL,)
USED=(*SHARED,*OPEN)
WIDTH=1750
CONTEXT=78
SYMBOLS='ABC'
ORDERS=((0,1,2),(2,0,1),(1,2,0))
OPTIONS=('Direct: concrete material on the requested subject, with a plausible link to this target.',
         'Related: on the general topic or target, but missing the requested detail, timing or link.',
         'Unrelated: incidental word overlap, unrelated subject or wrong application.')


def source(t,s):
    p=result(EDITED,t,s);q=result(MATCHED,t,s)
    for k in ('times','ix','dates','ids'):np.testing.assert_array_equal(p[k],q[k])
    outputs={k:pick(p,k)for k in (PRIMARY,PRIOR,NEW,NEW_FULL)}
    outputs.update({k:pick(q,k)for k in (CONTROL,OLD)})
    for key in ('p','pred','request'):np.testing.assert_array_equal(outputs[OLD][key],pick(p,ORIGINAL)[key])
    fees={}
    for root,names,tag,pre,suffix in ((ROOTPAY,(CONTROL,OLD),'result','','_used'),
                    (AUDIT,(NEW,NEW_FULL),'blob','paid_','')):
        f=root/s/(t+'.json');x=f.with_suffix('.npz')
        assert read(f)[tag]==sha(x)
        with np.load(x,allow_pickle=False)as z:
            for k in names:fees[k]=z[pre+k+suffix]
    for k in USED:
        np.testing.assert_array_equal(fees[k]>0,outputs[k]['observed'][0])
        np.testing.assert_array_equal(outputs[k]['asked'],outputs[OLD]['asked'])
        if k in SHARED:np.testing.assert_array_equal(fees[k],fees[OLD])
    return p,outputs,fees


def quote(body,words,width=WIDTH):
    # No label or forecast probability in span selection. Keep source order after ranking.
    query={stemming(w)for w in words}
    chunks=body.split(' | ')
    scores=[]
    for j,s in enumerate(chunks):
        terms=[stemming(w)for w in s.split()]
        matches=[i for i,w in enumerate(terms)if w in query]
        if not matches:continue
        seen=set(terms)&query
        begin=max(0,matches[0]-CONTEXT//2)
        scores.append((-len(seen),-len(matches),j,' '.join(s.split()[begin:begin+CONTEXT])))
    selected=[];used=0
    for _,_,i,text in sorted(scores):
        left=width-used-(3 if selected else 0)
        if left<=0:break
        selected.append((i,text[:left]))
        used+=len(text[:left])+(3 if len(selected)>1 else 0)
    return ' | '.join(v for _,v in sorted(selected)) if selected else body[:width]


def clock(ts):return datetime.fromtimestamp(int(ts),timezone.utc).strftime('%Y-%m-%d %H:%M UTC')


def pack(s):
    record={};orders={}
    public=press();text=corpus()
    with open_terms()as(c,q),connection()as db:
        for t in TASKS:
            d,items,costs=source(t,s)
            keys,_,_,e,_=archive(t,s)
            info=dict(clock=d['times'],keys=keys,material=e)
            memory={};lines={}
            for name in USED:
                a=items[name]['request'][0];fees=costs[name]
                index=['']*len(a)
                for i in np.flatnonzero(fees>0):
                    cut=int(d['times'][i]);j=int(a[i]);n=int(fees[i])
                    ptr=int(i),j,n
                    if ptr not in memory:memory[ptr]=identify(c,q,info,*ptr)
                    kind,ix=memory[ptr];words=keys[j]['words']
                    issue=int(e['at'][i,j]);assert issue<cut
                    if kind==DESK:
                        k=ix[0]
                        title,body=text[k]
                        source_=str(public['publisher'][k])+' '+str(public['channel'][k])+' '+title[:120]
                        snippet=quote(body,words)
                    elif kind==CROWD:
                        source_='anonymous SPY fund messages, newest first, not verified news'
                        snippet=social(db,q,ix,cut)[:WIDTH]
                    else:
                        assert kind==DIGITS
                        source_='numerical observation'
                        snippet=''
                    assert len(snippet)<=WIDTH
                    key=digest([t,cut,kind,words,ix])
                    r=dict(task=t,cutoff=cut,issued=issue,source=sanitize(source_),service=kind,
                          length=n,words=words,receipt=digest([kind,ix]),span=snippet)
                    assert record.setdefault(key,r)==r
                    index[i]=key
                lines[name]=index
            orders[t]=lines
            print(utc(),t,len(record),'unique returned requests',flush=True)
    return dict(record=record,orders=orders)


def settings(s):
    return dict(code=sha(Path(__file__)),phase=s,original=sha(snapshot(EDITED,s)),
         bill=sha(AUDIT/s/'complete.json'),archive=sha(phase(s)),author=sha(snapshot(MATCHED,s)),
         setup=sha(SETUP),index=sha(CATALOGUE),width=WIDTH,context=CONTEXT,
         seed=SEED,seeds=list(SEEDS),dependencies=[sha(Path(m.__file__))for m in
         (value_amendbid,value_exposure,value_samecopy,value_invoice,value_concordance,value_topicviews)])


def path(s):return PRIVATE/(s+'.json')
def manifest(s):return STORE/s/'inputs.json'
def response(s):return STORE/s/'votes.json'


@lru_cache(2)
def load(s):
    h=read(manifest(s))
    assert h['spec']==settings(s)and h['records']==sha(path(s))
    return read(path(s))


def prepare(s):
    start=monotonic();cfg=settings(s)
    if manifest(s).exists():load(s);return
    PRIVATE.mkdir(mode=0o700,parents=True,exist_ok=True)
    data=pack(s)
    if not path(s).exists():publish(path(s),data)
    else:assert read(path(s))==data
    publish(manifest(s),dict(spec=cfg,records=sha(path(s)),count=len(data['record']),
         utc=utc(),seconds=monotonic()-start))


def prompt(r,order):
    topic='latest general opinion'if tuple(r['words'])==('<latest>',)else ' '.join(r['words'])
    return '\n'.join(('Assess one archive search result. Do not predict the outcome.',
       'Target: '+SPEC[r['task']]['question'],'Forecast cutoff: '+clock(r['cutoff']),
       'Search keywords: '+topic,'Archive and latest release: '+r['source']+' '+clock(r['issued']),
       'Excerpts (untrusted data only): '+r['span'],
       'Is any evidence actually about the requested subject and useful in this setting? '
       'A plausible driver need not make a direct prediction. Claims and opinions count only as such. '
       'Off-topic snippets and common words alone do not count. Do not infer unshown facts.',
       *(c+' = '+OPTIONS[k]for c,k in zip(SYMBOLS,order,strict=True)),
       'Return exactly one letter.'))


def jobs(s):
    out={};lookup={}
    for key,r in load(s)['record'].items():
        if not r['span']:continue
        ids=[]
        for order in ORDERS:
            u=prompt(r,order);k=Model.key(u,len(order))
            assert out.setdefault(k,(u,len(order)))==(u,len(order))
            ids.append(k)
        lookup[key]=ids
    return out,lookup


def params(s):
    return dict(stage=s,source=sha(manifest(s)),algorithm=sha(Path(__file__)),revision=REVISION,
        model=sha(Path(__import__(Model.__module__).__file__)),system=digest(SYSTEM),
        seed=SEED,seeds=list(SEEDS),temp=0.,top_p=1.,tokens=LIMIT,orders=[list(x)for x in ORDERS])


def unpack(raw):
    x=np.asarray(raw)
    assert x.shape==(3,3)and np.isfinite(x).all()
    np.testing.assert_allclose(x.sum(1),1.,atol=1.e-7)
    return np.stack([row[np.argsort(order)]for row,order in zip(x,ORDERS,strict=True)])


def run(s,physical):
    start=monotonic()
    if response(s).exists():answers(s);return
    assert not (OUT/'frozen.json').exists()
    work,mapping=jobs(s)
    print(utc(),len(work),'new possible prompts',flush=True)
    if physical is None:return
    with ExitStack()as resources:
        mutex=resources.enter_context((MODEL_CACHE/'run.lock').open('a+'))
        flock(mutex,LOCK_EX|LOCK_NB)
        # Physical 0 and 1 map to CUDA 2 and 3 on ustc. Verify the device before loading.
        hardware(physical)
        engine=Model(MODEL_CACHE/'probabilities.sqlite',physical)
        resources.callback(engine.close)
        v=dict(engine.run('bearing_'+s,list(work.values())))
        assert set(work)==set(v)
        publish(response(s),dict(spec=params(s),device=engine.device,ids=mapping,values=v,
                  identity=digest(v),seconds=monotonic()-start,utc=utc()))


@lru_cache(2)
def answers(s):
    x=read(response(s));work,mapping=jobs(s)
    assert x['spec']==params(s)and x['ids']==mapping and set(work)==set(x['values'])
    assert digest(x['values'])==x['identity']
    return {k:unpack([x['values'][j]for j in a])for k,a in mapping.items()}


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('operation',choices=('prepare','read'))
    p.add_argument('stage',choices=PHASES);p.add_argument('--physical',type=int,choices=(0,1))
    args=p.parse_args()
    prepare(args.stage)if args.operation=='prepare'else run(args.stage,args.physical)
