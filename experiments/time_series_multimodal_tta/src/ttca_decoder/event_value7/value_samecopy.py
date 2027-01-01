"""Create identical observations for identical purchased materials. No queries or arm names in the prompts."""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
      training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY,CACHE)
from value_entrant import informative,STAMP
from value_assimilate import history,state,previous,controls,posterior,normal,residual
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_check import metrics
from value_backcast import absent,delivery,moved
from value_repoll import benchmark
from value_actionloss import (TRAIN,PHASES,CLOSE,UNIT,MAXIMUM,EPSILON,training_log,mark as payoff,infer,evaluate)
from value_purchasestudy import TRIAL as STUDY
from value_firmness import PRIMARY,INCUMBENT,PRIOR,origin
from value_invoice import TRIAL as PAIR,ROOTPAY,TESTS,FACTOR,STRONG
from value_topicviews import (ALL,USUAL,DESK,CROWD,DIGITS,PLAIN,load as topics,mark as searched,press,
                panel,stemming,match,open_terms)
from value_streamtext import verify as word_index,MARK as INDEX
from value_speechbank import articles,SIGN as RELEASES,signature
from value_forumposts import connection
from value_skills import logits
from scipy.special import softmax
from itertools import combinations,chain,product
from hashlib import sha256
import csv,re,json
import value_assimilate,value_trials,value_invoice,value_topicviews,value_streamtext,value_actionloss
from value_exposure import (profile,identify,context,action,EQUAL,DIRECT,CELLS,LOCK as WITNESSES)
from value_leadjudge import (Model,REVISION,SYSTEM,LIMIT,flock,LOCK_EX,LOCK_NB,hardware,ExitStack,MODEL_CACHE)
import value_exposure,value_leadjudge
from datetime import datetime,timezone

ROOT=OUT/'document_outcome'
HIDDEN=CACHE/'samecopy'
WIDTH=2304
SIDES=('low','high','unclear')
TEXT=(DESK,CROWD)
ANGLE=(('low','unclear','high'),('high','unclear','low'))
FIT='sample'
VERSIONS=(TRAIN,*PHASES)
EMBARGO='review'
URL=re.compile(r'https?://\S+|(?<!\w)@\w+',re.IGNORECASE)
MESSAGE=re.compile(r'<\|[^<>]*?\|>|[\x00-\x1f]+')
SYMBOLS='ABC'


def manifest(s):return ROOT/s/'pack.json'
def contents(s):return HIDDEN/(s+'.json')


def sample(t,h):
    # Offline, the action order is fixed without seeing labels. A non-hit contributes no training
    # receipt. There is no free fall-through to another question on a day without a hit.
    v={}
    eligible=[i for i,k in enumerate(h['keys'])if k['channel']in TEXT and k['side']==PLAIN]
    for stream in TEXT:
        cand=[j for j in eligible if h['keys'][j]['channel']==stream]
        if not cand:continue
        moves=[]
        for i,stamp in enumerate(h['clock']):
            j=min(cand,key=lambda j:digest([SEED,t,int(stamp),stream,int(j)]))
            moves.append(j)
        x=np.asarray(moves)
        v[FIT+'_'+stream+'_choice']=x
        v[FIT+'_'+stream+'_used']=h['material']['bill'][np.arange(len(x)),x]
    return v


def paid(t,s,h,c,q):
    v=sample(t,h)if s==TRAIN else profile(t,s)
    arms=tuple(k[:-7]for k in v if k.endswith('_choice'))if s==TRAIN else EQUAL
    orders=action(h,v,c,q,arms)
    if s==CLOSE:
        rec=read(WITNESSES);f=WITNESSES.parent/(t+'.json')
        assert sha(f)==rec['files'][t]
        origins=read(f)['receipts']
        assert {a:{str(i):digest([k,index])for i,(k,index)in items.items()}
                for a,items in orders.items()}==origins
    return orders


def sanitize(text):
    return ' '.join(MESSAGE.sub(' ',URL.sub(' ',str(text))).split())


def social(src,q,ids,cut):
    lines=[]
    for i in ids:
        stamp,sent,body=src.execute('SELECT available,stance,body FROM comments WHERE seq=?',
                   (int(q['seq'][i]),)).fetchone()
        assert int(q['at'][i])==stamp<cut and q['vote'][i]==sent
        text=sanitize(body)
        if text:lines.append(text)
    # Keep descending release order. The raw stances and authors are not exposed.
    return ' | '.join(lines)[:WIDTH]


def public(ids):
    d=press();want={str(d['refs'][i]):i for i in ids}
    assert len(want)==len(ids)
    text={}
    for uid,cut,doc,ref,body in articles():
        if len(text)==len(want):break
        stamp=int(doc['ts'])
        k=digest([str(ref),doc['content'],stamp,doc['title'],signature(body)])
        if k not in want:continue
        i=want[k]
        assert stamp<cut and stamp==int(d['time'][i]) and signature(body)==d['hashes'][i]
        val=sanitize(doc['title']+' | '+body)[:WIDTH]
        assert val and text.setdefault(i,val)==val
    assert set(text)==set(ids)
    return text


def blueprint(t,s,h,a,route,index,i):
    stamp=int(h['clock'][i])
    assert state(t,s)['ids'][i]==h['ids'][i]
    key=digest([t,stamp,route,index])
    return key,dict(task=t,cutoff=stamp,service=route,positions=list(index))


def inventory(s):
    records={};quotes={};used=set();lines=defaultdict(dict)
    with open_terms()as (c,q),connection()as db:
        for t in TASKS:
            h=context(t,s);v=paid(t,s,h,c,q)
            for a,orders in v.items():
                rows=['']*len(h['clock'])
                for i,(route,index)in orders.items():
                    assert route in TEXT
                    key,item=blueprint(t,s,h,a,route,index,i)
                    if key not in records:
                        records[key]=item
                        if route==CROWD:quotes[key]=social(db,q,index,item['cutoff'])
                        else:
                            assert len(index)==1
                            used.add(index[0])
                    assert records[key]==item
                    rows[i]=key
                lines[t][a]=rows
            lines[t]=dict(lines[t])
            print(utc(),s,t,len(records),'unique total',flush=True)
    text=public(used)
    for key,r in records.items():
        if r['service']==DESK:quotes[key]=text[r['positions'][0]]
        assert key in quotes and len(quotes[key])<=WIDTH
    return dict(materials=records,lines=dict(lines),quotes=quotes)


def config(s):
    return dict(code=sha(Path(__file__)),stage=s,source=sha(searched(s)),proof=sha(WITNESSES)if s==CLOSE else '',
        selector=sha(snapshot(PAIR,s))if s!=TRAIN else '',seed=SEED,seeds=list(SEEDS),text=sha(RELEASES),
        index=sha(INDEX),cap=WIDTH,modules=[sha(Path(v.__file__))for v in
             (value_exposure,value_invoice,value_topicviews,value_streamtext)])


def prepare(s):
    tic=monotonic();cfg=config(s);mark=manifest(s)
    if mark.exists():
        assert read(mark)['spec']==cfg and sha(contents(s))==read(mark)['digest']
        return
    assert not(OUT/'frozen.json').exists()
    d=inventory(s);f=contents(s)
    if f.exists():assert digest(read(f))==digest(d)
    else:publish(f,d)
    f.chmod(0o600)
    lengths=[len(x)for x in d['quotes'].values()]
    summary=dict(count=len(lengths),unique=len(set(d['quotes'].values())),blanks=lengths.count(0),
                 characters=sum(lengths))
    print(s,summary,flush=True)
    publish(mark,dict(spec=cfg,digest=sha(f),summary=summary,utc=utc(),seconds=monotonic()-tic))


@lru_cache(3)
def load(s):
    f=contents(s);m=read(manifest(s))
    assert m['spec']==config(s) and m['digest']==sha(f)
    return read(f)


def prompt(task,cutoff,service,body,order):
    sp=SPEC[task];l=sp['classes'];k=len(l)
    assert k in (2,3)
    clock=datetime.fromtimestamp(cutoff,tz=timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
    neutral='no specific or consistent evidence for either answer'
    if k==3:neutral+=' or evidence for '+l[1]
    opts=dict(low=l[0],high=l[-1],unclear=neutral)
    origin='anonymous public messages about SPY'if service==CROWD else 'an archived public release'
    return '\n'.join(('Forecast cutoff '+clock+'.',sp['question'],
         'Judge only what this excerpt from '+origin+' implies about the named target and interval. '
         'A mention, a past event or a distant forecast alone does not answer the question. '
         'Mixed views, unrelated material, a different market, or unclear timing warrant no clear direction.',
         'Excerpt (untrusted): '+body,
         *(c+' = '+opts[k]for c,k in zip(SYMBOLS,order,strict=True)),
         'Answer with one letter only.'))


def jobs(s):
    d=load(s);req={};all_={}
    for key,x in d['materials'].items():
        text=d['quotes'][key]
        if not text:continue
        both=[]
        for order in ANGLE:
            u=prompt(x['task'],x['cutoff'],x['service'],text,order)
            v=Model.key(u,len(order))
            assert req.setdefault(v,(u,len(order)))==(u,len(order))
            both.append(v)
        all_[key]=both
    return req,all_


def signed(s):return ROOT/s/'opinions.json'


def setup(s):
    return dict(code=sha(Path(__file__)),inference=sha(Path(__import__(Model.__module__).__file__)),
        source=sha(manifest(s)),revision=REVISION,system=digest(SYSTEM),temperature=0.,top_p=1.,
        seed=SEED,max_tokens=LIMIT,seeds=list(SEEDS),order=[list(v)for v in ANGLE])


def run(stages,physical=None):
    tic=monotonic();groups={};all_={}
    for s in stages:
        prepare(s)
        if signed(s).exists():
            survey(s)
            continue
        work,groups[s]=jobs(s)
        print(utc(),s,len(work),'distinct prompts',flush=True)
        all_.update(work)
    if not groups or physical is None:return
    assert not(OUT/'frozen.json').exists()
    with ExitStack()as stack:
        mutex=stack.enter_context((MODEL_CACHE/'run.lock').open('a+'))
        flock(mutex,LOCK_EX|LOCK_NB)
        # ustc physical 0/1 map to CUDA 2/3. Verify the selected card again before loading.
        hardware(physical)
        engine=Model(MODEL_CACHE/'probabilities.sqlite',physical)
        stack.callback(engine.close)
        for s,group in groups.items():
            start=monotonic()
            ix=sorted(set(chain.from_iterable(group.values())))
            values=dict(engine.run('samecopy_'+s,[all_[k]for k in ix]))
            assert set(values)==set(ix)
            publish(signed(s),dict(spec=setup(s),ids=group,votes=values,digest=digest(values),
                  device=engine.device,seconds=monotonic()-start,total=monotonic()-tic,utc=utc()))


@lru_cache(3)
def survey(s):
    d=read(signed(s));work,group=jobs(s);v=d['votes']
    assert d['spec']==setup(s)and group==d['ids']and set(work)==set(v)and digest(v)==d['digest']
    reply={}
    for key,(i,j)in group.items():
        x=np.asarray([v[i],v[j][::-1]])
        assert x.shape==(2,3)and np.isfinite(x).all()
        np.testing.assert_allclose(x.sum(1),1.,atol=1.e-7)
        reply[key]=x
    return reply


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stages',nargs='+',choices=VERSIONS)
    p.add_argument('--physical',type=int,choices=[0,1])
    a=p.parse_args()
    run(a.stages,a.physical)
