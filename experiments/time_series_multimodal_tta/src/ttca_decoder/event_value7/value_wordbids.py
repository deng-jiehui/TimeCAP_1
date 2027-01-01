"""Pre- and post-search decisions on signed pairs of phrases. Use the same historical scoring for automation."""
from value_topicviews import (SEED,SEEDS,SPEC,TASKS,OUT,Path,sha,digest,read,publish,table,np,training,monotonic,
    utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY,state,history,controls,posterior,normal,
    residual,informative,strict,freeze,result,pick,snapshot,review_calibration,absent,delivery,vote,stats,metrics,
    good,re,SPACE,FIND,ISSUE,book,DESK,CROWD,press,layout,connection,tokenized,lexical,open_terms,word_index,
    scope,match,SOCIAL,RELEASES,SETUP,write,w,REVISION,SYSTEM,LIMIT,request,decode,benchmark,USUAL,PLAIN,
    HEADER_ONLY,zeros,FIELDS,clean_terms,stemming,records,csr_matrix,sha256,STAMP)
from value_actionloss import (TRAIN,PHASES,CLOSE,UNIT,MAXIMUM,EPSILON,training_log,mark as payoff,infer,evaluate)
import value_topicviews,value_actionloss,value_speechbank,value_streamtext
from scipy.optimize import linear_sum_assignment
from scipy.special import softmax
from itertools import product,chain
from value_specimens import (AREA,PROOF,FIELDSHOWN,COST,SAMPLES,DISAGREE,GROUPS,SERVICE,PANEL,EARLY,
     MAXIMUM_AGE,selection,params,documents)
import value_specimens,value_seek
from value_counterwords import (TOLD,BLIND,PLACEBO,LITERAL,ASSISTED,EXPERIMENT,SIDES,COUNT,TERMS,ticket,entries,
      previous as priors)
import value_counterwords
from contextlib import ExitStack
from value_topicviews import lookup
from value_speechbank import tokens as published_words
from value_twosided import (TOPIC,TRANSLATED,MODES,TRAINING,VERSIONS,arms,receipts,target as executed)
from value_purchases import (plans,weights,post_value,ENOUGH,POST,DYNAMIC,AUTO,act)
from value_actionloss import partitions
from value_reachability import band,possible
from value_decisiontree import response_map
import value_twosided,value_reachability,value_purchases,value_decisiontree
from value_teachviews import (TRACE,READER,POSSIBLE,mark as settled,memory,application)
from value_purchasestudy import TRIAL as LEGACY
from value_repoll import INCUMBENTS
import value_teachviews,value_repoll
from value_stipulate import TRIAL as AUTO_TRIAL

TRIAL='wordbids'
SHEET=AREA/'agenda'
PRIMARY='conditional'
WEIGHED='choose'
SINGLE='sole'
ANY='unrestricted'
AFFIRMATIVE='top'
BASE='strict'
ATTEMPT='agent'
STRONG='conditional_count'
AGE='timing'
TITLE='lexical_title'
OLDER='delay'
MASK='hidden'
FINISHED='previous_agent'
HISTORY=(BASE,'routine',FINISHED)
ALL_WAYS=(TOLD,BLIND,LITERAL,PLACEBO)
EXACT='short'
ALL='full'


def baseline(t,s,tag):
    if tag==FINISHED:
        d=pick(result(LEGACY,t,s),'strict_agent')
        return state(t,s)|dict(p=d['p'],pred=d['pred'])
    return benchmark(t,s,tag)


def candidates(h,way,source):
    for r in h['cases']:
        if way!=ANY and r['way']!=way:continue
        if source==SINGLE:
            if r[TOPIC]>=0 and r[TRANSLATED]>=0:yield r[TOPIC],r[TRANSLATED],r['side'],r['address']
        else:
            for v in (VERSIONS if source==WEIGHED else [source]):
                if r[v]>=0:yield r[v],r[v],r['side'],r['address']


def selection_(h,meta,way=TOLD,version=WEIGHED,scope=DYNAMIC,gate=True,relative=True,active=None):
    # Version and topic choices cannot use the answer, popularity, or even returned-item counts at this date.
    n=len(meta['p']);idx=np.arange(n)
    samples=list(candidates(h,way,version))
    if not samples:return (np.full(n,-1),np.full(n,-1),np.zeros(n))
    a,b,target,topic=np.asarray(samples,int).T
    f=meta[scope];gross=(f[:,a]+f[:,b])/2.
    if active is not None:gross*=active[:,a]|active[:,b]
    extra=meta['p'][:,target]
    heat=np.sqrt(extra*(1.-extra))
    q=np.argmax(gross*heat if relative else gross,axis=1)
    ask=np.where(f[idx,a[q]]<f[idx,b[q]]-EPSILON,b[q],a[q])
    gain=f[idx,ask]
    use=gross[idx,q]>EPSILON if gate else np.ones(n,bool)
    return np.where(use,ask,-1),topic[q],np.where(use,gain,0.)


def eliminate(z,h,meta,actions,live):
    # All historical ranks and intervening intervals except missingness are tested without a response.
    orig,w,c=actions
    candidate=orig.copy()
    for i,j in enumerate(orig):
        if j<0:continue
        if live is not None and not live[i,j]:
            candidate[i]=-1;continue
        res,border=response_map(h['memo'],z,meta['w'][i],i,j)
        if not border and not (res!=res[0]).any():candidate[i]=-1
    return candidate,w,c


def codebook(t,s,z,reader):
    h=application(t,s,z,reader)
    real={k:h[k]for k in ('memo','keys','cases')}
    meta=plans(real,z)
    live=possible(z,*band(real['memo'],meta['p']))if h['keys']else np.zeros((len(meta['p']),0),bool)
    return h,meta,live


def freeze_on(z,h,meta,choice,derive=None,post=POST,retain=None):
    mode='prior'if derive==OLDER else 'none'if derive==MASK else 'actual'
    result_,details=act(z,h,meta,choice,post,mode,anchor=retain)
    strict(z,result_)
    return result_,details


def designs():
    yield ATTEMPT,{}
    for k in ('common','shifted'):
        yield k,dict(way=k)
    yield STRONG,dict(way=LITERAL)
    yield 'pooled_count',dict(way=LITERAL,scope=AUTO,relative=False)
    yield 'pooled_free',dict(way=ANY,scope=AUTO,relative=False)
    yield 'conditional_free',dict(way=ANY)
    yield 'pooled_agent',dict(scope=AUTO,relative=False)
    yield 'literal',dict(version=TOPIC)
    yield 'expanded',dict(version=TRANSLATED)
    yield 'paired',dict(version=SINGLE)
    yield 'skip_disabled',dict(gate=False)
    yield 'rejection_disabled',dict(post='always')
    yield 'both_disabled',dict(gate=False,post='always')


def simulate(t,s,z,base):
    h,meta,live=codebook(t,s,z,READER)
    out={};extra={};pre={k:h[k]for k in ('memo','keys','cases')}
    def show(name,experiment):
        pred,notes=experiment
        assert name not in out
        out[name]=pred
        extra[name]=notes
    for name,plan in designs():
        after=plan.pop('post',POST)
        plan_=selection_(pre,meta,**plan)
        trial=freeze_on(z,h,meta,plan_,post=after);show(name,trial)
        if name in (ATTEMPT,STRONG,BLIND,PLACEBO,'pooled_free','conditional_free'):
            short=eliminate(z,pre,meta,plan_,live)
            compressed=freeze_on(z,h,meta,short)
            np.testing.assert_array_equal(compressed[0]['pred'],trial[0]['pred'])
            show(name+'_short',compressed)
        if name!=ATTEMPT:continue
        for mode in (MASK,OLDER):
            show(mode,freeze_on(z,h,meta,plan_,derive=mode,retain=trial[1]['adopt']))
        np.testing.assert_array_equal(out[MASK]['p'],z['p'])
        for v in [AGE,TITLE]:
            hv=application(t,s,z,v);scores=plans(hv,z)
            show(v,freeze_on(z,hv,scores,plan_))
    for m in (MASK,OLDER,TITLE,AGE,'rejection_disabled'):
        for k in ('request','observed'):np.testing.assert_array_equal(out[ATTEMPT][k],out[m][k])
        np.testing.assert_array_equal(extra[ATTEMPT]['cost'],extra[m]['cost'])
    return out,extra


def spec(s):
    return dict(code=sha(Path(__file__)),stage=s,seed=SEED,seeds=list(SEEDS),actions=sha(executed(s)),
         earlier=sha(settled()),basis=[sha(snapshot(k,s))for k in (AUTO_TRIAL,LEGACY)],design=dict(designs()),
         references=list(HISTORY),reader=READER,modules=[sha(Path(m.__file__))for m in
         (value_repoll,value_teachviews,value_purchases,value_decisiontree,value_reachability)])

def journal(t,s,r):
    f=SHEET/s/(t+'.json');q=f.with_suffix('.npz')
    cfg=spec(s);names=list(r)
    arrays={m:np.stack([v[m]for v in r.values()])for m in next(iter(r.values()))}
    if not q.exists():save_npz(q,**arrays)
    else:
        with np.load(q,allow_pickle=False)as d:
            for k,v in arrays.items():np.testing.assert_array_equal(d[k],v)
    b=dict(spec=cfg,names=names,sha=sha(q))
    if not f.exists():publish(f,b)
    else:assert read(f)==b


def suite(t,s):
    now=monotonic()
    z={name:baseline(t,s,name)for name in HISTORY}
    group={name:absent(a)for name,a in z.items()}
    notes={}
    for name,p in z.items():
        result_,details=simulate(t,s,p,name)
        for which,row in result_.items():
            key=which if name==BASE else name+'_'+which
            assert key not in group
            group[key]=row;notes[key]=details[which]
    journal(t,s,notes)
    print(utc(),t,len(group),round(monotonic()-now,1))
    return group


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PHASES)
    s=p.parse_args().stage
    freeze(TRIAL,s,spec(s),suite,False)
    if s==CLOSE:review_calibration(TRIAL)
