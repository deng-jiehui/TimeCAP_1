"""Read each unique offer once, in models and interventions isolated by hash.
Every admissible opportunity stays in evaluation. Never read a calibration outcome to issue requests.
"""
from value_data import (OUT,CACHE,SEED,SEEDS,TASKS,SPEC,SETUP,np,sha,Path,read,publish,table,
    monotonic,utc,ArgumentParser,digest,lru_cache,Counter,defaultdict,save_npz,training,vote,DAY,
    input_path,limits,prefix,data,stats)
from value_entrant import informative,STAMP
from value_assimilate import state,posterior
from value_firmness import origin,PRIMARY,PRIOR
from value_livebid import TRIAL as PREMIUM,GRANDFATHER,RESEARCH
from value_measurement import (base as incumbent,CLOUD,MODE)
from value_liveissue import versions,SERIAL
from value_trials import freeze,mark as snapshot,pick,result,review_calibration,strict
from value_actionloss import (UNIT,MAXIMUM,infer,evaluate,EPSILON,START,TRAIN_WIDTH)
from value_wager import joined,frames
from value_pricedesk import EARLY,TRAIN,CLOSE,PHASES
from value_backcast import delivery,absent,moved
from value_speechbank import (source as articles,articles as recover,ids as visible,signature,BLOCK,SIGN)
from value_topicviews import stemming
from value_seek import write,request,w,REVISION,SYSTEM,LIMIT
from value_recipe import verify
from replay_data import Model,hardware,stamp,flock,LOCK_EX,LOCK_NB
from replay_read import add_neutral
import value_seek,value_speechbank,value_liveissue,value_assimilate
import gzip,re,json,os,sqlite3
from datetime import datetime,timezone
from contextlib import ExitStack,closing
from itertools import product,chain
from hashlib import sha256
from scipy.special import softmax
from scipy.sparse import csr_matrix
from value_passagebank import (ROOT,SECRET,INVENTORY,ARCHIVE,INDEX,CEILING,READER,STARTS,MAX_AGE,
       tokens,key,terms,records,book,docrows,segment,retrieve)
import value_passagebank
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from value_phraseplanseq import (FIRST,LESSONS,WRITER,SIGNED,ASK,MISTAKE,SHAM,COLD,ACTOR,MECHANICAL,RAW,STANDARD,
       OPTIONS,USE,DISPLAY,EXAMPLE,NEEDS,focus,lessons,phrases,early,residual,targets,resolve)
import value_phraseplanseq
from value_directquote import (FILES,CLAIM,CATEGORIES,PARTS,K1,B,WINDOW,WORK,scope,assigned,query_matrix,
          issues,validate,mark as found,load as loaded)
import value_directquote
from replay_data import clean
from value_witnessline import (FOLDER,MODEL_CACHE,LOCK,BODY,SENTENCE,COVER,LENGTH,TITLE,ALL,REMOVED,
       deletion,describe,prompt,prepare as prompts,jobs,stamp_for,validate_values,inference,run,final,unpack)
from unittest.mock import patch
import value_witnessline
from value_directquote import active,scores,allocate
from value_phraseplanseq import SYMBOL,binary,useful,top
from value_actionloss import partitions
from value_firmness import box
from value_purchases import weights,value,ENOUGH
import value_firmness,value_purchases,value_actionloss
from value_addresscue import (SECOND,TRACE,ATTEMPT,ORDERS,CODES,REPAIR,FALSE,NONE,NODRAFT,MENTOR,FREE,
          LIST,BASIC,NAIVE,SUBJECT,TYPED,CONTENT,GUIDES,SIZE,LABEL,prefix_rows,materials,offers,program,names,literal)
from value_deletions import OMISSION,MUTEX
import value_addresscue
from value_telegraph import (PAGE,WIDE,AGENDA,LEADS,UNION,enabled,listing,fetch,check,source_passages)
from value_skills import logits
from value_trials import validate as valid_trial
import value_telegraph
from value_linecredit import (DIARY,VOLUME,FIRM,ALLREAD,NOVEL,DIFFERENCE,DISPLACED,CLOSED,DESIGNS,
   LEARN,FIX,WASTE,GLOBAL,NOHOLD,REROUTE,OPEN,GUARDS,PERSON,ROBOT,DIRECT,TYPE,CURRENCY,JITTER,
   take,voice,report,fit,adjust,value_,direction,consent,price,credit,bids,possible,select,counter,dispatch)
import value_linecredit,value_deletions

ROUTES=(PRIOR,PRIMARY,CLOUD)
PLAIN='phrase'
RESERVED=DIARY/'inference'
INTERVENTIONS=(BODY,COVER,TITLE,LENGTH)
PATHS=(DIRECT,TYPE)


@lru_cache(63)
def base(t,s,k):
    assert k in ROUTES
    if k==PRIOR:return state(t,s)
    aux=incumbent(t,s,k)
    np.testing.assert_array_equal(aux['ix'],state(t,s)['ix'])
    return aux


def envelope(t,s):
    if s==TRAIN:return np.ones(len(state(t,s)['ix']),bool)
    return np.any([possible(base(t,s,k))for k in ROUTES],axis=0)


def metadata(s):
    if s==TRAIN:return {}
    return {k:digest({t:digest([base(t,s,k)['p'].tolist(),base(t,s,k)['pred'].tolist()])for t in TASKS})
         for k in ROUTES}


@lru_cache(42)
def ledger(t,s,route):
    assert route in PATHS and s in PARTS
    requests,d=loaded(t,s)
    x=d|dict(via_title=np.zeros_like(d['document'],bool))
    if route==TYPE:
        extras,y=fetch(t,s)
        requests=requests+extras
        x={k:np.column_stack([x[k],y[k]])for k in x}
    # Only eliminate rows that cannot possibly change a decision for ANY of the three prior states.
    active=envelope(t,s)
    segment_=np.where(active[:,None],x['segment'],-1)
    return requests,x|dict(segment=segment_)


def tag(route,s,kind):return RESERVED/route/s/(kind+'.json')


@lru_cache(32)
def settings(route,s,kind):
    return dict(experiment=route,stage=s,kind=kind,bounds=metadata(s),cap=MAXIMUM,
       direct=sha(found(s)),edition=sha(check(s))if route==TYPE else '',name=sha(Path(__file__)),
       judgment=value_witnessline.spec(s,kind),revision=REVISION,seed=SEED,seeds=list(SEEDS),
       code=[sha(Path(m.__file__))for m in (value_linecredit,value_firmness,value_telegraph)])


def references(route,s,kind):
    if route==DIRECT and s==TRAIN and kind in (BODY,COVER):return stamp_for(s,kind)
    return tag(route,s,kind)


@lru_cache(24)
def ballots(route,s,kind):
    f=references(route,s,kind)
    if f==stamp_for(s,kind):return final(s,kind)
    record=read(f)
    assert record['spec']==settings(route,s,kind)
    assert record['data']==digest([record['indices'],record['answers']])
    return record


def answered(t,s,kind,route):
    return unpack(t,s,kind,lambda x,y:ballots(route,x,y),lambda u,v:ledger(u,v,route))


def do(route,s,kind,gpu):
    if references(route,s,kind).exists():ballots(route,s,kind);return
    assert references(route,s,kind)==tag(route,s,kind), 'First finish the original fit reader'
    def make(k,v,q):return prompts(k,v,q,lambda a,b:ledger(a,b,route))
    def run_():
        run(s,kind,gpu,path=tag(route,s,kind),settings=lambda a,b:settings(route,a,b),assemble=make)
    if kind in (COVER,LENGTH):
        work,_=jobs(s,kind,make)
        value_deletions.check(work)
        with patch.multiple(value_witnessline,MODEL_CACHE=OMISSION,LOCK=MUTEX):run_()
    else:run_()


def study(route,t,kind):
    a,ok=answered(t,TRAIN,BODY,route)
    b,erased=answered(t,TRAIN,COVER,route)
    assert np.array_equal(ok,erased)
    return credit(t,kind,a,b)


def declaration(route):
    return dict(method=route,preflight=sha(STAMP),seed=SEED,seeds=list(SEEDS),training=sha(SETUP),
       script=sha(Path(__file__)),voices=sha(Path(value_linecredit.__file__)),prior=VOLUME,limit=MAXIMUM,
       prices=sha(Path(value_purchases.__file__)),ledger=sha(Path(value_actionloss.__file__)),
       kinds=list(DESIGNS),base=sha(references(route,TRAIN,BODY)),mask=sha(references(route,TRAIN,COVER)))


def accounts(route):return DIARY/route/'earned.json'


def settle(route):
    f=accounts(route);tic=monotonic();cfg=declaration(route)
    if f.exists():assert read(f)['spec']==cfg;return
    records_=[];tasks={}
    for t in TASKS:
        items,d=ledger(t,TRAIN,route)
        a,ok=answered(t,TRAIN,BODY,route)
        b,erased=answered(t,TRAIN,COVER,route)
        assert np.array_equal(ok,erased)
        tag_=f.parent/(t+'.json');data_=tag_.with_suffix('.npz')
        report_=[];h={}
        if not tag_.exists():
            for k in DESIGNS:
                hist=credit(t,k,a,b)
                h.update({k+'_'+key:value for key,value in hist.items()})
                if not hist:continue
                _,_,fence=prefix_rows(t)
                assert hist['first'].min()>=fence
                assert hist['mature'].max()<state(t,CLOSE)['times'].min()
                for j,r in enumerate(items):
                    pos=r.get('source',CODES)
                    report_.append(dict(task=t,kind=k,index=j,arm=r['arm'],topic=r['topic'],source=pos,
                       raw=r['query'],n=len(hist['net']),status=r['status'],hit=int(ok[hist['ix'],j].sum()),
                       beta=float(hist['beta'][j]),positive=bool(hist['allow'][1,j]),negative=bool(hist['allow'][0,j]),
                       communicated=int(hist['active'][:,j].sum()),brier_gain=float(hist['brier'][:,j].sum()),
                       net_gain=float(hist['net'][:,j].sum())))
            if data_.exists():
                with np.load(data_,allow_pickle=False)as archive:
                    assert set(h)==set(archive.files)
                    for k,v in h.items():np.testing.assert_array_equal(archive[k],v)
            else:save_npz(data_,**h)
            publish(tag_,dict(spec=cfg,details=report_,file=sha(data_)))
        a_=read(tag_)
        assert a_['spec']==cfg and a_['file']==sha(data_)
        tasks[t]=sha(tag_)
        records_.extend(a_['details'])
        print(utc(),route,t,len(items),round(monotonic()-tic,2),flush=True)
    publish(f,dict(spec=cfg,tasks=tasks,report=table(f.with_suffix('.csv'),records_),
             seconds=monotonic()-tic,utc=utc()))


@lru_cache(70)
def old(route,t,kind):
    f=accounts(route);a=read(f)
    assert a['spec']==declaration(route)
    g=f.parent/(t+'.json');meta=read(g);q=g.with_suffix('.npz')
    assert a['tasks'][t]==sha(g)and meta['spec']==a['spec']and sha(q)==meta['file']
    with np.load(q,allow_pickle=False)as x:
        return {k[len(kind)+1:]:x[k]for k in x.files if k.startswith(kind+'_')}


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('study',choices=PATHS)
    p.add_argument('stage',choices=(*PARTS,'settle'))
    p.add_argument('kind',choices=INTERVENTIONS,nargs='?')
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.stage=='settle':settle(a.study)
    else:
        assert a.kind in INTERVENTIONS
        do(a.study,a.stage,a.kind,a.physical)
