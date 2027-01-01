"""Read contrast terms only in the original delivery. A null return contains no evidence of absence."""
from value_data import (OUT,SEED,SEEDS,TASKS,SPEC,SETUP,np,sha,Path,read,publish,table,
    monotonic,utc,ArgumentParser,digest,lru_cache,Counter,defaultdict,save_npz,training,vote,DAY)
from value_topicviews import (press,open_terms,DESK,CROWD,DIGITS,frequencies,stemming,PLAIN,subset,
       zeros,issued)
from value_lexfetch import retrieve as inventory,phase as acquired,address,STAGES,check_result
from value_lexprice import (ledger as ability,TRAINED,prepare as prior_data,observe as prior_read,VARS)
from value_actionloss import infer,measure,UNIT,EPSILON,evaluate,TRAIN,CLOSE,PHASES
from value_assimilate import state,posterior
from value_firmness import origin,PRIOR,PRIMARY
from value_purchases import plans as priced,DYNAMIC,act
from value_backcast import delivery,absent
from value_reachability import band,possible
from value_trials import freeze,mark as snapshot,pick,result,review_calibration,strict
from unittest.mock import patch
import value_topicviews,value_lexprice,value_lexfetch,value_actionloss
from value_liveissue import combine,ledger as recent,path as fresh,versions
from value_purchases import value as credibility
from value_lexbid import T0,T1,T2,ALL as POST
from value_topicviews import (clean_terms,open_terms,match,participants,USUAL,LEN,ALL as LATEST,
                     panel,tokenized,lexical)
from value_beats import book
from value_streamtext import MARK as INDEX,scope
from value_forumposts import connection
from value_seek import write,request,w,REVISION,LIMIT,SYSTEM
from value_recipe import verify
import value_liveissue,value_purchases,value_seek,value_recipe,value_streamtext
import re
from value_data import CACHE
from value_actionloss import partitions
from value_speechbank import BLOCK
from value_forumposts import FINAL
from value_entrant import informative
from scipy.sparse import csr_matrix
import value_forumposts
from value_underlay import (ROOT,LOCAL,marker as token_stamp,text_ok,catalogue,orders,counts)
from value_demands import roots as funded
from value_purchases import ENOUGH
from value_actionloss import REGULARIZATION,condition
import value_underlay,value_demands
from value_crosscue import (NOTES,WRITING,READY,ARM,FAKE,HITS,AUTO,FAKEAUTO,COLD,
    MODELS,GROUPS,ANSWER,FLOOR,WORDS,CAP,recipes,lessons,control as mechanical)
from value_livebid import TRIAL as INITIAL,RESEARCH,GRANDFATHER,BASE as AUTOSEARCH
from value_purchases import weights,post_value
from value_actionloss import MAXIMUM
from value_backcast import moved
import value_livebid,value_crosscue

AREA=ROOT/'cues'
MATCH='same_width'
RULES=(*GROUPS,MATCH)
MIN_MEAN=1.e-12
PHASES_=(TRAIN,*PHASES)
FIELDS=('votes','width','strength')


def filename(t,s):return AREA/s/(t+'.json')
def seal(s):return AREA/s/'complete.json'


@lru_cache(5)
def glossary(tag,s):
    if tag==DESK:names=press()['tokens']
    else:names=catalogue(s)[1]
    return {str(v):j for j,v in enumerate(names)}


def exact(col,lookup,atoms):
    idx=[lookup[a]for a in atoms if a in lookup]
    if not idx:return np.zeros(col.shape[0])
    return col[:,idx].sum(1).A1/len(atoms)


def readout(a,b):
    # Signed strength is bounded and insensitive to the total length in the large-count limit.
    gross=a+b
    v=(a-b)/(gross+1.)
    return np.where(gross>0.,v,0.)


def ordered(t):
    choices=recipes()[t]
    return np.array(sorted(map(int,choices)),int)


def screens(t,s):
    keys,_,_,d,_=combine(t,s);z=state(t,s)
    columns=ordered(t);work=recipes()[t]
    n=len(z['ix']);m=len(columns)
    force=np.zeros((n,m,len(RULES),2),float)
    width=np.zeros((m,len(RULES),2),int)
    direction=np.zeros((m,z['p'].shape[-1]))
    memo=lessons()[t];entries=[]
    for i,j in enumerate(columns):
        key=keys[j];service=key['channel'];r=memo[str(j)]
        assert r['service']==service and key['words']==r['words']
        direction[i,r['a']]=1.;direction[i,r['b']]=-1.
        names,obs,keep=counts(t,s,d,key,j)
        look=glossary(service,s)
        assert len(names)==len(look)
        assert np.all(d['at'][keep,j]<z['times'][keep])
        actions=dict(work[str(j)])
        size=[len(u)for u in actions[ARM]['groups']]if actions[ARM]['status']==ANSWER else [0,0]
        match=mechanical(r,AUTO,size)
        assert not match['groups']or list(map(len,match['groups']))==size
        actions[MATCH]=match
        for pos,k in enumerate(RULES):
            action=actions[k]
            for side,terms in enumerate(action['groups']):
                v=exact(obs,look,terms)
                assert np.all(v[~keep]==0.)
                force[:,i,pos,side]=v
                width[i,pos,side]=len(terms)
            a,b=force[:,i,pos].T
            entries.append(dict(task=t,request=int(j),service=service,policy=k,n=n,issued=int(keep.sum()),
               width=int(width[i,pos].sum()),status=action['status'],
               both=int(((a>0)&(b>0)).sum()),only_a=int(((a>0)&(b==0)).sum()),
               only_b=int(((b>0)&(a==0)).sum()),no_cue=int((keep&(a==0)&(b==0)).sum()),
               net=int((a!=b).sum())))
    return dict(columns=columns,votes=force,width=width,strength=readout(force[...,0],force[...,1]),
          direction=direction,bills=d['bill'][:,columns],ids=z['ids']),entries


def settings(s):
    return dict(code=sha(Path(__file__)),service=sha(fresh(s)),proof=sha(token_stamp(s)),
             inputs=sha(READY),seed=SEED,seeds=list(SEEDS),rules=list(RULES),
             dependencies=[sha(Path(m.__file__))for m in(value_crosscue,value_underlay)])


def build(s):
    base=seal(s);cfg=settings(s)
    if base.exists():assert read(base)['spec']==cfg;return
    t0=monotonic();li=[];links={}
    for t in TASKS:
        f=filename(t,s);p=f.with_suffix('.npz')
        if not f.exists():
            data,rows=screens(t,s)
            if p.exists():
                with np.load(p,allow_pickle=False)as b:
                    for k,a in data.items():np.testing.assert_array_equal(a,b[k])
            else:save_npz(p,**data)
            publish(f,dict(spec=cfg,hash=sha(p),rows=rows))
        a=read(f)
        assert a['spec']==cfg and a['hash']==sha(p)
        links[t]=sha(f);li.extend(a['rows'])
        print(utc(),s,t,len(a['rows']),round(monotonic()-t0,2),flush=True)
    publish(base,dict(spec=cfg,links=links,profile=table(base.with_suffix('.csv'),li),
                seconds=monotonic()-t0,utc=utc()))


@lru_cache(15)
def load(t,s):
    f=filename(t,s);p=f.with_suffix('.npz');x=read(seal(s))
    assert x['spec']==settings(s)and x['links'][t]==sha(f)and read(f)['hash']==sha(p)
    with np.load(p,allow_pickle=False)as q:return dict(q)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stages',choices=PHASES_,nargs='+')
    for s in p.parse_args().stages:build(s)
