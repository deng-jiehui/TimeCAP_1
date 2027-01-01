"""Recoverable search receipts for a language-by-ranking factorial. Reuse the old queries in place."""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
      training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from value_entrant import informative,STAMP
from value_assimilate import history,state,previous,controls,posterior,normal,residual
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_check import metrics
from value_last import receipt as records
from value_backcast import absent,delivery,moved
from value_repoll import benchmark
from value_actionloss import (TRAIN,PHASES,CLOSE,UNIT,MAXIMUM,EPSILON,training_log,mark as payoff,infer,evaluate)
from value_partition import (load as terms,mark as inventory,inventory as sources,brief)
from value_purchasestudy import TRIAL as OLDER
from value_stipulate import TRIAL as AUTOMATIC
from value_skills import logits
from scipy.special import softmax
from itertools import product,chain
import value_assimilate,value_trials,value_last,value_partition,value_repoll,value_backcast
from value_actionloss import apply as current,returns,measure
from value_topicviews import (CROWD,DESK,DIGITS,PLAIN,HEADER_ONLY,FIND,ISSUE,ALL,
     mark as searched,load as topics,press,open_terms,USUAL)
from value_purchases import (KERNEL,ENOUGH,EQUALIZATION,weights,paired,post_value,
    plans as priced,act,schedule as policy,historical_age,AUTO,DYNAMIC,RAW,WRITTEN,COLD,FREE)
from value_releaseunit import share
from value_firmness import origin,PRIMARY,PRIOR
from value_offerdesk import best,match
from value_invoice import TRIAL as BILL
import value_actionloss,value_purchases,value_topicviews,value_releaseunit,value_invoice
from value_gatesample import TRIAL as COMPRESSED
from value_reachability import read_ as bound,seal as limits
from value_paidgate import AGENT as ISSUED,ENDOGENOUS,prospective,mask
from value_purchases import BETTER,POST,SEPARATE
import value_gatesample,value_paidgate,value_reachability
from value_specimens import experiences,PANEL,pairs as matched_pairs
from value_briefing import good,language,rewrite,ticket
from value_beats import book,reword
from value_topicviews import (clean_terms,send,zeros,FIELDS,LEN,issued,participants,observed)
from value_seek import write,request,w,REVISION,SYSTEM,LIMIT
from value_recipe import verify
from value_voices import token_score
from value_streamtext import MARK as STREAM
from value_speechbank import SIGN as ARCHIVE
from value_editor import context as description
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfTransformer
from datetime import datetime,timezone
import value_specimens,value_briefing,value_beats,value_seek,value_recipe
import json,re,os
from value_linguist import (ZONE,INVENTORY,T0,T1,T2,WRITERS,WORDS,CONCEPT,BASE,PRF,LLM,
                     METHODS,SOURCES,ingredients,archive_counts,offers,neighbors)
import value_linguist
from value_authorship import DRAFTS,FIRST,SECOND,ASK,load as authored,manifest
from value_topicviews import subset,stemming,frequencies
import value_authorship

INDEX=ZONE/'views'
METHODS_=(*METHODS,'select')
STAGES=(TRAIN,*PHASES)
SELECT='select'
BOTH='rewrite_choice'
PEOPLE='latest'
BASELINE='incumbent'
NEW='new'
BLIND='hidden'
SLICES=16


def phase(s):return INDEX/s/'complete.json'


def taskfile(t,s):return INDEX/s/(t+'.json')


def address(q):
    return q['channel'],tuple(q['words']),q['side']


def structure(t,legacy):
    order={address(q):int(q['index'])for q in legacy}
    assert len(order)==len(legacy) and list(order.values())==list(range(len(legacy)))
    records=[];tags=[]
    for x in authored(t):
        one={v:[]for v in WRITERS}
        for v in WRITERS:
            if x['fixed']:
                one[v]=[x['raw'],x['expanded'],x['expanded']]
            else:
                for method in METHODS:
                    y=x['candidates'][v][method]
                    if y['status']!=ASK:
                        one[v].append(-1)
                        continue
                    key=x['service'],tuple(y['terms']),PLAIN
                    one[v].append(order.setdefault(key,len(order)))
        assert one[T1][0]==x['raw']and one[T1][2]==x['expanded']
        records.append(one)
        tags.append((x['side'],x['entry'],x['service']))
    return list(order),records,tags


def config(s):
    return dict(software=sha(Path(__file__)),labels=sha(DRAFTS),past=sha(searched(s)),stage=s,
        seed=SEED,seeds=list(SEEDS),service=[sha(Path(m.__file__))for m in
              (value_topicviews,value_authorship,value_actionloss)],hours=LEN//3600,cap=USUAL)


def parent(t,s):
    z=state(t,s);times=digest(z['times'].tolist())
    ptr,loc=subset(t,s)
    # Same clocks plus the exact same ordered publication IDs permit receipt reuse across tasks.
    return times,digest([ptr.tolist(),loc.tolist()])


def fingerprint(u,group):
    kind,words,view=u
    return digest([kind,list(words),view,group[0],group[1]if kind==DESK else ''])


def from_cache(ledger,db,idx,t,s,u,group):
    key=fingerprint(u,group)
    if key in ledger:return ledger[key],False
    receipt=send(t,s,u,state(t,s)['times'],db,idx)
    ledger[key]=receipt
    return receipt,True


def check_result(v,z):
    yes=v['hit']
    assert np.array_equal(yes,v['at']>0)
    assert np.all(v['at'][yes]<z['times'][yes])
    assert np.all(v['bill'][~yes]==0)and np.all(v['bill'][yes]>0)
    assert not np.isfinite(v['raw'][~yes]).any()
    assert np.isfinite(v['raw'][yes,0]).all()


def recover(t,s,db,idx,ledger):
    start=monotonic();cfg=config(s);f=taskfile(t,s)
    _,legacy,old=topics(t,s);z=state(t,s)
    addresses,rows,labels=structure(t,legacy)
    prior=len(legacy)
    group=parent(t,s)
    for j,u in enumerate(addresses[:prior]):
        key=fingerprint(u,group)
        ledger.setdefault(key,{k:old[k][:,j]for k in zeros(1)})
    new=addresses[prior:]
    parts=[];metadata=[];paid=0
    for begin in range(0,len(new),SLICES):
        g=f.parent/t/(str(begin)+'.json');blob=g.with_suffix('.npz')
        chunk=new[begin:begin+SLICES]
        if not g.exists():
            parsed=[];fee=0
            for u in chunk:
                v,unpaid=from_cache(ledger,db,idx,t,s,u,group)
                check_result(v,z);parsed.append(v);fee+=int(unpaid)
            x={k:np.stack([v[k]for v in parsed],axis=1)for k in parsed[0]}
            if blob.exists():
                with np.load(blob,allow_pickle=False)as prev:
                    for k,v in x.items():np.testing.assert_array_equal(v,prev[k])
            else:save_npz(blob,**x)
            publish(g,dict(spec=cfg,group=list(group),slice=digest(chunk),made=fee,hash=sha(blob)))
        b=read(g)
        assert b['spec']==cfg and b['group']==list(group)and b['slice']==digest(chunk)and b['hash']==sha(blob)
        with np.load(blob,allow_pickle=False)as data_:x=dict(data_)
        for j,u in enumerate(chunk):
            v={k:a[:,j]for k,a in x.items()}
            check_result(v,z)
            ledger[fingerprint(u,group)]=v
            metadata.append(dict(index=prior+begin+j,channel=u[0],words=list(u[1]),side=u[2],
                            hits=int(v['hit'].sum()),units=int(v['bill'].sum()),covered=int(np.sum(v['available']>0))))
        parts.append(sha(g));paid+=b['made']
        print(utc(),s,t,begin+len(chunk),'/',len(new),round(monotonic()-start,2),flush=True)
    if not f.exists():
        publish(f,dict(spec=cfg,parts=parts,additional=metadata,original=prior,rows=rows,targets=labels,
                requested=paid,utc=utc(),seconds=monotonic()-start))
    d=read(f)
    assert d['parts']==parts and d['spec']==cfg and d['rows']==rows and d['additional']==metadata
    assert d['original']==prior and d['requested']==paid
    return paid


def build(s):
    cfg=config(s);note=phase(s);tic=monotonic()
    if note.exists():assert read(note)['spec']==cfg;return
    total=0;ledger={}
    with open_terms()as (db,idx):
        for t in TASKS:total+=recover(t,s,db,idx,ledger)
    publish(note,dict(spec=cfg,tasks={t:sha(taskfile(t,s))for t in TASKS},
                new_requests=total,utc=utc(),seconds=monotonic()-tic))
    print(utc(),s,'unique additional requests',total,round(monotonic()-tic,2),flush=True)


@lru_cache(21)
def retrieve(t,s):
    note=read(phase(s));f=taskfile(t,s)
    assert note['spec']==config(s)and note['tasks'][t]==sha(f)
    d=read(f);_,keys,old=topics(t,s)
    all_=keys+d['additional']
    pieces=[old]
    for i,tag in enumerate(d['parts']):
        q=f.parent/t/(str(i*SLICES)+'.json');data_=q.with_suffix('.npz')
        assert sha(q)==tag and read(q)['hash']==sha(data_)
        with np.load(data_,allow_pickle=False)as src:pieces.append(dict(src))
    x={k:np.concatenate([v[k]for v in pieces],axis=1)for k in zeros(1)}
    assert x['hit'].shape==(len(old['ix']),len(all_))
    grid={v:np.array([r[v]for r in d['rows']],int).reshape(-1,len(METHODS))for v in WRITERS}
    return all_,grid,d['targets'],x,d['original']


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stages',choices=STAGES,nargs='+')
    for s in p.parse_args().stages:build(s)
