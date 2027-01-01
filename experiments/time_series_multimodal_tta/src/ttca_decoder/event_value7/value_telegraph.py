"""Constrain by a learned report address, then rank literal hits. No task-specific lookups or expansion."""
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

PAGE=SECOND/'delivered'
WIDE='outlet'
AGENDA='author'
LEADS=(WIDE,AGENDA)
UNION=(*GUIDES,*LEADS)
CONTROL='direct'
FILTER='narrow'
QUOTE='matched'
ATTEST=('score','age','words','matched','document','segment','rarity','via_title')
CAPTION='lead'
ORDER=(BODY,COVER,LENGTH,TITLE)


def listing(t):
    extra=[]
    first=phrases()[t]
    if not first:return []
    raw=next(iter(first.values()))[RAW]
    for opt,item in materials()[t]['codes'].items():
        for k in LEADS:
            r=raw if k==AGENDA else dict(words=[],query='',status=SYMBOL)
            extra.append(dict(task=t,topic=opt,role=-1,focus=-1,arm=k,source=opt,**r))
    return program(t)+extra


def enabled(request):return request['status']==SYMBOL


def identity(r):
    return r.get('source',CODES),tuple(sorted(set(r['words']))),enabled(r)


def remaining(old,fresh):
    seen={identity(h):k for k,h in enumerate(old)}
    count=len(old);work=[]
    keys=[]
    for h in fresh:
        item=identity(h)
        if item not in seen:
            seen[item]=count+len(work)
            work.append(h)
        keys.append(seen[item])
    return work,keys


def eligible(documents,issuer,db):
    if issuer==CODES:return documents
    channel,slash,publisher=issuer.partition('/')
    ok=db['channel'][documents]==channel
    if slash:ok=ok&(db['publisher'][documents]==publisher)
    return documents[ok]


def allocate_(n,m):
    out=allocate(n,m)
    out['via_title']=np.zeros((n,m),bool)
    return out


def rank(t,s,requests):
    z=state(t,s);db=book();source=articles()
    out=allocate_(len(z['ix']),len(requests))
    if not requests:return out
    columns,project=query_matrix(requests,db)
    length=np.array([len(set(r['words']))for r in requests])
    out['words'][:]=length
    job=defaultdict(list)
    for j,h in enumerate(requests):
        if enabled(h):job[h['source']].append(j)
    for ix,original in enumerate(z['ix']):
        documents=docrows(t,original)
        for authority,js in job.items():
            available=eligible(documents,authority,source)
            good,ids=active(available,db)
            if not len(ids):continue
            owner=db['owner'][ids]
            delta=z['times'][ix]-source['time'][owner]
            assert np.all((delta>0)&(delta<=MAX_AGE))
            freq=db['mat'][ids][:,columns].toarray().astype(float)
            q,n,r=scores(freq,project[:,js],db['length'][ids],delta)
            # A specific address permits a direct read of its published lead when the query terms miss.
            # Apply this same rule to automatic questions and the blank-content control.
            matches=q.argmax(0)
            for h,j in enumerate(js):
                i=matches[h]
                if q[i,h]<=0.:
                    if authority==CODES and length[j]:continue
                    i=delta.argmin()
                    out['via_title'][ix,j]=True
                out['segment'][ix,j]=ids[i]
                out['document'][ix,j]=owner[i]
                out['age'][ix,j]=delta[i]
                for k,f in [('score',q),('matched',n),('rarity',r)]:
                    out[k][ix,j]=f[i,h]
    return out


def guard(t,s,requests,d):
    z=state(t,s);info=articles();db=book()
    assert all(x.shape==(len(z['ix']),len(requests))for x in d.values())
    assert set(d)==set(ATTEST)
    j=d['document'];ok=(j>=0)
    np.testing.assert_array_equal(ok,d['segment']>=0)
    np.testing.assert_array_equal(ok,(d['matched']>0)|d['via_title'])
    np.testing.assert_array_equal(db['owner'][d['segment'][ok]],j[ok])
    assert (d['age'][ok]>0).all()and (d['matched']<=d['words']).all()
    assert not (d['via_title']&(d['matched']>0)).any()
    for i,k in enumerate(z['ix']):
        docs=j[i,ok[i]]
        assert set(docs)<=set(docrows(t,k))and np.all(info['time'][docs]<z['times'][i])
        np.testing.assert_array_equal(d['age'][i,ok[i]],z['times'][i]-info['time'][docs])
    for i,h in enumerate(requests):
        if not enabled(h):assert not ok[:,i].any();continue
        docs=j[ok[:,i],i]
        np.testing.assert_array_equal(docs,eligible(docs,h['source'],info))
        if h['source']==CODES and h['words']:assert not d['via_title'][:,i].any()


def reuse(t,s,requests):
    base,a=loaded(t,s)
    rows,ix=remaining(base,requests)
    b=rank(t,s,rows)
    x=a|dict(via_title=np.zeros_like(a['segment'],bool))
    d={k:np.column_stack([x[k],b[k]])[:,ix]for k in x}
    guard(t,s,requests,d)
    return d,len(requests)-len(rows)


def setting(s):
    return dict(code=sha(Path(__file__)),corpus=sha(INVENTORY),queries=sha(ORDERS),stage=s,k1=K1,
             b=B,decay=WINDOW,publication=sha(SIGN),seed=SEED,seeds=list(SEEDS),readout=READER,
             duplicate=sha(found(s)),scope=sha(Path(value_addresscue.__file__)))


def check(s):return PAGE/s/'complete.json'


def source_passages(d):return {(i,j)for i,row in enumerate(d['segment'])for j in row if j>=0}


def build(s):
    f=check(s);cfg=setting(s);tic=monotonic()
    if f.exists():assert read(f)['spec']==cfg;return
    tasks={};receipt=[];total=0
    for t in TASKS:
        tag=f.parent/(t+'.json');file=tag.with_suffix('.npz');requests=listing(t)
        if not tag.exists():
            d,shared=reuse(t,s,requests)
            if file.exists():
                with np.load(file,allow_pickle=False)as old:
                    for k in d:np.testing.assert_array_equal(old[k],d[k])
            else:save_npz(file,**d)
            publish(tag,dict(spec=cfg,requests=requests,reused=shared,hash=sha(file)))
        item=read(tag);assert item['hash']==sha(file)and item['spec']==cfg and item['requests']==requests
        with np.load(file,allow_pickle=False)as x:d=dict(x)
        guard(t,s,requests,d)
        _,a=loaded(t,s)
        fresh=len(source_passages(d)-source_passages(a));total+=fresh
        for j,q in enumerate(requests):
            receipt.append(dict(**q,n=len(d['segment']),hits=int((d['document'][:,j]>=0).sum()),
              by_address=int(d['via_title'][:,j].sum()),literal=int((d['matched'][:,j]>0.).sum())))
        print(utc(),s,t,len(requests),item['reused'],fresh,total,round(monotonic()-tic,1),flush=True)
        tasks[t]=sha(tag)
    publish(f,dict(spec=cfg,tasks=tasks,new_positions=total,stats=table(f.with_suffix('.csv'),receipt),
         utc=utc(),seconds=monotonic()-tic))


@lru_cache(21)
def fetch(t,s):
    f=check(s);h=read(f);tag=f.parent/(t+'.json');a=read(tag);file=tag.with_suffix('.npz')
    assert h['spec']==setting(s)and h['tasks'][t]==sha(tag)and a['hash']==sha(file)
    with np.load(file,allow_pickle=False)as raw:d=dict(raw)
    guard(t,s,a['requests'],d)
    return a['requests'],d


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',nargs='+',choices=PARTS)
    for s in p.parse_args().stage:build(s)
