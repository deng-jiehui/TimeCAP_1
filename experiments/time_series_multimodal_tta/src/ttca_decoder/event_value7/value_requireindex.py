"""A topic still needs a lexical witness, and the chosen subject must occur in that very record."""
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
from value_demands import (BASE,HINTS,SUGGESTIONS,CASES,RANK,PERM,BLIND,COUNTS,RARE,COMMON,RESIDUAL,
    POLICIES,LEARNED,ACCEPT,bindings,hints)
from value_liveissue import update as active
from value_lexfetch import check_result,parent as billing
import value_demands,value_actionloss,value_assimilate

DIRECTORY=BASE/'index'
BATCH=12


def index(s):return DIRECTORY/s/'complete.json'
def file(t,s):return DIRECTORY/s/(t+'.json')


def router(keys,requests):
    # An added term is a constraint on an existing topic, not an alteration of the reader's words.
    # For a forum OR-list, requiring an original term reduces the search to that one term.
    original={};mask={};q=[]
    for j,a in enumerate(keys):
        if a['side']!=PLAIN or len(a['words'])!=1:continue
        if a['channel']==CROWD:original[a['words'][0]]=j
    route={m:np.full(len(keys),-1,int)for m in POLICIES}
    for number,r in requests.items():
        i=int(number);a=keys[i]
        assert a['channel']in (CROWD,DESK)and a['side']==PLAIN
        for name,action in r.items():
            if action['status']!=ACCEPT:continue
            anchor=action['anchor'];words=a['words'];term=tuple(words)
            if a['channel']==CROWD and anchor in words:
                if anchor in original:route[name][i]=original[anchor];continue
                term=(anchor,)
            if a['channel']==DESK and {stemming(w)for w in words}=={stemming(anchor)}:
                route[name][i]=i;continue
            sig=(a['channel'],term,anchor)
            if sig not in mask:
                j=mask[sig]=len(keys)+len(q)
                q.append(dict(index=j,channel=a['channel'],words=list(term),
                              side=PLAIN,anchor=anchor,original=i))
            route[name][i]=mask[sig]
    return q,route


def documents(t,s,stamp):
    d=press();ptr,rows=subset(t,s)
    groups=[rows[i:j]for i,j in zip(ptr[:-1],ptr[1:])]
    end,available,_=active(d,groups,stamp)
    return end,available


def article(t,s,row,clock,index,former,words):
    ptr,all_=index;anchor=stemming(row['anchor'])
    if anchor not in words:words[anchor]=frequencies(all_,(anchor,),PLAIN)[:,0]>0
    has=words[anchor];chosen=row['original'];ref=former['id'][:,chosen]
    out={k:former[k][:,chosen].copy()for k in zeros(1)}
    counts=np.zeros(len(ref),int);redraw=[];items=[]
    for i in range(len(ref)):
        a,b=int(ptr[i]),int(ptr[i+1])
        rows=all_[a:b][has[a:b]];counts[i]=len(rows)
        if ref[i]<0 or ref[i]in rows:continue
        redraw.append(i);items.append(rows)
    if redraw:
        left=np.cumsum([0]+list(map(len,items)))
        local=np.concatenate(items)
        dates=dict(times=clock[redraw],ix=np.array(redraw))
        with patch.multiple(value_topicviews,subset=lambda a,b:(left,local),state=lambda a,b:dates):
            replacement=issued(t,s,row['words'],PLAIN)
        for k,v in replacement.items():out[k][redraw]=v
    out['available']=counts
    # Removing records cannot turn a miss into an apparent hit, or admit a later publication.
    yes=out['hit']
    assert not np.any(yes&~former['hit'][:,chosen])
    if yes.any():assert (frequencies(out['id'][yes],(anchor,),PLAIN)>0).all()
    return out


def postings(c,q,cut,word,terms,cap=USUAL):
    left,right=scope(q,cut,LEN)
    if left==right:return np.zeros(0,int)
    names=sorted(set(lexical(tokenized(' '.join(terms)))))
    assert lexical(tokenized(word))==[word]and re.fullmatch('[a-z][a-z0-9]+',word)
    if not names:return np.zeros(0,int)
    query='"'+word+'"'
    if word not in names:query+=' AND ('+' OR '.join('"'+s+'"' for s in names)+')'
    sql='SELECT rowid FROM terms WHERE terms MATCH ? AND rowid>? AND rowid<=? ORDER BY rowid DESC LIMIT ?'
    ix=np.fromiter((v[0]-1 for v in c.execute(sql,(query,left,right,cap))),int)
    assert (np.diff(ix)<0).all()and len(ix)<=cap
    assert (q['at'][ix]<cut).all()and (q['at'][ix]>=cut-LEN).all()
    return ix


def forum(c,q,row,clock):
    out=zeros(len(clock))
    for i,cut in enumerate(clock):
        a,b=scope(q,int(cut),LEN);out['available'][i]=b-a
        x=postings(c,q,int(cut),row['anchor'],tuple(row['words']))
        if not len(x):continue
        at=q['at'][x];v=q['vote'][x]
        out['at'][i]=at[0];out['hit'][i]=True
        out['id'][i]=x[-1];out['latest'][i]=x[0];out['bill'][i]=len(x)
        out['raw'][i]=panel(at,v,cut)
        out['span'][i]=cut-at[-1]
    return out


def settings(s):
    return dict(phase=s,algorithm=sha(Path(__file__)),earlier=sha(fresh(s)),prompts=sha(CASES),batch=BATCH,
        seed=SEED,seeds=list(SEEDS),source=[sha(Path(m.__file__))for m in (value_topicviews,value_lexprice,
         value_lexfetch,value_liveissue,value_demands,value_streamtext)])


def compute(t,s,work,c,q,cache):
    tic=monotonic();f=file(t,s);cfg=settings(s)
    z=state(t,s);clock=z['times']
    keys,_,_,d,_=combine(t,s)
    requests,route=router(keys,work)
    reference=billing(t,s);parts=[];paid=0
    doc=documents(t,s,clock);terms={}
    for start in range(0,len(requests),BATCH):
        g=f.parent/t/(str(start)+'.json');p=g.with_suffix('.npz')
        group=requests[start:start+BATCH]
        signatures=[digest([reference if a['channel']==DESK else reference[0],a['channel'],
                    a['words'],a['anchor']])for a in group]
        if not g.exists():
            views=[];cost=0
            for name,r in zip(signatures,group):
                if name not in cache:
                    fun=article(t,s,r,clock,doc,d,terms)if r['channel']==DESK else forum(c,q,r,clock)
                    check_result(fun,z);cache[name]=fun;cost+=1
                views.append(cache[name])
            save={k:np.stack([a[k]for a in views],axis=1)for k in views[0]}
            if not p.exists():save_npz(p,**save)
            else:
                with np.load(p,allow_pickle=False)as prev:
                    for k,v in save.items():np.testing.assert_array_equal(v,prev[k])
            publish(g,dict(spec=cfg,sha=sha(p),keys=signatures,paid=cost))
        check=read(g)
        assert check['spec']==cfg and check['sha']==sha(p)and check['keys']==signatures
        with np.load(p,allow_pickle=False)as prev:
            items=dict(prev)
            for j,name in enumerate(signatures):
                part={k:v[:,j]for k,v in items.items()}
                check_result(part,z)
                cache[name]=part
        parts.append(sha(g));paid+=check['paid']
        print(utc(),s,t,start+len(group),len(requests),round(monotonic()-tic,2),flush=True)
    data=dict(spec=cfg,parts=parts,new=requests,bindings={m:a.tolist()for m,a in route.items()},unique=paid)
    if f.exists():assert read(f)==data
    else:publish(f,data)
    return paid


def build(s):
    start=monotonic();cfg=settings(s);f=index(s)
    if f.exists():assert read(f)['spec']==cfg;return
    work=bindings();cache={}
    with open_terms()as(c,q):
        total=sum(compute(t,s,work[t],c,q,cache)for t in TASKS)
    publish(f,dict(spec=cfg,files={t:sha(file(t,s))for t in TASKS},total=total,utc=utc(),seconds=monotonic()-start))
    print(utc(),s,total,'new search columns',round(monotonic()-start,2),flush=True)


@lru_cache(21)
def load(t,s):
    f=file(t,s);a=read(index(s));b=read(f)
    assert a['spec']==b['spec']==settings(s)and a['files'][t]==sha(f)
    old,grid,tags,initial,_=combine(t,s)
    route={k:np.asarray(v,int)for k,v in b['bindings'].items()}
    data=[initial];keys=old+b['new']
    for i,tag in enumerate(b['parts']):
        g=f.parent/t/(str(i*BATCH)+'.json');p=g.with_suffix('.npz')
        assert sha(g)==tag and read(g)['sha']==sha(p)
        with np.load(p,allow_pickle=False)as src:data.append(dict(src))
    view={k:np.concatenate([g[k]for g in data],axis=1)for k in zeros(1)}
    assert len(keys)==view['hit'].shape[1]
    return keys,route,tags,view,len(old)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=STAGES)
    build(p.parse_args().stage)
