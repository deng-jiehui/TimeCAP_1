"""One signed contrast per request, one public edition or a capped panel. Never search tomorrow's index."""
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

INDEX=AREA/'hits'
TRAINING=(TRAIN,*PHASES)
TOPIC=ISSUE
TRANSLATED=FIND
VERSIONS=(TOPIC,TRANSLATED)
MODES=('contrast','confirmation','opposite','attention','vote','timing','lexical_title')
DENOM=1000.
BREAK=1.


def dictionary(name,line):
    if name==PANEL:return sorted(set(lexical(tokenized(line)))&set(clean_terms(line)))
    return sorted({stemming(token)for token in clean_terms(line)})


def pair(r,stage):
    a,b=[set(dictionary(r['channel'],r[stage+'_'+k]))for k in SIDES]
    aa,bb=sorted(a-b),sorted(b-a)
    if not aa or not bb:return None
    return r['channel'],tuple(aa),tuple(bb)


@lru_cache(7)
def arms(t):
    catalog={};directions=[]
    for item in entries(t):
        row=dict(service=item['channel'],side=item['side'],way=item['style'],address=item['j'])
        for when in VERSIONS:
            k=pair(item,when)
            row[when]=catalog.setdefault(k,len(catalog))if k else -1
        directions.append(row)
    return directions,list(catalog)


def values(a,b,words,length):
    # The conjugate queries compete on the *same* articles. Avoid automatic wins for longer lists.
    left,right=words
    unit=1.+np.asarray(length,dtype=float)/DENOM
    more=np.log1p(np.asarray(a,dtype=float)*COUNT/len(left)/unit)
    less=np.log1p(np.asarray(b,dtype=float)*COUNT/len(right)/unit)
    return more-less,more,less,np.log1p(np.asarray(a)+np.asarray(b))


def empty(n):
    d=zeros(n)
    d['raw']=np.full((n,len(MODES)),np.nan)
    d['members']=np.full((n,USUAL),-1,np.int64)
    return d


def read_words(rows,k,which):
    ids=sorted(set(chain.from_iterable(lookup().get(x,())for x in k)))
    if not ids:return np.zeros(len(rows))
    return press()[which][rows,:][:,ids].sum(1).A1.astype(float)


@lru_cache(48)
def eligible(t,s,name):
    assert name.startswith(SERVICE)
    z=state(t,s);d=press()
    a=layout(t);ptr=[0];rows=[]
    for k,i in enumerate(z['ix']):
        ids=a[i];gap=z['times'][k]-d['time'][ids]
        ok=(gap>0)&(gap<=MAXIMUM_AGE)&(d['channel'][ids]==name[len(SERVICE):])
        ids=ids[ok];rows.extend(ids[np.argsort(-d['time'][ids],kind='stable')].tolist())
        ptr.append(len(rows))
    return np.asarray(ptr),np.asarray(rows,int)


def bulletin(t,s,name,u,v,z):
    d=press();q=empty(len(z['ix']))
    p,rows=eligible(t,s,name)
    q['available'][:]=np.diff(p)
    if not len(rows):return q
    a,b=[read_words(rows,k,PLAIN)for k in (u,v)]
    ok=(a+b)>0.
    idx=np.flatnonzero(ok)
    where=np.searchsorted(idx,p)
    i=np.flatnonzero(np.diff(where)>0)
    if not len(i):return q
    j=idx[where[i]];doc=rows[j]
    time=d['time'][doc];lag=z['times'][i]-time
    assert np.all(lag>0)and np.all(lag<=MAXIMUM_AGE)
    q['at'][i]=time;q['id'][i]=doc;q['latest'][i]=doc
    q['hit'][i]=True;q['bill'][i]=1;q['span'][i]=lag
    q['members'][i,0]=doc
    q['raw'][i,:4]=np.column_stack(values(a[j],b[j],(u,v),d['length'][doc]))
    q['raw'][i,5]=np.log1p(lag)
    x,y=[read_words(doc,k,HEADER_ONLY)for k in (u,v)]
    q['raw'][i,6]=values(x,y,(u,v),0.)[0]
    return q


def social(t,s,u,v,z,link):
    con,db,archive,memo=link;times=z['times']
    q=empty(len(times))
    words=' '.join(sorted(u+v))
    for i,cut in enumerate(times):
        name=(int(cut),words)
        if name not in memo:
            ids=match(con,db,int(cut),words,span=DAY,cap=USUAL)
            assert len(ids)<=USUAL
            memo[name]=ids
        ids=memo[name]
        l,r=scope(db,int(cut),DAY)
        q['available'][i]=r-l
        if not len(ids):continue
        seq=db['seq'][ids];last=db['at'][ids]
        assert np.all((last<cut)&(last>=cut-DAY))
        symbols=','.join('?'for _ in ids);hits=Counter()
        for text,at in archive.execute('select body,available from comments where seq in ('+symbols+')',seq.tolist()):
            assert cut-DAY<=at<cut
            hits.update(set(lexical(tokenized(text))))
        a,b=[sum(hits[tok]for tok in k)for k in (u,v)]
        assert a+b>=len(seq)
        vote=db['vote'][ids];span=cut-last[-1]
        q['hit'][i]=True;q['bill'][i]=len(ids);q['span'][i]=span;q['at'][i]=last[0]
        q['latest'][i]=ids[0];q['id'][i]=ids[-1];q['members'][i,:len(ids)]=ids
        q['raw'][i,:4]=values(a,b,(u,v),0.)
        q['raw'][i,4]=vote.sum()/(3.+np.sum(vote!=0))
        q['raw'][i,5]=np.log1p(span)
    return q

def evaluate_all(t,s,link):
    z=state(t,s);r,keys=arms(t)
    raw=[]
    for site,u,v in keys:
        if site==PANEL:x=social(t,s,u,v,z,link)
        else:x=bulletin(t,s,site,u,v,z)
        raw.append(x)
    d={k:np.stack([o[k]for o in raw],axis=1)if raw else a[:,None][:,:0] for k,a in empty(len(z['ix'])).items()}
    d['ids']=z['ids']
    validate(t,s,d)
    return d


def validate(t,s,d):
    z=state(t,s);ok=d['hit'];values_=d['raw']
    np.testing.assert_array_equal(z['ids'],d['ids'])
    assert np.all(d['at']<z['times'][:,None])
    assert np.array_equal(ok,d['bill']>0)
    assert np.array_equal((d['members']>=0).sum(2),d['bill'])
    assert np.array_equal(ok,np.isfinite(values_[:,:,0]))
    assert not np.isfinite(values_[~ok]).any()
    assert np.all(d['at'][ok]>0)
    np.testing.assert_allclose(values_[:,:,0],values_[:,:,1]-values_[:,:,2])


def target(s):return INDEX/s/'complete.json'


def file(t,s):return INDEX/s/(t+'.json')


@lru_cache(3)
def config(s):
    return dict(seed=SEED,seeds=list(SEEDS),program=sha(Path(__file__)),source=sha(records(s)),
       proposals=[sha(ticket(k))for k in VERSIONS],proof=sha(PROOF),published=sha(RELEASES),forum=sha(SOCIAL),
       code=[sha(Path(v.__file__))for v in (value_counterwords,value_specimens,value_topicviews)],
       periods=[MAXIMUM_AGE,DAY],maxposts=USUAL,fields=list(MODES))


def run(stages):
    with ExitStack()as stack:
        link=(*stack.enter_context(open_terms()),stack.enter_context(connection()),{})
        for s in stages:
            begin=monotonic();spec=config(s)
            f=target(s)
            if f.exists():
                assert read(f)['spec']==spec
                continue
            assert not (OUT/'frozen.json').exists()
            hashes={}
            for t in TASKS:
                path=file(t,s);q=path.with_suffix('.npz')
                if not path.exists():
                    tic=monotonic()
                    d=evaluate_all(t,s,link)
                    if not q.exists():save_npz(q,**d)
                    else:
                        with np.load(q,allow_pickle=False)as old:
                            for k,v in d.items():np.testing.assert_array_equal(old[k],v)
                    rows,keys=arms(t);n,actions=d['hit'].shape
                    publish(path,dict(spec=spec,sha=sha(q),keys=digest(keys),ledger=digest(rows),
                           n=n,actions=actions,utc=utc(),seconds=monotonic()-tic))
                receipt=read(path)
                assert receipt['spec']==spec and sha(q)==receipt['sha']
                hashes[t]=sha(path)
                print(utc(),s,t,receipt['n'],receipt['actions'],round(monotonic()-begin,1))
            publish(f,dict(spec=spec,hashes=hashes,utc=utc(),seconds=monotonic()-begin))


@lru_cache(21)
def receipts(t,s):
    path=file(t,s);q=path.with_suffix('.npz');ledger=read(target(s));log=read(path)
    assert sha(path)==ledger['hashes'][t]and config(s)==ledger['spec']==log['spec']
    assert sha(q)==log['sha']
    rows,keys=arms(t)
    assert digest(rows)==log['ledger']and digest(keys)==log['keys']
    with np.load(q,allow_pickle=False)as fd:d=dict(fd)
    validate(t,s,d)
    return rows,keys,d


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stages',nargs='+',choices=TRAINING);run(p.parse_args().stages)
