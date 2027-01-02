"""Admissions and a fitted lexical baseline for requesting language about an event. No calibration labels."""
from value_clippingask import (OUT,CACHE,Path,SEED,SEEDS,SETUP,TASKS,np,read,sha,publish,
    table,utc,monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,DAY,HOUR,SPEC,
    write_file,eligible,prior,combine,pay,MAXIMUM,ENOUGH,TOL,CLOSE,TRAIN,RIDGE,MIN,select,
    LOW,FIRST,SECOND,THIRD,STAGES,locate,partition,timeline,price,amounts,evaluate_actions,
    deliver,TOP,correct,MEAN,ADDED,mark,result,pick,absent,strict,posterior,control,fisher,
    choose,forecast,SEAL,new_prior,train,weights,PAID,HIDDEN,MOVED,plan,SYSTEM,parse,
    REPEAT,BOTH,NO_TOPIC,NO_WORD,NEITHER,prepare,write,jobs_path,done_path,REVISION,LIMIT,clean)
from value_wordwire import LABEL,HOME,TOKEN,BLOCK,INVENTORY,side
import value_wordwire,value_pairbrief,value_casequestions,value_contrastbase,value_countertopic,re
from value_clippingask import (ROOT,BACKEND,BASE,WORD,DRAFT,NEWS,ANGLES,SUGGEST,TERMS,header,subject,names,
    initial,cfg,run,subjects,query_jobs,prompt,drafts,options)
from value_airedwords import (PUBLISHED,TALK,RULES,CHANNELS,readback,checked,csr_matrix,LENGTH)
from value_assimilate import normal
from value_topicunion import PRIMARY,PRIOR
from value_actionloss import condition
import value_clippingask,value_airedwords,value_assimilate,value_actionloss

from value_data import data
from value_assimilate import normal
from value_actionloss import REGULARIZATION
from value_speechbank import TIME_WORDS
from scipy.sparse import csc_matrix
from scipy.special import ndtri
import value_speechbank

REFERENCE='indexed'
NAMES=('KGO',)
PROVIDERS=INVENTORY+NAMES
MAX_TERMS=6
SLAB=256
SUPPORT=8
FREQUENT=256
UNIT=10000
REGULAR=8
STOP=BLOCK|set('http amp www issues issued continued UTC pm am today tomorrow yesterday next day time here via updated update report date'.lower().split())
PATH=ROOT/'starting'
DEPOT=BACKEND/'starting'
READY=PATH/'complete.json'


def settings():
    return dict(owner=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),start=sha(SEAL),
        deliveries={k:sha(side(k))for k in PROVIDERS},cold=sha(DRAFT),reference=REFERENCE,
        sources=[sha(Path(v.__file__))for v in (value_airedwords,value_wordwire,value_assimilate,
             value_actionloss,value_speechbank,value_clippingask,value_contrastbase)])


@lru_cache(8)
def catalog(k,rule):
    m=readback(k)if k in INVENTORY else checked(k)
    whence=m['uid']if k==PUBLISHED else m['clock']
    if k==PUBLISHED:
        names=tuple(sorted(np.unique(m['provider'])))
        rows=np.arange(len(whence));source=m['provider']
    else:
        names=(k,);source=None
        rows=np.flatnonzero(m['rule']==rule)if k not in INVENTORY else np.arange(len(whence))
    lookup={a:{}for a in names}
    for j in rows:
        provider=source[j]if source is not None else k
        assert whence[j]not in lookup[provider]
        lookup[provider][whence[j]]=int(j)
    volume=m['body'].sum(axis=1).A1
    return lookup,volume


def shelf(k):return readback(k)if k in INVENTORY else checked(k)


def desk(z,rule=REFERENCE,sources=PROVIDERS):
    entries=[]
    for k in sources:
        m=shelf(k)
        lookup,volume=catalog(k,rule if k not in INVENTORY else REFERENCE)
        for provider,index in lookup.items():
            handles=z['ids']if k==PUBLISHED else z['times']
            indices=np.array([index.get(v,-1) for v in handles],int)
            off=indices.clip(min=0)
            present=(indices>=0)&(m['count'][off]>0)&(volume[off]>0)
            assert np.all(m['clock'][off[present]]==z['times'][present])
            assert np.all(m['latest'][off[present]]<z['times'][present])
            entries.append(dict(provider=str(provider),kind=k,rows=off,visible=present,
                size=np.where(present,volume[off],0),documents=np.where(present,m['count'][off],0),
                at=np.where(present,m['latest'][off],0)))
    return entries


def counts(r,words,component='body'):
    # Exactly the requested posting lists. Missing words have zero counts at covered times.
    m=shelf(r['kind'])
    if component not in m:return np.zeros((len(r['rows']),len(words)),int)
    locations=np.asarray([m['col'].get(k,-1)for k in words],int)
    if not len(words):return np.zeros((len(r['rows']),0),int)
    val=m[component][:,locations.clip(min=0)][r['rows']].toarray()
    val[:,locations<0]=0
    val[~r['visible']]=0
    return val


def measure(values,exposures):
    assert np.all(values>=0)and np.all(exposures>=0)
    return np.where(exposures>0,np.log1p(values*float(UNIT)/np.maximum(exposures,1)),np.nan)


def observed(records,proposals,component='body'):
    words=list(dict.fromkeys(w for terms in proposals for w in terms))
    lookup={w:j for j,w in enumerate(words)}
    coefficients=np.zeros((len(words),len(proposals)),int)
    for i,terms in enumerate(proposals):
        assert len(set(terms))==len(terms)
        if terms:coefficients[[lookup[w]for w in terms],i]=1
    cols=[];sizes=[];docs=[];at=[]
    for r in records:
        cols.append(counts(r,words,component)@coefficients)
        sizes.append(r['size']);docs.append(r['documents']);at.append(r['at'])
    x=np.stack(cols,axis=-1)
    vol=np.column_stack(sizes)
    return dict(raw=x,reading=measure(x,vol[:,None,:]),volume=vol,
           documents=np.column_stack(docs),at=np.column_stack(at),words=words)


def menu(records,i):
    out=set()
    for r in records:
        rows=np.unique(r['rows'][i[r['visible'][i]]])
        if len(rows)<SUPPORT:continue
        m=shelf(r['kind'])
        n=m['body'][rows].getnnz(axis=0)
        entries=[int(j)for j in np.flatnonzero(n>=SUPPORT)if
            str(m['tokens'][j]).isalpha()and len(m['tokens'][j])>=3 and m['tokens'][j]not in STOP]
        top=sorted(entries,key=lambda j:(-n[j],str(m['tokens'][j])))[:FREQUENT]
        out.update(str(w)for w in m['tokens'][top])
    return sorted(out)


def contrast(z,a,b):
    q=z['p'].mean(0)
    return ((z['y']==a)*1.-(z['y']==b))-(q[:,a]-q[:,b])


def standard(x,rows):
    # Residualize each measurement against the current prior on the earlier dates alone.
    n,m=x.shape
    x=x.copy()
    present=np.isfinite(x)
    mean=np.nansum(x,axis=0)/np.maximum(present.sum(0),1)
    delta=np.where(present,x-mean,0.)
    norm=np.sqrt(np.sum(delta**2,axis=0))
    delta*=np.sqrt(n)/np.maximum(norm,1.)
    return np.where(present.sum(0)<SUPPORT,0.,control(rows,rows[:0],delta,present))


def summary(x,labels):
    d=np.linalg.norm(x,axis=0)
    return labels@x/np.sqrt(REGULAR+d*d)


def signals(records,z,idx):
    terms=menu(records,idx)
    assert len(terms)>=MAX_TERMS
    p=z['p'].mean(0)[idx];d=np.zeros((len(idx),len(terms)))
    hits=np.zeros_like(d,bool)
    for r in records:
        take=np.unique(r['rows'][idx[r['visible'][idx]]])
        if len(take)<SUPPORT:continue
        v=counts(r,terms)[idx]
        x=measure(v,r['size'][idx,None]);hits|=v>0
        y=standard(x,p)
        # A different unit scale at each publisher cannot by itself make the topic look more useful.
        d+=y
    return dict(terms=np.array(terms,str),idx=idx,features=d,hits=hits)


def strength(d,z,r):
    a,b=r['a'],r['b'];y=contrast(z,a,b)[d['idx']]
    x=d['features'];mid=len(x)//2
    raw=summary(x,y)
    first=summary(x[:mid],y[:mid]);second=summary(x[mid:],y[mid:])
    return raw-abs(first-second)/2


def candidates(scores,terms,avoid=()):
    return [int(j)for j in np.lexsort((terms,-scores))if terms[j]not in avoid]


def shortlist(d,z,r,num=MAX_TERMS):
    score=strength(d,z,r)
    order=candidates(score,d['terms'])
    lo=int(r['aim'])*num
    return [str(d['terms'][j])for j in order[lo:lo+num]]


def expand(d,z,r,topic,budget,explain=False):
    # Expand exact content words by their observed conditional co-occurrence with other language.
    # Missing roots revert to statistical ranking and are disclosed to the proposer.
    assert 0<budget<=MAX_TERMS
    terms=d['terms'];x=d['features'];h=d['hits']
    roots=tuple(dict.fromkeys(w for w in TOKEN.findall(topic.lower())if w not in STOP))
    ix=np.flatnonzero(np.isin(terms,roots))
    score=strength(d,z,r)
    if len(ix):
        counts=h[:,ix].mean(1);delta=counts-counts.mean()
        aff=summary(x,delta/np.sqrt(np.mean(delta**2)+1./len(delta)))
        result=candidates(aff+score,terms)
        lead=candidates(np.where(np.isin(terms,roots),score,-np.inf),terms)
        best=[w for w in lead[:min(budget,len(ix))]]
        order=(best+[j for j in result if j not in best])[:budget]
        answer=[str(terms[j])for j in order]
    else:answer=shortlist(d,z,r)[:budget]
    if explain:return dict(terms=answer,matched=terms[ix].tolist(),fallback=not len(ix))
    return answer


def file(t):return PATH/(t+'.json'),DEPOT/(t+'.npz')


def prepare_terms():
    tic=monotonic();cfg_=settings();files={}
    if not READY.exists():
        for t in TASKS:
            if t not in eligible():continue
            f,p=file(t)
            if not f.exists():
                z=train(t);a,b,c,e=partition(z)
                d=signals(desk(z),z,a);write_file(p,d)
                publish(f,dict(spec=cfg_,hash=sha(p),start=int(min(z['times'][b])),
                        latest=int(max(z['end'][a])),n=len(d['terms'])))
            j=read(f)
            assert j['spec']==cfg_ and j['latest']<j['start']and j['hash']==sha(p)
            files[t]=sha(f)
            print(utc(),t,j['n'],round(monotonic()-tic,2),flush=True)
        publish(READY,dict(spec=cfg_,files=files,seconds=monotonic()-tic,utc=utc()))
    assert read(READY)['spec']==cfg_


@lru_cache(7)
def dictionary(t):
    f,p=file(t);r=read(READY);d=read(f)
    assert r['spec']==settings()and r['files'][t]==sha(f)and d['hash']==sha(p)
    with np.load(p,allow_pickle=False)as u:return dict(u)


if __name__=='__main__':
    ArgumentParser(description=__doc__).parse_args()
    prepare_terms()
