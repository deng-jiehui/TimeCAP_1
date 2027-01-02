"""Show the proposer cases with similar outlooks and different outcomes, from settled history only."""
from value_linebook import (np,OUT,CACHE,TASKS,SEED,SEEDS,SETUP,Path,sha,read,publish,digest,data,table,
    monotonic,utc,lru_cache,Counter,defaultdict,ArgumentParser,DAY,SPEC,write_file,TRAIN,CLOSE,
    SEAL,eligible,MEAN,mark,result,pick,PRIMARY,PRIOR,rows,bank,slice_,FULL,SAME,DEFAULT,BROAD,
    REDACT,choose,forecast,normal,VAULT,HOME,CONTROL,VERSION,select,partition,dates,MAXIMUM,MIN,
    TICK,TOP,ALWAYS,PRICES,learned,tariff,agenda,INTAKE,FILE,SIGN,SUBJECT,library,source,items,
    WIRE,TOKEN,records,INVENTORY,signature,split,paragraphs,edition,materials,storage,vi,canonical,META,DB,
    datetime,timezone,re,json,gzip,sqlite3,TITLE,RELEASE,FILES,PROOF,LOCATION,TIMES,MAXAGE,
    slots,index,support,text,relevant,meta,vectors)
from value_clippingask import (ANGLES,plan,options,SYSTEM,REVISION,LIMIT,prepare,write,jobs_path,
    done_path,PAID,HIDDEN,MOVED)
from value_claimparse import (recovered,AUGMENTED,COLD,EXPAND,STATISTICAL,SEMANTIC)
from value_claimedit import panel as receipt
from value_clippingseed import accept_topic
from value_casebook import CONTRACT,frequency
from value_incrementask import request
from value_index import query
from value_inquiry import fetch
import value_linebook,value_claimparse,value_claimedit,value_casebook,value_countertopic

PAIR=RELEASE/'examples.json'
CARRIED=(COLD,SEMANTIC,EXPAND,STATISTICAL)
FOLDS=('A','B')
WIDTH=48
LIMITATION=240


def vocabulary(r):
    # Old drafts have precedence over expansion or automatic vocabulary. This choice is common
    # to shown, hidden and reversed results. None of these passages is a current observation.
    words=[]
    for key in CARRIED:
        v=r['past'][key]['pair']
        for side in v:
            for w in side:
                if w not in words:words.append(w)
    return words


def lines(t,idx,wanted):
    h=index()
    p,j=support(t,TRAIN)
    memo={};graph=[]
    for i in idx:
        for b in j[p[i]:p[i+1]]:
            k=int(h['key'][b])
            if k not in memo:
                v=text(b)
                words=tuple(sorted(set(TOKEN.findall(v.lower()))&wanted))
                memo[k]=words
            val=memo[k]
            if val:
                d=int(h['owner'][b])
                graph.append((int(i),int(b),d,k,val))
    return graph


def citations(t,idx,words,span):
    # Each day casts at most one coverage vote for the same exact text and for each term.
    counts=defaultdict(set);textcount=defaultdict(set)
    for i,j,d,k,w in span:
        textcount[k].add(i)
        for v in w:counts[v].add(i)
    labels=index()['service'];z=rows(t,TRAIN)
    w={v:np.log((1+len(idx))/(1+len(counts[v])))/(1+words.index(v))**.5 for v in words}
    best={}
    for i,j,d,k,keys in span:
        matches=[v for v in keys if w.get(v,0)>0.]
        if not matches:continue
        hit=max(matches,key=lambda v:w[v])
        score=sum(w[v]for v in matches)/np.sqrt(len(textcount[k]))
        entry=(i,j,k,str(labels[d]),hit,float(score))
        if i not in best or score>best[i][-1]:best[i]=entry
    return sorted(best.values(),key=lambda v:(-v[-1],v[0]))


def comparable(entries,z,r):
    p=z['p'].mean(0);y=z['y']
    n=len(entries)
    if not n:return []
    bylabel=[[j for j,v in enumerate(entries)if y[v[0]]==k][:WIDTH]for k in (r['a'],r['b'])]
    if any(not v for v in bylabel):return []
    def order(u,v):
        a,b=entries[u],entries[v]
        gap=np.linalg.norm(p[a[0]]-p[b[0]])
        return (a[2]==b[2],a[4]!=b[4],a[3]!=b[3],gap+(u+v)/(2*n),u,v)
    all_=sorted(order(u,v)for u in bylabel[0]for v in bylabel[1])
    k=min(int(r['aim']),len(all_)-1)
    # Time order avoids telling the masked proposer which example belongs to which outcome.
    return sorted([entries[i]for i in all_[k][-2:]])


def trim(txt,w):
    loc=re.search(r'\b'+re.escape(w)+r'\b',txt,flags=re.I)
    a=0 if not loc else max(min(loc.start()-LIMITATION//2,len(txt)-LIMITATION),0)
    return txt[a:a+LIMITATION]


def provenance(z,entries):
    h=index();events=[]
    for i,j,k,name,w,score in entries:
        d=int(h['owner'][j])
        assert int(h['issued'][d])<z['times'][i]
        events.append(dict(position=i,passage=j,issuer=name,term=w,
          line=trim(text(j),w),time=int(z['times'][i]),end=int(z['end'][i]),
          label=int(z['y'][i]),probabilities=z['p'].mean(0)[i].tolist()))
    return events


def historical(t,ids):
    z=rows(t,TRAIN);a,b,c,_=partition(z)
    assert z['end'][a].max()<z['times'][b].min()
    assert z['end'][b].max()<z['times'][c].min()
    vocabulary_={r['i']:vocabulary(r)for r in ids}
    span=lines(t,np.r_[a,b],{w for words in vocabulary_.values()for w in words})
    for r in ids:
        w=vocabulary_[r['i']]
        m=citations(t,np.r_[a,b],w,span)
        selected=comparable(m,z,r)
        assert int(r['through'])<int(z['times'][c].min())
        yield r|dict(context=provenance(z,selected),days=len(m))


def cfg():
    return dict(version=sha(Path(__file__)),bodies=sha(PROOF),draft=sha(AUGMENTED),seed=SEED,seeds=list(SEEDS),
          source=sha(Path(value_claimparse.__file__)),input=list(FOLDS),width=WIDTH,limit=LIMITATION)


@lru_cache(1)
def material():
    c=cfg();tic=monotonic()
    if not PAIR.exists():
        items=[]
        for t in TASKS:
            h=[k for k in recovered()if k['t']==t]
            if h:items.extend(historical(t,h))
        publish(PAIR,dict(cfg=c,rows=items,stamp=digest(items),seconds=monotonic()-tic,utc=utc()))
    x=read(PAIR);assert x['cfg']==c and x['stamp']==digest(x['rows'])
    return x['rows']


if __name__=='__main__':
    m=material()
    print(len(m),Counter(v['t']for v in m if v['context']))
