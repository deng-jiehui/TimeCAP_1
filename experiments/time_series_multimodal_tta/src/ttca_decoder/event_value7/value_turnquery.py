"""Ground free questions without using returned values. Keep explicit place, ticker, and duration qualifiers."""
from value_immediate import (ROOT,OUT,SEED,SEEDS,TASKS,Path,read,sha,publish,table,np,ArgumentParser,
      monotonic,utc,data,digest,DAY,lru_cache,Counter,defaultdict,SETUP,CACHE,save_npz,fixed,SPEC,training,vote,
      stats,state,previous,history,controls,posterior,limit,clean,signature,eligible,moved,reach,BOUND,
      absent,strict,freeze,review_calibration,pick,result,snapshot,delivery,LAYER,GUIDE,WITNESS,TERM,WEEKLY,
      PATCH,DRAIN,BULLETIN,SERIES,SLICE,MIN,EPS,STAGES,DEPLOY,document,DONE,catalogue,query,
      BOOK,STYLES,BASIC,RIDGE,NORM,CONTEXT,DURATION,mark as sensors,load,changes,bounded)
from value_foregone import worth,prices,report,file as ledger,role,current,periods,FIELDS,LEXICAL
from value_turnstile import (FOLDER,PROPOSALS,AUTO,LEVELS,N,VARIETY,HINTS,pair,pairs,describe,rank,
        evidence,heading,brief,jobs,path as written,config as author,questions,re)
from value_precursor import vi,query as vectorize,storage,Vectors,sqlite3,closing,META,DB
import value_turnstile,value_precursor

MODES=('semantic','grounded')
ID=r'\b(?:[A-Z]{4}|[A-Z]{6}|FRB|EDGAR|CDC|N0R)\b'


def tag(s):return 'earned_clock_'+s


def embeddings(s):return META/(tag(s)+'.json')


def intents(t,s):
    for a,b in pairs(t):
        key=pair(a,b)
        for how in LEVELS:
            status,text=questions(t,s)[key][how]
            yield dict(pair=key,direction=[a,b],mode=how,status=status,text=text)


def texts(s):
    for t in TASKS:
        for o in report(t,s)[1]:yield vectorize(describe(o))
        for row in intents(t,s):
            if row['status']=='search':yield vectorize(row['text'])


def specification(s):
    return dict(code=sha(Path(__file__)),author=author(s),input=sha(written(s)),model=vi.EMB.name,seed=SEED)


def span(text):
    w=text.lower().replace('–','-').replace('—','-').replace('hrs','hours')
    h=re.search(r'\b(?:hours?|h)\s*(\d+)\s*(?:-|to|through)\s*(\d+)\b',w)
    if h:return ('hours',int(h[1]),int(h[2]))
    p=re.search(r'\b(\d+)\s*(?:-|to|through)\s*(\d+)\s*[- ]?(?:h|hours?)\b',w)
    if p:return ('hours',int(p[1]),int(p[2]))
    p=re.search(r'\b(\d+)\s*[- ]?(min(?:ute)?s?|h|hours?|releases?)\b',w)
    if p:
        key=p[2][0]
        return ({'m':'minutes','h':'hours','r':'releases'}[key],None,int(p[1]))
    if 'half hour'in w or 'half-hour'in w:return ('minutes',None,30)
    return None


def qualifier(labels,text):
    pool=set().union(*(set(re.findall(ID,v['code']))for v in labels))
    unknown=set(re.findall(r'\b(?:K[A-Z]{3}|[A-Z]{3}(?:JPY|USD|EUR))\b',text))-pool
    specified=pool&set(re.findall(ID,text))
    bounds=span(text)
    valid=[]
    for v in labels:
        codes=set(re.findall(ID,v['code']))
        ok=not unknown and (not specified or bool(codes&specified))
        if bounds:
            scale,a,b=bounds
            axis=v['axis'].lower()
            if scale=='minutes':ok&=axis==str(b)+' minutes'
            elif scale=='releases':ok&=axis==f'previous {b} releases'
            else:
                if a is None:
                    ok&=(axis in (f'previous {b} hours',f'{60*b} minutes')or
                         f'forecast hours 0 to {b} after decision'==axis)
                else:ok&=f'forecast hours {a} to {b} after decision'==axis
        valid.append(ok)
    return np.array(valid),dict(issuer=sorted(specified),unknown=sorted(unknown),duration=list(bounds)if bounds else None)


def file(s):return FOLDER/s/'mapping.json'


def cfg(s):
    assert read(embeddings(s))['spec']['training']==specification(s)
    return dict(source=specification(s),embedding=sha(embeddings(s)),views=list(MODES),
          helpers=[sha(Path(m.__file__))for m in (value_turnstile,value_precursor)])


def matches(t,s,v):
    options=report(t,s)[1]
    keys=[];summary=[]
    basis=np.stack([v[signature(vectorize(describe(o)))]for o in options])
    rows=list(intents(t,s))
    similarity=np.full((len(rows),len(options)),-2.,np.float32)
    valid=np.zeros_like(similarity,bool)
    for i,r in enumerate(rows):
        if r['status']=='search':
            similarity[i]=basis@v[signature(vectorize(r['text']))]
            valid[i],details=qualifier(options,r['text'])
        else:details=dict(issuer=[],unknown=[],duration=None)
        keys.append(dict(**r,requirements=details))
        first=int(similarity[i].argmax())if r['status']=='search'else -1
        j=int(np.where(valid[i],similarity[i],-2.).argmax())if valid[i].any()else -1
        summary.append(dict(task=t,**r,best=first,label=describe(options[first])if first>=0 else '',
                     legal=j,match=describe(options[j])if j>=0 else '',**details))
    return dict(sim=similarity,valid=valid),keys,summary


def build(s):
    f=file(s);tic=monotonic();spec=cfg(s)
    if f.exists():
        for t in TASKS:links(t,s)
        return
    assert not (OUT/'frozen.json').exists()
    files={};rows=[]
    with closing(sqlite3.connect('file:'+str(DB)+'?mode=ro',uri=True))as db:
        v=Vectors(db)
        for t in TASKS:
            q=f.parent/('choices_'+t+'.json');p=q.with_suffix('.npz')
            if not q.exists():
                a,keys,summary=matches(t,s,v)
                if not p.exists():save_npz(p,**a)
                else:
                    with np.load(p,allow_pickle=False)as src:
                        for k,x in a.items():np.testing.assert_allclose(x,src[k],atol=1.e-7)
                publish(q,dict(cfg=spec,file=sha(p),keys=keys,rows=summary))
            r=read(q);assert r['cfg']==spec and sha(p)==r['file']
            files[t]=sha(q);rows+=r['rows']
    publish(f,dict(cfg=spec,files=files,table=table(f.with_suffix('.csv'),rows),utc=utc(),
             seconds=monotonic()-tic))
    print(utc(),s,len(rows),Counter(r['status']for r in rows if r['mode']in PROPOSALS),
          sum(r['best']!=r['legal']for r in rows))


@lru_cache(14)
def links(t,s):
    f=file(s);q=f.parent/('choices_'+t+'.json');p=q.with_suffix('.npz')
    m=read(f);r=read(q)
    assert m['cfg']==r['cfg']==cfg(s)and m['files'][t]==sha(q)and sha(p)==r['file']
    with np.load(p,allow_pickle=False)as src:d=dict(src)
    return d,r['keys']


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=DEPLOY);p.add_argument('job',choices=('embed','link'))
    p.add_argument('--physical',type=int,choices=(0,1));a=p.parse_args();s=a.stage
    if a.job=='embed':
        # Physical RTX 3090 0/1 map to CUDA 2/3. Shared loader verifies the selected board before loading.
        if a.physical is None:print(s,len(set(texts(s))))
        else:
            with storage():vi.ingest(tag(s),texts(s),a.physical,specification(s))
    else:build(s)
