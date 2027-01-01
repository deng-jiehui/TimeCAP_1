"""Have the agent see what its words actually retrieved and account for opportunity costs before rewriting."""
from value_proceeds import (SEED,SEEDS,DAY,AREA,MIN,TASKS,STAGES,Path,OUT,read,utc,publish,save_npz,table,
      sha,digest,np,lru_cache,ArgumentParser,monotonic,history,limit,controls,state,training,posterior,
      sheets,data,WORDS,frequency,CONTRACT,defaultdict,Counter,SPEC,vote,stats,MOMENTS,shape,EPS,eligible,
      current,reach,previous,role,moved,brier,GUIDANCE,SPC,VX,PUBLIC,QUOTE,WEATHER,ROOT,BOOK,ASK,MEASURE,
      VARIANTS,TYPES,cases,token,cfg,decode,evaluate,lessons_,syntax,heading,responses,aliases,similarity,
      DEST,ROUTES,AUTO,manual,labels,MODES,SUBSETS,delivery,strict,absent,freeze,review_calibration,pick,
      result,snapshot,BOUND,periods,file,credit,price,matrix,mapping,offer,read_at,load)
from value_crossquestion import (fixed,request,write,verify,REVISION,SYSTEM,LIMIT,w,clean,QUESTION)
from value_crossindex import (vi,query,storage,signature,META,DB,Vectors,sqlite3,closing,title,
     rankings,FIELDS)
import value_proceeds,value_crossquestion,value_crossindex,value_hearing

HOME=ROOT/'editor'
VERSIONS=('scored','permuted','receipt','independent')
PLAIN='matched'
GUIDE='surprise'


def lead(t,cond):
    d=rankings(t)
    out=d[cond][VARIANTS.index(PLAIN),0]
    return int(out.argmax())if np.isfinite(out).any()else -1


def statement(r):
    return (f'gain {r["g"]:+.2f}, repaired {int(r["fix"])}, damaged {int(r["harm"])}, '
            f'changes against prior {r["contest_g"]:+.2f} on {int(r["contest_n"])}')


def alternatives(t,s,v):
    group=sheets(t)
    order=list(range(len(group)))
    if v=='permuted':
        shift=int(np.random.default_rng(SEED).integers(1,len(group)))if len(group)>1 else 0
        order=list(np.roll(order,shift))
    data_=matrix(t,s)
    for j,item in enumerate(group):
        line=labels(t,j,'title')
        if v in ('scored','permuted'):
            line+=' | '+statement(data_['issue'+str(order[j]),GUIDE])
        yield line


def prompt(t,s,a,b,v):
    cond=token(a,b)
    old=manual(t,PLAIN,a,b)[1]
    got=lead(t,cond)
    name=labels(t,got,'title')if got>=0 else 'nothing'
    forbidden=', '.join(fixed(t))
    blocks=[heading(t,a,b)]
    # Repeated words from routine feeds can spuriously retrieve an unrelated series.
    if v!='independent':
        blocks.extend(['Last request: '+old,'First hit returned by semantic search: '+name,
          'Does this match the intended fact? A wrong instrument or duplicate background adds no evidence.'])
    if v in ('scored','permuted'):
        blocks.extend(['In earlier trials the reader could retain the original prediction (utility 0). '
           'Total gain is the reduction of squared probability errors after discounting predictable readings. '
           'Higher is better. Repaired and damaged count hard decisions. Small differences may be chance.'])
    blocks.extend(['Archive examples, other subjects welcome:',*alternatives(t,s,v),
         'Improve your search: isolate independent evidence that could catch the error. '
         'Do not request these already available feeds: '+forbidden+'. '
         'Use the most relevant specific instrument code or reporting site if available. '+QUESTION])
    return '\n'.join(blocks)


@lru_cache(2)
def work(s):
    return {t:{token(a,b):{v:prompt(t,s,a,b,v)for v in VERSIONS}for a,b in cases(t)}
          for t in TASKS if t in eligible()}


def output(s):return HOME/s/'prompts.json'


def setup(s):
    return dict(code=sha(Path(__file__)),helpers=[sha(Path(m.__file__))for m in
       (value_proceeds,value_crossquestion,value_crossindex,value_hearing)],stage=s,log=sha(file(s)),
       prior=sha(DEST),revision=REVISION,seed=SEED,temperature=0.,top_p=1.,max_tokens=LIMIT,system=digest(SYSTEM),
       choice=GUIDE,styles=list(VERSIONS))


@lru_cache(2)
def raw(s):return verify(output(s),work(s),setup(s))


def task(t,s,a,b,v):
    if t not in eligible():return 'stop',''
    return decode(raw(s)[t][token(a,b)][v])


def texts(s):
    for t in TASKS:
        if t not in eligible():continue
        for j in range(len(sheets(t))):
            for f in FIELDS:yield query(labels(t,j,f))
        for a,b in cases(t):
            for v in VERSIONS:
                action,q=task(t,s,a,b,v)
                if action=='search':yield query(q)


def tag(s):return 'contrast_editor_'+s


def vectors(s):return META/(tag(s)+'.json')


def cfg_embed(s):return dict(setup(s),input=sha(output(s)),model=vi.EMB.name)


def mark(s):return HOME/s/'matched.json'


def cfg_rank(s):
    assert read(vectors(s))['spec']['training']==cfg_embed(s)
    return dict(configuration=cfg_embed(s),vectors=sha(vectors(s)))


def build(s):
    f=mark(s)
    if f.is_file():ratings(s);return
    assert not (OUT/'frozen.json').exists()
    tic=monotonic();result_={};rows=[]
    with closing(sqlite3.connect(f'file:{DB}?mode=ro',uri=True))as db:
        bank=Vectors(db)
        def emb(q):return bank[signature(query(q))]
        for t in TASKS:
            if t not in eligible():continue
            all_=np.stack([np.stack([emb(labels(t,j,h))for j in range(len(sheets(t)))])for h in FIELDS])
            details=defaultdict(dict)
            for a,b in cases(t):
                cond=token(a,b)
                for v in VERSIONS:
                    action,q=task(t,s,a,b,v)
                    j=-1;hit='';scores=[]
                    if action=='search':
                        prob=all_@emb(q)
                        scores=prob.tolist();j=int(prob[0].argmax());hit=labels(t,j,'title')
                    details[cond][v]=dict(action=action,query=q,index=j,score=scores)
                    rows.append(dict(task=t,pair=cond,variant=v,action=action,query=q,doc=j,hit=hit,
                        original=lead(t,cond),different=int(lead(t,cond)!=j)))
            result_[t]=dict(details)
    publish(f,dict(cfg=cfg_rank(s),ratings=result_,digest=digest(result_),index=table(f.with_suffix('.csv'),rows),
             seconds=monotonic()-tic,utc=utc()))
    print(utc(),s,Counter(r['action']for r in rows),Counter(r['variant']for r in rows if r['different']))


@lru_cache(2)
def ratings(s):
    f=mark(s);r=read(f)
    assert r['cfg']==cfg_rank(s)and r['digest']==digest(r['ratings'])and r['index']==sha(f.with_suffix('.csv'))
    return r['ratings']


def rated(t,z,s,route,f='title'):
    if route in ROUTES:return similarity(t,z,route,f)
    assert route in VERSIONS
    empty=np.full(len(sheets(t)),-np.inf)
    if t not in eligible():return np.broadcast_to(empty,(len(z['ix']),len(empty))).copy()
    r=ratings(s)[t]
    def get(u,v):
        q=r[token(u,v)][route]
        return q['score'][FIELDS.index(f)]if q['action']=='search'else empty
    return np.array([get(u,v)for u,v in zip(*current(z),strict=True)])


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=SUBSETS)
    p.add_argument('step',choices=('prepare','write','embed','search'))
    p.add_argument('--physical',type=int,choices=(0,1));args=p.parse_args();s=args.stage
    # Physical RTX 3090 slots 0/1 are CUDA indices 2/3. Shared routines validate the mapping.
    if args.step=='prepare':
        print(utc(),len(request(work(s))[0]),'editor prompts')
    elif args.step=='write':
        write(output(s),setup(s),work(s),args.physical)
        raw(s)
    elif args.step=='embed':
        assert args.physical in (0,1)
        with storage():vi.ingest(tag(s),texts(s),args.physical,cfg_embed(s))
    else:build(s)
