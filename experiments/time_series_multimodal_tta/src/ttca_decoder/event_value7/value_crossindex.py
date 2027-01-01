"""Identical semantic lookup for machine, outcome-pair, and learned free-text archive requests."""
from value_crossquestion import (SEED,SEEDS,DAY,AREA,MIN,TASKS,STAGES,Path,OUT,read,utc,publish,save_npz,
     table,sha,digest,np,lru_cache,ArgumentParser,monotonic,history,limit,controls,state,training,
     posterior,sheets,data,WORDS,frequency,CONTRACT,defaultdict,Counter,SPEC,vote,stats,MOMENTS,shape,
     EPS,eligible,current,reach,previous,role,moved,brier,fixed,request,write,verify,REVISION,SYSTEM,
     LIMIT,w,clean,GUIDANCE,SPC,VX,PUBLIC,QUOTE,WEATHER,SYNTAX,ROOT,BOOK,ASK,MEASURE,VARIANTS,TYPES,
     QUESTION,cases,token,cfg,decode,evaluate,lessons_,syntax,heading,responses,aliases)
from value_precursor import (vi,query,storage,signature,META,DB,Vectors,sqlite3,closing,title)
from value_index import controls as direct
import value_crossquestion,value_precursor,value_index,value_data

TAG='contrast_queries'
NOTE=META/(TAG+'.json')
DEST=ROOT/'index.json'
AUTO=('target','history','classes','counter')
ROUTES=(*VARIANTS,*AUTO)
FIELDS=('title','details')


def labels(t,j,f):
    d=sheets(t)[j];g=d['key'][0]
    short=title(d['key'])
    if f=='title':return short
    assert f=='details'
    return short+' '+d['description']+'. '+', '.join(WORDS[g][v]for v in d['fields'])


def about(t,a,b):
    return {'classes':SPEC[t]['question']+' '+SPEC[t]['classes'][a]+' or '+SPEC[t]['classes'][b],
            'counter':heading(t,a,b)}


def manual(t,c,a,b):
    if c in VARIANTS:return decode(responses('ask')[t][token(a,b)][c])
    return 'search',about(t,a,b)[c]


def active(t):return np.flatnonzero(data(t)['source']!='support')


def texts():
    for t in TASKS:
        for j in range(len(sheets(t))):
            for field in FIELDS:yield query(labels(t,j,field))
        for a,b in cases(t):
            for c in (*VARIANTS,'classes','counter'):
                action,q=manual(t,c,a,b)
                if action=='search':yield query(q)
        for j in active(t):
            for a,q in direct(t,data(t),j).values():yield query(q)


def spec():
    return dict(source=cfg('ask'),requests=sha(ASK),code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),
           parents=[sha(Path(m.__file__))for m in (value_crossquestion,value_index,value_data,value_precursor)],
           model=vi.EMB.name,routes=list(ROUTES),fields=list(FIELDS))


def setup():
    assert read(NOTE)['spec']['training']==spec()
    return dict(parent=spec(),keys=sha(NOTE))


def measure(t,vec):
    def v(q):return vec[signature(query(q))]
    u=data(t);ids=active(t)
    matrix=np.stack([np.stack([v(labels(t,j,f))for j in range(len(sheets(t)))])for f in FIELDS])
    streams={}
    for method in ('target','history'):
        emb=np.stack([v(direct(t,u,j)[method][1])for j in ids])
        streams[method]=np.einsum('nd,fmd->nfm',emb,matrix)
    rows=[];layout={}
    for a,b in cases(t):
        system=[]
        for c in (*VARIANTS,'classes','counter'):
            act,q=manual(t,c,a,b)
            if act=='search':
                scores=matrix@v(q)
                j=int(scores[0].argmax())
                name=labels(t,j,'title')
            else:
                j=-1;name='';scores=np.full(matrix.shape[:2],-np.inf)
            rows.append(dict(task=t,condition=token(a,b),variant=c,decision=act,text=q,j=j,source=name))
            system.append(scores)
        layout[token(a,b)]=np.stack(system)
    return rows,dict(ix=ids,ids=u['ids'][ids],**streams,**layout)


def build():
    f=DEST;tic=monotonic()
    if f.exists():
        for t in TASKS:rankings(t)
        return
    assert not (OUT/'frozen.json').exists()
    rows=[];files={}
    with closing(sqlite3.connect(f'file:{DB}?mode=ro',uri=True))as db:
        v=Vectors(db)
        for t in TASKS:
            info,arrays=measure(t,v)
            path=f.parent/'ratings'/(t+'.npz')
            if path.exists():
                with np.load(path,allow_pickle=False)as src:
                    for k,a in arrays.items():np.testing.assert_array_equal(src[k],a)
            else:save_npz(path,**arrays)
            files[t]=sha(path);rows+=info
    publish(f,dict(cfg=setup(),files=files,overview=table(f.with_suffix('.csv'),rows),
         seconds=monotonic()-tic,utc=utc()))
    print(utc(),Counter(r['decision']for r in rows if r['variant']in VARIANTS),round(monotonic()-tic,2))


@lru_cache(7)
def rankings(t):
    f=DEST;r=read(f);p=f.parent/'ratings'/(t+'.npz')
    assert r['cfg']==setup()and r['files'][t]==sha(p)and sha(f.with_suffix('.csv'))==r['overview']
    with np.load(p,allow_pickle=False)as src:d=dict(src)
    np.testing.assert_array_equal(d['ix'],active(t))
    np.testing.assert_array_equal(d['ids'],data(t)['ids'][d['ix']])
    return d


def similarity(t,z,method,field='title'):
    d=rankings(t);a,b=current(z);h=FIELDS.index(field)
    if method in ('target','history'):
        ix=np.searchsorted(d['ix'],z['ix'])
        np.testing.assert_array_equal(d['ids'][ix],z['ids'])
        return d[method][ix,h]
    k=(*VARIANTS,'classes','counter').index(method)
    return np.stack([d[token(u,v)][k,h]for u,v in zip(a,b,strict=True)])


if __name__=='__main__':
    parser=ArgumentParser();parser.add_argument('stage',choices=('embed','search'))
    parser.add_argument('--physical',type=int,choices=(0,1))
    args=parser.parse_args()
    if args.stage=='search':build()
    else:
        # Shared embedding engine verifies mapped RTX 3090 (0 -> CUDA 2, 1 -> CUDA 3).
        assert args.physical in (0,1)
        with storage():vi.ingest(TAG,texts(),args.physical,spec())
