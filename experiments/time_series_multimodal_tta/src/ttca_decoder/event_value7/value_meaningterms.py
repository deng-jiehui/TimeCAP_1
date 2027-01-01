"""Contrast original questions, automatic retrieval, copied examples and open semantic proposals."""
from value_meaningbank import (ROOT,OUT,SEED,SEEDS,TASKS,SPEC,SETUP,np,sha,Path,read,publish,lru_cache,
     table,digest,monotonic,utc,ArgumentParser,state,EARLY,TRAIN,CLOSE,STARTS,DIM,query,META,vi,informative,
     storage,labels,load,lookup,text,signature,visible,retrieve,heading,normalize,save_npz,Counter,defaultdict)
from value_exemplars import (CASES,GROUPS,READY,IDLE,MISTAKE,COLD,SHAM,PLAIN,RAW,STANDARD,MECHANICAL,
     FROZEN,catalogue,contexts,early,targets)
import value_meaningbank,value_exemplars

INITIAL='proposed'
SECOND='adapted'
RUNS=(TRAIN,CLOSE,'review')
MARGINAL='contrast'
AUTO=(RAW,STANDARD,MECHANICAL,MARGINAL)
SOURCE=ROOT/'opportunities'
HEAD='meaning_offers_'


def augmented(t):
    rows=[]
    for r in catalogue()[t]:
        rows.append(r)
        if r['author']==MECHANICAL:
            exists=bool(contexts()[t][str(r['target'])]['example'][MISTAKE]['direction'])
            rows.append(r|dict(author=MARGINAL,query='',status=READY if exists else IDLE))
    return rows


def names(plan):
    for t in TASKS:
        for r in plan[t]:
            if r['status']==READY and r['author']!=MARGINAL:yield query(r['query'])


def declaration(tag,plan):
    return dict(task=tag,program=sha(Path(__file__)),proposals=sha(FROZEN),policy=digest(plan),
           index=sha(Path(value_meaningbank.__file__)),writer=sha(Path(value_exemplars.__file__)),
           seed=SEED,seeds=list(SEEDS),lookup=vi.EMB.name)


def receipt(tag):return META/(HEAD+tag+'.json')


def embed(tag,plan,physical):
    cfg=declaration(tag,plan)
    assert physical in (0,1)
    # All vector generation goes through the common RTX 3090 and UUID check (0 -> 2, 1 -> 3).
    with storage():vi.ingest(HEAD+tag,names(plan),physical,cfg)


def library(tag,plan):
    f=receipt(tag)
    assert read(f)['spec']['training']==declaration(tag,plan)
    with storage():return vi.check_vectors(names(plan),f)


def probes(t,rows,bank):
    values={}
    for r in rows:
        if r['status']!=READY:continue
        field=(r['tag'],r['author'])
        if r['author']==MARGINAL:
            # Mechanical semantic control uses the same signed direction as the historical examples.
            a=contexts()[t][str(r['target'])]['example'][MISTAKE]
            embedding=np.array(a['direction'])* (1. if r['sign']=='high' else -1.)
        else:embedding=bank[signature(query(r['query']))]
        assert field not in values and abs(np.linalg.norm(embedding)-1)<.001
        values[field]=embedding
    return values


def identical(rows,tags):
    assert len({(q['tag'],q['author'])for q in rows})==len(rows)
    sig=[]
    for r in rows:
        k=r['tag'],r['author']
        if r['status']!=READY:
            assert k not in tags
            sig.append('');continue
        sig.append(signature(tags[k].astype('<f4').tobytes().hex()))
    return sig


def issue(t,s,rows,bank,donor=None):
    z=state(t,s);n=len(z['ix'])
    found=probes(t,rows,bank)
    keys=identical(rows,found)
    answers=np.full((n,len(rows)),-1,np.int32)
    known={}
    if donor is not None:
        for j,q in enumerate(donor['key']):
            if q:known[q]=donor['result'][:,j]
    unseen={}
    for i,h in enumerate(keys):
        if h and h not in known:unseen.setdefault(h,found[rows[i]['tag'],rows[i]['author']])
    if unseen:
        data=retrieve(t,s,np.stack(list(unseen.values())))
        known.update({q:data[:,j]for j,q in enumerate(unseen)})
    for j,h in enumerate(keys):
        if h:answers[:,j]=known[h]
    return dict(result=answers,key=np.asarray(keys,dtype='U64'),clock=z['times'],ix=z['ix']),len(unseen)


def verify(t,s,rows,d):
    z=state(t,s)
    np.testing.assert_array_equal(d['clock'],z['times'])
    np.testing.assert_array_equal(d['ix'],z['ix'])
    data=d['result']
    assert data.shape==(len(z['ix']),len(rows))
    assert np.all((data>=-1))
    active=np.array([q['status']==READY for q in rows],bool)
    np.testing.assert_array_equal(active,d['key']!='')
    for i,at in enumerate(z['times']):
        allowed=visible(t,s,i) if rows else ()
        np.testing.assert_array_equal(data[i]>=0,active & bool(len(allowed)))
        assert set(data[i][data[i]>=0])<=set(allowed)
    if (data>=0).any():
        a=load(s);ii,jj=np.where(data>=0)
        assert (a['time'][lookup(a,data[ii,jj])]<z['times'][ii]).all()


def manifest(tag,s):return SOURCE/tag/s/'complete.json'


def settings(tag,s,plan):
    return dict(order=declaration(tag,plan),phase=s,queries=sha(receipt(tag)),passages=sha(labels(s)),
           parent=sha(manifest(INITIAL,s)) if tag!=INITIAL else '',tie='latest then smallest ID')


def retrieve_all(tag,s,plan):
    cfg=settings(tag,s,plan);tic=monotonic();f=manifest(tag,s)
    if f.exists():assert read(f)['spec']==cfg;return
    bank=library(tag,plan);files={};summary=[]
    for t in TASKS:
        path=f.parent/(t+'.json');r=path.with_suffix('.npz')
        rows=plan[t]
        if not path.is_file():
            old=checked(INITIAL,t,s)[1]if tag!=INITIAL else None
            d,n=issue(t,s,rows,bank,old)
            verify(t,s,rows,d)
            save_npz(r,**d)
            publish(path,dict(spec=cfg,rows=rows,sha=sha(r),new=n))
        rec=read(path)
        assert rec['spec']==cfg and rec['rows']==rows and rec['sha']==sha(r)
        with np.load(r,allow_pickle=False)as g:d=dict(g)
        verify(t,s,rows,d)
        files[t]=sha(path)
        for j,row in enumerate(rows):
            a=d['result'][:,j];ok=a>=0
            summary.append(row|dict(n=len(a),ok=int(ok.sum()),unique=len(set(a[ok]))))
        print(utc(),tag,s,t,len(rows),rec['new'],'new',round(monotonic()-tic,2),'s',flush=True)
    publish(f,dict(spec=cfg,files=files,summary=table(f.with_suffix('.csv'),summary),utc=utc(),seconds=monotonic()-tic))


@lru_cache(40)
def checked(tag,t,s):
    f=manifest(tag,s);cfg=read(f);path=f.parent/(t+'.json');r=path.with_suffix('.npz')
    assert cfg['files'][t]==sha(path)
    h=read(path)
    assert h['spec']==cfg['spec'] and h['sha']==sha(r) and cfg['spec']['passages']==sha(labels(s))
    with np.load(r,allow_pickle=False)as g:d=dict(g)
    verify(t,s,h['rows'],d)
    return h['rows'],d


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('step',choices=('embed',*RUNS))
    p.add_argument('--physical',type=int,choices=(0,1));a=p.parse_args()
    plan={t:augmented(t)for t in TASKS}
    if a.step=='embed':embed(INITIAL,plan,a.physical)
    else:retrieve_all(INITIAL,a.step,plan)
