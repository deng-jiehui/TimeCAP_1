"""Search for a current report that could anticipate the contrast of external outcomes."""
from value_reachcontrast import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,WORK,BANK,BULLETIN,LIVE,SERIES,PANEL,scope,calendar,
    TRAINED,MISPAIRED,AVERAGE,AXES,UNIT,K,RIDGE,stop,panel,receipt,eligible,aligned,archive,
    estimates,inputs,regions,SPEC,combine,prior,TRAIN,EARLY,CLOSE,batches,subset_,possible,
    pay,amounts,accepted,MAXIMUM,TOL,ENOUGH,PRIMARY,PRIOR,COMP,REDACT,ALWAYS,starting,strict,mark,
    freeze,metadata,review_calibration,evaluate,reserve,result,pick,write,request,REVISION,SYSTEM,LIMIT,
    storage,vi,META,signature,re,TOPIC,TEXT,FIRST,PAID,HIDDEN,MOVED,MOTIVE,plan,jobs_path,done_path,clean,
    prepare,question,fixed,LEVELS,FACTOR,BOTH,NO_TOPIC,NO_WORD,NEITHER,SHUFFLED,FLIPPED,Counter,
    control,normal,shift,fit_step,initial,ROUTES,OBSERVED,query,canon,order,SUMMARY,run,credit,witnesses)
import value_crosscredit,value_casequestions,value_gaugeask
from value_crossproposal import display
from value_topiccredit import split_times
from value_issuelexicon import stable
from value_soloarchive import weights,value,reserve_force,ask_price,TOP,probe,seen,PREMIUM,unique_int
from value_crossoptions import bids
import value_crossforecast,value_crossproposal,value_issuelexicon,value_soloarchive
from value_reach import SCOPE,CACHE,PLANS,prepare_history,memory,avg,features,association,score
from value_crossproposal import intro,TOPICS as OLD,interpreted
from value_funnelask import descriptions,group
from value_crossproposal import code,cleanse
from value_crossconfirm import STATS,SCHEME,EXTRA
import value_reach,value_funnelask,value_crossconfirm
from value_reachask import TOPICS,TAG,topics,statements,vectors
from value_topicprobe import gradients
from value_actionloss import infer
import value_reachask,value_topicprobe,value_actionloss
from value_reachcontrast import PROFILE,EPS,projection,out,numerical,prices,catalog
from value_crosssearch import DEPTH
import value_reachcontrast

DRAFT=SCOPE/'find'
GEN=SCOPE/'queries.json'
CATALOG=SCOPE/'offers.json'
KEY='breadth_report'
ASK=('Write an earlier evidence search to predict this pattern. It will be matched to the descriptions '
 'of dated records, not the future outcomes. You may name any one source or just write a natural '
 'search. Consider reliability as well as subject. Avoid extra commentary. Return a 2 to 16 word '
 'English query only, or STOP to decline. Later on any day we can skip the purchase or leave a '
 'forecast unchanged.')


def rowset():
    p={(v['t'],v['slot'],v['arm']):v for v in catalog()}
    for t in TASKS:
        for i in plan(t):
            for k,(j,m)in SCHEME.items():
                yield p[t,int(i),j]|dict(topic_arm=j,arm=k,feedback=m)


def prompt(v):
    t=v['t'];d=archive(t);ok=np.asarray(v['valid'])
    number=display(1000.*np.asarray(v['gain']),ok,v['feedback'])
    lines=[question(t),'Available: '+', '.join(fixed(t))+'.',*group(t,d),
        'Your two hypotheses: '+v['for_']+' versus '+v['against']+'.',
        'Proposed test using shares of the survey in each category: '+v['topic']+'.',
        'Each indexed source was tested on previously settled history. We compare the reduction in '
        'squared error against predictions from the current background, per 1000 dates. '
        'Larger values are better. A question mark means withheld. The middle column gives the number '
        'of earlier paired observations. The order below has no relation to performance.']
    for i in np.flatnonzero(ok):
        lines.append(f"{d['label'][i]} ({d['kind'][i]}) | {v['dates'][i]} | {number[i]}")
    return '\n'.join([*lines,ASK])


def jobs():
    d={t:{i:{}for i in plan(t)}for t in TASKS}
    for x in rowset():
        if any(x['valid']):d[x['t']][str(x['slot'])][x['arm']]=prompt(x)
    return d


def spec():
    return dict(code=sha(Path(__file__)),history=sha(PROFILE),seed=SEED,seeds=list(SEEDS),
         model=REVISION,temperature=0.,top_p=1.,limit=LIMIT,system=digest(SYSTEM),vector=vi.EMB.name,
         neighbors=DEPTH,arms=list(SCHEME),modules=[sha(Path(m.__file__))for m in
            (value_reachcontrast,value_crossproposal,value_funnelask,value_crossconfirm)])


def launch(physical=None,only=False):
    path=jobs_path(DRAFT,TEXT);cfg=spec();d=prepare(DRAFT,TEXT,cfg,jobs)
    h=read(path)
    print(utc(),h['size'],h['distinct'],h['longest'],flush=True)
    if not only:return write(done_path(DRAFT,TEXT),path,d,cfg,physical)


@lru_cache(1)
def drafted():
    cfg=spec()|dict(replies=sha(done_path(DRAFT,TEXT)))
    if not GEN.exists():
        answers=launch();out=[]
        for r in rowset():
            raw=answers[r['t']][str(r['slot'])].get(r['arm'],'')
            status,v=clean(raw)if raw else ('na','')
            out.append(r|dict(topic_status=r['status'],response=raw,status=status,terms=v))
        publish(GEN,dict(spec=cfg,rows=out,key=digest(out),table=table(GEN.with_suffix('.csv'),out)))
    q=read(GEN)
    assert q['spec']==cfg and q['key']==digest(q['rows'])
    return q['rows']


def alternatives(r):
    if not any(r['valid']):return {}
    d=archive(r['t'])
    return dict(generated=r['terms'],words=cleanse(r['terms'],d['keys']),title=r['for_'],
         meaning=r['topic'],task=question(r['t']))


def strings():
    docs=set()
    for x in drafted():
        docs.update(descriptions(x['t']))
        docs.update(query(s,0)for s in alternatives(x).values()if s)
    return sorted(docs)


def setup():return spec()|dict(input=sha(GEN),data=digest(strings()))


def embed(device):
    assert device in (0,1)
    # Physical RTX 3090 0/1 map to logical 2/3. The shared loader verifies device name and UUID.
    with storage():vi.ingest(KEY,strings(),device,setup())


def search(row,text,vec):
    if not text:return []
    t=row['t'];d=archive(t)
    valid=np.asarray(row['valid'],bool)
    score=np.stack([vec[signature(x)]for x in descriptions(t)])@vec[signature(query(text,0))].astype(float)
    assert np.isfinite(score).all()
    targets={i for i,key in enumerate(d['keys'])if code(text,[key])==0}
    return order(score,np.flatnonzero(valid),targets)[:DEPTH].tolist()


@lru_cache(1)
def ready():
    path=META/(KEY+'.json');cfg=setup()|dict(index=sha(path))
    if not CATALOG.exists():
        assert read(path)['spec']['training']==setup()
        with storage():vec=vi.check_vectors(strings(),path)
        rows=[v|dict(menu={k:search(v,s,vec)for k,s in alternatives(v).items()})for v in drafted()]
        publish(CATALOG,dict(cfg=cfg,rows=rows,key=digest(rows),table=table(CATALOG.with_suffix('.csv'),rows)))
    q=read(CATALOG)
    assert q['cfg']==cfg and q['key']==digest(q['rows'])
    return q['rows']


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=('prepare','write','check','embed','finish'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.stage in ('write','embed'):
        assert a.physical is not None
        if a.stage=='write':launch(a.physical)
        else:embed(a.physical)
    elif a.stage=='prepare':launch(only=True)
    elif a.stage=='check':print(utc(),Counter((r['arm'],r['status'])for r in drafted()))
    else:print(utc(),len(ready()),len(strings()))
