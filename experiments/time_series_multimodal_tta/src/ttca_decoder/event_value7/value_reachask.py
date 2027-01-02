"""Generate independently worded hypotheses for a pair of outcomes before searching for evidence."""
from value_reach import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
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

ROUND=SCOPE/'propose'
TOPICS=SCOPE/'topics.json'
TAG='breadth_contrasts'
ASK=('Replace the old single example by a group pattern that would be unusually common when the first '
     'outcome occurs. The search engine will compare this text with the alternative hypothesis written '
     'separately, then weight all related observed quantities by semantic similarity. Propose what to '
     'check, not how to compute it. You can paraphrase or combine quantities. Keep a 2 to 16 word '
     'English phrase only, or STOP if there is no defensible reason to check.')


def prompt(t,r,old,k):
    d=archive(t);h=memory(t);a,b=r['a'],r['b']
    c=h['corr'][:,:,a,b]
    show=display(100.*c,np.ones_like(c,bool),k)
    lines=intro(t,r)+['Old candidate: '+(old['topic'] or 'none')+'.',
        'We can verify how widespread a pattern was, even when an individual report was missing.',
        'Survey: '+str(d['about']),
        'Below are possible measures of the share of reporters in this survey. The numbers are '
        'historical associations x100 with errors favoring the FIRST outcome versus the second '
        'after accounting for existing forecasts, in two different older periods. '
        'Positive favors the first. ? hides that feedback. A zero can also mean insufficient history.']
    for j,txt in enumerate(d['events']):
        lines.append(txt+' / '+str(show[0,j])+' / '+str(show[1,j]))
    return '\n'.join([*lines,ASK])


def jobs():
    # Share an earlier no-feedback proposal across all interventions.
    older={(r['t'],r['slot']):r for r in interpreted()if r['arm']==HIDDEN}
    return {t:{i:{k:prompt(t,r,older[t,int(i)],k)for k in LEVELS}for i,r in plan(t).items()}for t in TASKS}


def cfg():
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),limit=LIMIT,revision=REVISION,
          temperature=0.,top_p=1.,system=digest(SYSTEM),master=sha(PLANS),previous=sha(OLD),
          parents=[sha(Path(m.__file__))for m in (value_reach,value_crossproposal,value_casequestions)])


@lru_cache(2)
def launch(physical=None,only=False):
    prepare_history()
    f=jobs_path(ROUND,TOPIC);batch=prepare(ROUND,TOPIC,cfg(),jobs);meta=read(f)
    print(utc(),meta['size'],meta['distinct'],meta['longest'],flush=True)
    if not only:return write(done_path(ROUND,TOPIC),f,batch,cfg(),physical)


@lru_cache(1)
def topics():
    h=cfg()|dict(done=sha(done_path(ROUND,TOPIC)))
    if not TOPICS.exists():
        rows=[];q=launch()
        for t in TASKS:
            for i,r in plan(t).items():
                for k in LEVELS:
                    raw=q[t][i][k]
                    why,v=clean(raw)
                    rows.append(dict(t=t,slot=int(i),arm=k,**r,raw=raw,topic=v,status=why))
        publish(TOPICS,dict(cfg=h,rows=rows,table=table(TOPICS.with_suffix('.csv'),rows),hash=digest(rows)))
    x=read(TOPICS)
    assert h==x['cfg']and x['table']==sha(TOPICS.with_suffix('.csv'))and x['hash']==digest(x['rows'])
    return x['rows']


def statements(t):return ['Recorded outcome: '+k for k in archive(t)['events']]


def terms():
    out=set()
    for v in topics():
        out.update(statements(v['t']))
        if v['topic']:out.add(query(v['topic'],1))
    return sorted(out)


def config():return cfg()|dict(topics=sha(TOPICS),terms=digest(terms()),embedding=vi.EMB.name)


def embed(physical):
    assert physical in (0,1)
    # 0 -> CUDA_VISIBLE_DEVICES=2, 1 -> 3 on ustc. vi verifies an RTX 3090 before model loading.
    with storage():vi.ingest(TAG,terms(),physical,config())


@lru_cache(1)
def vectors():
    path=META/(TAG+'.json')
    assert read(path)['spec']['training']==config()
    with storage():return vi.check_vectors(terms(),path)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('step',choices=('prepare',TOPIC,'embed','finish'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.step=='prepare':launch(only=True)
    elif a.step==TOPIC:
        assert a.physical is not None
        launch(a.physical)
    elif a.step=='embed':
        print(utc(),Counter((r['arm'],r['status'])for r in topics()))
        embed(a.physical)
    else:print(utc(),len(vectors()))
