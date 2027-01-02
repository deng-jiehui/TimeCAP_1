"""Send realized historical gains to the author of the event and separately to the author of the search."""
from value_gaugescore import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    lru_cache,ArgumentParser,DAY,Counter,defaultdict,data,digest,save_npz,SETUP,H,MINUTE,write_file,
    SPEC,WEATHER,EXCHANGE,REPORTER,PANEL,calendar,final,catalog,scope,aligned,stop,
    fixed,combine,prior,TRAIN,EARLY,CLOSE,eligible,batches,subset_,
    possible,pay,amounts,accepted,MAXIMUM,RIDGE,TOL,ENOUGH,PRIMARY,PRIOR,COMP,REDACT,ALWAYS,
    starting,strict,mark,freeze,metadata,review_calibration,evaluate,reserve,result,pick,write,
    request,REVISION,SYSTEM,LIMIT,storage,vi,META,signature,re,TOPIC,TEXT,FIRST,PAID,HIDDEN,MOVED,
    MOTIVE,plan,jobs_path,done_path,clean,prepare,empirical,unique_past,UNIT,K,TRAINED,MISPAIRED,AVERAGE,AXES,EPS,
    note,model,query,statements,order,combinations,permutations,pair,infer,trial_readings,evaluate_actions,ask_price,
    weights,value,NO_TOPIC,NO_WORD,NEITHER,SHUFFLED,FLIPPED,LEVELS,FACTOR,BOTH,reserve_force,TOP,probe,seen,
    history,features,path,feed,numeric,sync,expit)
from value_casebook import CONTRACT,frequency
import value_witnessmodel,value_witnesssync,value_witnessask,value_actionloss,value_casereturn
import value_casebooks,value_casequestions,value_incrementask,value_casebook,value_countertest,value_trials
from value_gaugetape import ROOT,VAULT,MONITORS,PAIRS,marker,asset,monitor
import value_gaugetape
from value_gaugeask import (DRAFT,SENT,ROUTES,TAG,OBSERVED,BASIC,PLAIN,TASK,EXACT,question,
      compose,queries,strings,encode,canon,ranking,resolve,index,initial)
import value_gaugeask
from value_actionloss import control,normal,shift,fit_step
import value_assimilate
from value_gaugeread import (RESIDUAL,FOCUS,REFERENCE,AVERAGED,SUBTRACT,MOVES,CHUNK,key,case,ranked,canonical,
    executable,slice_rows,match_support,readings,forecast,split,batches_)
import value_gaugeread
from value_gaugescore import (OLDER,CHECK,COLS,universe,unique,draft,previous,ordered)
import value_gaugescore

UPDATE=ROOT/'revision'
CHECKED=UPDATE/'topics.json'
RESULTS=UPDATE/'queries.json'
INDEX=UPDATE/'resolver.json'
SUBJECTS='paired_sources_subject'
KEYWORDS='paired_sources_terms'
GUIDE=('Training feedback is from settled past decisions. Each score shows [probability gain over doing '
 'nothing, additional probability gain vs the focal report alone, net decisions fixed, percent returning '
 'the two intended sources]. The first two are in thousandths per date. Favor positive gains, reliable '
 'matches and non-negative fixes. A small difference can be noise. Some scores may be withheld. '
 'The reader uses the focal risk after removing the variation associated with the reference risk. '
 'A query can resolve to nearby sources when its first choice is unavailable. Avoid mismatches. '
 'Please keep, revise or stop the earlier search.')


def stats(row):
    n=row['n']
    return np.array([1000*row['loss']/n,1000*row['extra']/n,row['net'],100*row['as_requested']/n])


def credit(rows):
    usable=[stats(r)for r in rows if r['used']>0]
    return np.mean(usable,axis=0).tolist()if usable else []


def values(x,mode):
    if mode==HIDDEN or not x:return '[withheld]'
    return '['+' '.join(f'{v:+.1f}'for v in x)+']'


def rotate(seq,mode):
    n=len(seq)
    if mode==MOVED:return seq[n//2:]+seq[:n//2]
    return seq


@lru_cache(48)
def roles(t,evt):
    record=ordered(t)
    if evt is None:
        return {j:credit([v for u,v in record.items()if u[0]==j])
                  for j in range(len(catalog(calendar(t))['consequences']))}
    idx=[(u,v)for u,v in record.items()if u[0]==evt]
    return {int(e):[credit([v for u,v in idx if u[h][0]==e])for h in (1,2)]for e in scope(t)}


def past(r,step,mode):
    t=r['t'];d=r['found'].get(OBSERVED)
    lines=['Previous topic: '+(r['topic']or r['topic_status'])+'.',
           'Previous keywords: '+((r['x']+' | '+r['y'])if r['x']else r['word_status'])+'.']
    if d is not None:
        lines.append('Archive interpretation: '+d['meaning']+' for '+d['primary']+' compared to '+d['second']+'.')
        j=case(d)
        if j is not None:
            outcome=previous(t)[digest(j)]
            if mode==MOVED:
                first_,g,h=j
                if step==TOPIC:first_=(first_+1)%len(catalog(calendar(t))['consequences'])
                else:g,h=h,g
                x,y=g[0],next(i for i in h if i!=g[0])
                outcome=ordered(t)[canonical(t,first_,x,y)]
            lines.append('Earlier performance: '+values(credit([outcome]),mode)+'.')
    return lines


def feedback(r,step,mode,key_=None):
    t=r['t'];d=catalog(calendar(t));lines=[GUIDE,*past(r,step,mode)]
    if step==TOPIC:
        reg=roles(t,None);names=list(reg)
        lines.append('Mean historical scores for each recorded event over distinct ordered source pairs.')
        for i,j in zip(names,rotate(names,mode)):
            lines.append(d['consequences'][i]+' '+values(reg[j],mode))
    else:
        assert key_ is not None
        e=key_['event'];items=roles(t,e);ids=list(items)
        lines.append('Archive interpretation of the updated topic: '+d['consequences'][e]+'.')
        lines.append('Scores by reporting code for that event, as FOCAL and as REFERENCE, '
                     'each averaged over possible counterparts. Use two different codes.')
        for i,j in zip(ids,rotate(ids,mode)):
            x,y=items[j]
            lines.append(d['entities'][i]+' focal '+values(x,mode)+' reference '+values(y,mode))
    return '\n'.join(lines)


def jobs(step):
    pack={t:{}for t in TASKS}
    if step==TEXT:prior_={(r['t'],r['slot'],r['arm']):r for r in topics()}
    for r in initial():
        t=r['t'];slot=r['slot'];d={}
        if step==TOPIC:
            for k in LEVELS:d[k]=compose(t,r,step,feedback=feedback(r,step,k))
        else:
            for k,(a,b)in FACTOR.items():
                v=prior_[t,slot,a]
                if not v['topic']:continue
                d[k]=compose(t,r,step,v['topic'],feedback(r,step,b,v['found'][BASIC]))
        pack[t][str(slot)]=d
    return pack


def settings(step):
    return dict(code=sha(Path(__file__)),step=step,seed=SEED,seeds=list(SEEDS),history=sha(CHECK),
        first=sha(ROUTES),check=sha(CHECKED)if step==TEXT else '',system=digest(SYSTEM),
        model=REVISION,temperature=0.,top_p=1.,limit=LIMIT,factor={k:list(v)for k,v in FACTOR.items()},
        base=value_gaugescore.settings())


@lru_cache(4)
def generated(step,physical=None):
    cfg=settings(step)
    d=prepare(UPDATE,step,cfg,lambda:jobs(step))
    f=jobs_path(UPDATE,step)
    print(utc(),step,read(f)['size'],read(f)['distinct'],read(f)['longest'],flush=True)
    return write(done_path(UPDATE,step),f,d,cfg,physical)


def revised():
    out=generated(TOPIC);rows=[]
    for t in TASKS:
        for i,r in plan(t).items():
            for k in LEVELS:
                flag,v=clean(out[t][i][k])
                rows.append(dict(t=t,slot=int(i),**r,topic_status=flag,topic=v,x='',y='',arm=k))
    return rows


@lru_cache(1)
def topics():return index(SUBJECTS,revised(),CHECKED)


def responses():
    before={(r['t'],r['slot'],r['arm']):r for r in topics()}
    out=generated(TEXT)
    for t in TASKS:
        for i,r in plan(t).items():
            for k,(a,b)in FACTOR.items():
                v=before[t,int(i),a]
                flag,x,y=pair(out[t][i][k])if v['topic']else ('na','','')
                yield dict(t=t,slot=int(i),**r,arm=k,topic=v['topic'],topic_status=v['topic_status'],
                    x=x,y=y,word_status=flag)


@lru_cache(1)
def saved():
    tic=monotonic();spec=settings(TEXT)|dict(data=sha(done_path(UPDATE,TEXT)))
    if not RESULTS.exists():
        data_=list(responses())
        status={k:dict(Counter(r['word_status']for r in data_ if r['arm']==k))for k in FACTOR}
        publish(RESULTS,dict(spec=spec,items=data_,key=digest(data_),table=table(RESULTS.with_suffix('.csv'),data_),
                 status=status,seconds=monotonic()-tic,utc=utc()))
    v=read(RESULTS)
    assert v['spec']==spec and v['key']==digest(v['items'])
    return v['items']


@lru_cache(1)
def updated():return index(KEYWORDS,saved(),INDEX)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('step',choices=(TOPIC,TEXT,'topic_vectors','inspect','vectors','list','search'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.step in (TOPIC,TEXT,'topic_vectors','vectors'):
        # Physical 0/1, logical 2/3 only. Both helpers assert visible RTX 3090 identity.
        assert a.physical is not None
        if a.step in (TOPIC,TEXT):generated(a.step,a.physical)
        elif a.step=='vectors':encode(KEYWORDS,saved(),a.physical)
        else:encode(SUBJECTS,revised(),a.physical)
    elif a.step=='inspect':print(utc(),Counter((r['arm'],r['topic_status'])for r in topics()))
    elif a.step=='list':print(utc(),len(saved()),read(RESULTS)['status'])
    else:print(utc(),len(updated()),read(INDEX)['count'])
