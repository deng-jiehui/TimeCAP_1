"""Generate a free search question from failures and the time ranges of settled public reports."""
from value_arrival import (ROOT,OUT,MARK,SEED,SEEDS,Path,TASKS,SPEC,SCHEMAS,GUIDANCE,WEATHER,PUBLIC,QUOTE,
       utc,read,sha,digest,publish,table,Counter,np,ArgumentParser,lru_cache,monotonic,defaultdict,
       reports,data,SETUP)
from value_recipe import (write,request,REVISION,SYSTEM,LIMIT,verify,dictionary,SYNTAX)
from value_assimilate import state,limit,history,training
from value_data import fixed
from value_seek import clean,w
from scipy.stats import rankdata
import warnings,value_arrival,value_seek

PHASES=('from_now','nominal')
STYLE=('bare','catalogue','feedback','random')
ROLES=('check','contrary')
QUESTIONS=ROOT/'proposals.json'
RECORD=ROOT/'initial.json'
MIN=24


@lru_cache(7)
def supported(t):
    z=state(t,'early')
    ok=z['end']<limit(t,'fit')
    assert ok.any() and max(z['end'][ok])<limit(t,'fit')
    ix=z['ix'][ok]
    p=z['p'][:,ok].mean(0)
    y=training(t)[ix]
    return dict(ix=ix,end=int(z['end'][ok].max()),p=p,y=y,cut=int(limit(t,'fit')))


def pieces(n):
    return {'all':slice(None),'start':slice(0,n//3),'middle':slice(n//3,2*n//3),'end':slice(2*n//3,None)}


def relation(x,err):
    valid=np.isfinite(x)
    if valid.sum()<MIN or np.ptp(x[valid])<=1e-9:return 0.
    a=rankdata(x[valid]);b=err[valid]
    a-=a.mean()
    return float(a@b/max(1.e-9,np.linalg.norm(a)*np.linalg.norm(b-b.mean())))


def evidence(t):
    earlier=supported(t)
    ix=earlier['ix']
    p=earlier['p']
    y=earlier['y']
    k=p.shape[-1];end=earlier['end']
    idx=np.random.default_rng(SEED).permutation(len(y))
    benefit=np.eye(k)[y]-p
    data_={}
    for mode,truth in [('feedback',benefit),('random',benefit[idx])]:
        records=[]
        for (group,issuer,title),r in sorted(reports(t,PHASES[0]).items()):
            has=r['time'][ix]>0
            if has.sum()<MIN:continue
            clock=data(t)['times'][ix]
            assert np.all(r['time'][ix][has]<clock[has])
            values=[]
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning)
                for name,raw in r['x'].items():
                    for when,period in pieces(raw.shape[1]).items():
                        x=np.nanmean(raw[ix,period],axis=1)
                        if np.isfinite(x).sum()<MIN:continue
                        values.append(dict(name=name,when=when,n=int(np.isfinite(x).sum()),
                             assoc=[relation(x,e)for e in truth.T]))
            if values:
                records.append(dict(key=[group,issuer,title],support=int(has.sum()),probes=values))
        data_[mode]=records
    return dict(t=t,rows=len(ix),expired=end,cut=earlier['cut'],history=digest(data(t)['ids'][ix].tolist()),
                counts=np.bincount(y,minlength=k).tolist(),**data_)


def params():
    return dict(code=sha(Path(__file__)),parent=sha(Path(value_arrival.__file__)),archive=sha(MARK),
                seed=SEED,seeds=list(SEEDS),dataset=sha(SETUP),minimum=MIN)


def build():
    cfg=params()
    if RECORD.is_file():
        assert read(RECORD)['cfg']==cfg
        return
    assert not (OUT/'frozen.json').exists()
    tick=monotonic()
    records={t:evidence(t)for t in TASKS}
    assert all(x['expired']<x['cut']for x in records.values())
    publish(RECORD,dict(cfg=cfg,records=records,hash=digest(records),utc=utc(),seconds=monotonic()-tick))


@lru_cache(1)
def records():
    d=read(RECORD)
    assert d['cfg']==params() and d['hash']==digest(d['records'])
    return d['records']


def labels(t):
    return [tuple(row['key'])for row in records()[t]['feedback']]


def strongest(r,c):
    return max(r['probes'],key=lambda d:abs(d['assoc'][c]))


def brief(r,c):
    term=strongest(r,c)
    corr=term['assoc'][c]
    group=r['key'][0]
    return (term['when']+' '+SCHEMAS[group][term['name']]+
            f' (correlation with underprediction {corr:+.2f}, n={term["n"]})')


def requests(t,c,role,mode):
    focus=SPEC[t]['classes'][c]
    intent=('Look for the strongest direct precursor.' if role=='check'else
            'Research a different mechanism or interaction that could expose a false alarm.')
    intro=('Task: '+SPEC[t]['question']+' Hypothesis to examine: '+focus+'.\nRegular evidence: '+
             ', '.join(fixed(t))+'. The clock starts at the decision. Only evidence already issued is allowed. ')
    lines=[]
    if mode!='bare':
        feedback=mode in ('feedback','random')
        src=records()[t][mode if feedback else 'feedback']
        lines=['Past publications (other searches welcome).']
        if feedback:
            lines.append('Exploratory associations with the error, from thirds of each report in chronological order '
                     'or the entire period. These can be chance matches. Check relevance and timing first.')
        for r in src:
            title=' '.join(r['key'][1:])
            lines.append(title+(' | '+brief(r,c)if feedback else ''))
    return intro+'\n'+'\n'.join(lines)+'\n'+intent+(
          ' What would you search to check this? Include the place or ticker, needed measurement, '
          'timing, and issuer if known. Do not predict the result. Reply with one free English archive '
          'search string in 6 to 18 words. No dates, links, instructions, or explanations. '
          'If no useful record exists, simply reply STOP.')


def tasks():
    return {t:{str(c)+'/'+role:{k:requests(t,c,role,k)for k in STYLE}
            for c in range(len(SPEC[t]['classes']))for role in ROLES}for t in TASKS}


def cfg():
    return dict(**params(),training=sha(RECORD),llm=REVISION,system=digest(SYSTEM),top_p=1.,
        temperature=0.,limit=LIMIT,generator=sha(Path(value_seek.__file__)))


@lru_cache(1)
def questions():
    return verify(QUESTIONS,tasks(),cfg())


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('step',choices=['build','write'])
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    build()
    if a.step=='write':
        # Only RTX 3090 physical 0 -> CUDA 2, physical 1 -> CUDA 3. write checks type/UUID.
        write(QUESTIONS,cfg(),tasks(),a.physical)
        questions()
    else:print(utc(),len(request(tasks())[0]),'distinct proposals')
