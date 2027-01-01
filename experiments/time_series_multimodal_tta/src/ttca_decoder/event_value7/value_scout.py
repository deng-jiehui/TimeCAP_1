"""Ask for concrete, as-of evidence. The questions lead to actual archive retrieval, not a field alias."""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
      training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from value_entrant import informative,STAMP
from value_assimilate import history,state,previous,controls,posterior,normal,residual
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_check import metrics
from value_atlas import HOUSE,BOOK,bank
from value_last import receipt as records
from value_backcast import absent
from hashlib import sha256
import value_atlas,value_assimilate,value_trials
from value_byline import (CACHE,HOME,SIGNAL,STORE,CHARS,DEPTH,H,MAIN,ELAPSED,NARRATIVE,STRUCTURED,
        stamp,readout,live,fixed,CONTRACT,frequency,signature,tokens,TOKEN,BLOCK,write,request,
        w,REVISION,SYSTEM,LIMIT,verify,re,closing,sqlite3,json,flock,LOCK_EX,LOCK_NB,limit)
import value_byline
from value_outline import parse as split

PLAN=HOME/'opening'
BOOKLET=PLAN/'catalogue.json'
READY=PLAN/'drafts.json'
FIRST=PLAN/'questions.json'
LOOKBACK=64
ARTICLE_DAYS=3
MINIMUM=6
INSPECT=16
PROPOSALS=('free','direct','objection','precursor')
AUTO=('known','summary')
REQUESTS=PROPOSALS+AUTO
STEP=0


def kind(doc):return doc['group']+' ['+doc['edition']+']'


def available(t,j):
    # These are records in a historical research index. Only the service and past cards are shown in planning.
    for key,r in live(t,j):
        if r['ts']>data(t)['times'][j]-ARTICLE_DAYS*DAY:yield key,r


def catalog(t):
    z=state(t,'early')
    cutoff=int(z['times'][min(LOOKBACK,len(z['ix'])-1)])
    sources=defaultdict(Counter);labels={};names=defaultdict(set)
    for i in z['ix'][:LOOKBACK]:
        for j,r in available(t,i):
            if r['ts']>=cutoff:continue
            a=kind(r)
            sources[a][r['issuer']]+=1
            title=r['title']
            if r['edition']==NARRATIVE:title=''
            labels.setdefault(a,title)
    return dict(cutoff=cutoff,groups=[dict(name=a,issuers=sorted(v),description=labels[a])
                for a,v in sorted(sources.items())])


def intro(t):
    info=read(BOOKLET)['tasks'][t]
    lines=[]
    for g in info['groups']:
        e=g['name']+' '+', '.join(g['issuers'])
        if g['description']:e+=' including '+g['description'][:80]
        lines.append(e)
    return '\n'.join(lines)


def entry():
    return dict(code=sha(Path(__file__)),feed=sha(SIGNAL),clock=sha(SETUP),screen=sha(STAMP),
          subject=sha(Path(value_byline.__file__)),reference=LOOKBACK,max_age_days=ARTICLE_DAYS,
          seed=SEED,seeds=list(SEEDS))


def build():
    params=entry();tic=monotonic()
    if BOOKLET.exists():
        d=read(BOOKLET)
        assert d['params']==params and d['sha']==digest(d['tasks'])
        return
    assert not (OUT/'frozen.json').exists()
    examples={t:catalog(t)for t in TASKS}
    publish(BOOKLET,dict(tasks=examples,sha=digest(examples),params=params,seconds=monotonic()-tic,utc=utc()))
    print(utc(),{t:len(r['groups'])for t,r in examples.items()})


def setup(t):
    return ['Forecast question: '+SPEC[t]['question'],
       'Possible outcomes: '+', '.join(SPEC[t]['classes'])+'. '+CONTRACT[frequency(t)],
       'The current estimate already uses time series, summary and '+', '.join(fixed(t))+'.',
       'At each historical decision, you may request one previously published item. '
       'Do not predict the answer yourself. Pick a source and keywords that a researcher can actually find.']


FORMAT=('Any relevant topic can be proposed. Print exactly two concise English phrases with one semicolon '
        'between them. First give one publisher, issuer or news subject. Then give search terms likely to '
        'occur in their latest publication. Include precise names or codes where useful. Avoid filler and dates. '
        'Do not mention realized outcomes or explain. Return STOP to decline.')


def question(t,mode):
    lines=setup(t)
    if mode!='free':lines.extend(['Earlier source examples. You may search beyond them.',intro(t)])
    goal={'free':'Identify a high-value independent news item or public measurement.',
          'direct':'Look for the most local and timely direct forecast or advance announcement. '
                   'Prefer explicit probabilities and credible quantities.',
          'objection':'What credible fact could distinguish these exact outcomes from a similar condition that '
                      'makes history and the routine measures misleading? Look for a concrete disambiguating report.',
          'precursor':'Ask about a specific prior development or breaking event that could have a delayed impact. '
                     'It must be observable before the forecast and should complement the known signals.'}
    return '\n'.join(lines+[goal[mode],FORMAT])


def jobs():
    return {t:{'opening':{k:question(t,k)for k in PROPOSALS}}for t in TASKS}


def params():
    return dict(metadata=entry(),feed=sha(BOOKLET),alternatives=list(PROPOSALS),
       model=REVISION,system=digest(SYSTEM),temperature=0.,top_p=1.,max_tokens=LIMIT)


def extract():
    out=verify(READY,jobs(),params())
    return {t:{k:split(v)for k,v in out[t]['opening'].items()}for t in TASKS}


def table_():
    cfg=params()
    if FIRST.exists():
        assert read(FIRST)['cfg']==cfg and read(FIRST)['outputs']==sha(READY)
        return
    q=extract();lst=[]
    for t in TASKS:
        for k,(state_,a,b)in q[t].items():
            lst.append(dict(task=t,mode=k,action=state_,topic=a,words=b))
    publish(FIRST,dict(cfg=cfg,outputs=sha(READY),log=table(FIRST.with_suffix('.csv'),lst),utc=utc()))
    print(utc(),Counter(x['action']for x in lst))


@lru_cache(1)
def proposals():
    f=read(FIRST)
    assert f['cfg']==params()and f['outputs']==sha(READY)
    return extract()


if __name__=='__main__':
    parser=ArgumentParser();parser.add_argument('job',choices=('prepare','ask','check'))
    parser.add_argument('--physical',choices=(0,1),type=int);a=parser.parse_args()
    if a.job=='prepare':build()
    else:
        if a.job=='ask':
            # On ustc: physical 0 or 1 maps to CUDA 2 or 3; the loader verifies the 3090 before use.
            assert a.physical is not None
            write(READY,params(),jobs(),a.physical)
        table_()
