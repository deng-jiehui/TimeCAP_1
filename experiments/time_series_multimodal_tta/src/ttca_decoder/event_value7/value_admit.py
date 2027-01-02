"""A separate capability check on frozen requests, before the assignment of any current reading."""
from value_contact import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,DEPOT,NEW,archive,Counter,memory,base,original,resolved,text)
import value_contact as lookup
import re

CHECK=DEPOT/'correspondence'
TOKEN='entail'
PUBLISHED=CHECK/'links.json'
OK='exact'
PART='partial'
NO='wrong'
ERR='unparsed'
VERSIONS=('old','new')
AIMS=('topic','query')
STEPS={'old':('first','second'),'new':('proposed','proposed_next')}
SAMPLES=[
 ('current radar reflectivity over a city','Weather station rain flag without a radar feed',False),
 ('movement in radar echoes over two hours','Two-hour change in radar echo centroid distance to city',True),
 ('is it raining now','forecast precipitation probability tomorrow',False),
 ('radar reflectivity intensity','fraction of radar image above 35 dBZ within 40 km',True),
 ('rain or drizzle in latest observation','surface report rain or drizzle flag',True),
 ('real-time futures quote','daily settlement price posted on a later business day',False),
 ('movement in S&P 500 futures','roughly last hour move in E-mini S&P 500 futures',True),
 ('measured rain at ground','radar reflectivity alone',False),
 ('new weekly influenza deaths percentage','weekly published influenza deaths percentage',True),
 ('a daily change in CPI estimate','change from previous day in CPI nowcast',True),
 ('release time of a speech','statistic of vocabulary novelty, no publication time',False),
 ('the full press conference transcript','one word-frequency index, not the text',False),
 ('the new unemployment rate','monthly wage growth',False),
 ('log change in open interest','weekly log change in open interest',True),
 ('expected price inflation for the current month','current month core CPI nowcast',True),
 ('change in visibility','visibility at one time, with no previous observation',False)]


def prompt(q,description):
    return '\n'.join([
      'Check a search result contract before paying. Do not predict any outcome. '
      'You receive ONE reading, no extra information or other historical readings.',
      'Request: '+q,
      'Only measurement: '+description,
      'EXACT means this field can answer the specific request on its own. PARTIAL means '
      'a related proxy with unmet requirements. WRONG means unrelated, different subject or source. '
      'Check instrument, field, timing, location and any comparison. A level alone cannot establish '
      'a trend. A statistic about a document is not its transcript. A forecast is not a measurement. '
      'If a request just asks for radar echoes, radar coverage above a threshold is enough. '
      'Specific instruments cannot be replaced by something similar. '
      'Return exactly EXACT, PARTIAL or WRONG, followed by a brief reason of at most 12 words.'])


def display(t,j):
    assert j>=0
    a=archive(t)
    return ' | '.join(str(a[k][j])for k in ('origin','name','field'))


def address(t,phrase,j):
    if not phrase or j<0:return None
    return prompt(phrase,display(t,j))


def entries():
    for r in resolved():
        for version in VERSIONS:
            for goal,field in zip(AIMS,STEPS[version]):
                if goal=='topic'and r['arm']==base.EXTRA:continue
                key=address(r['t'],r[goal],r[field])
                if not key:continue
                yield dict(task=r['t'],slot=r['slot'],arm=r['arm'],mode=version,step=goal,phrase=r[goal],
                           field=r[field],description=display(r['t'],r[field]),key=digest(key)),key


def jobs():
    # Generate once, independent of which training treatment put the query in the inventory.
    unique={r['key']:v for r,v in entries()}
    return dict(audit={k:dict(question=v)for k,v in sorted(unique.items())},
        checks={str(i):dict(question=prompt(x,y))for i,(x,y,_)in enumerate(SAMPLES)})


def parse(value):
    m=re.match(r'^\s*(exact|partial|wrong)\b',value,re.I)
    return m[1].lower()if m else ERR


def spec():
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),limit=base.LIMIT,
        model=base.REVISION,temperature=0.,top_p=1.,system=digest(base.SYSTEM),
        source=sha(NEW),adapter=sha(Path(lookup.__file__)),cases=digest(SAMPLES))


def launch(physical=None,only=False):
    path=base.jobs_path(CHECK,TOKEN);cfg=spec()
    d=base.prepare(CHECK,TOKEN,cfg,jobs);m=read(path)
    print(utc(),m['distinct'],m['longest'],flush=True)
    if not only:return base.write(base.done_path(CHECK,TOKEN),path,d,cfg,physical)


@lru_cache(1)
def answers():
    cfg=spec()|dict(proofs=sha(base.done_path(CHECK,TOKEN)))
    f=PUBLISHED
    if not f.exists():
        tic=monotonic();d=launch();rows=[];cases=[]
        for i,(q,u,right)in enumerate(SAMPLES):
            raw=d['checks'][str(i)]['question'];label=parse(raw)
            cases.append(dict(question=q,field=u,yes=right,judgment=label,
                        accepted=label==OK,correct=(label==OK)==right,reason=raw))
        for r,_ in entries():
            raw=d['audit'][r['key']]['question']
            rows.append(r|dict(verdict=parse(raw),response=raw,
                            mature=bool(memory(r['task'])['mature'][r['field']])))
        publish(f,dict(cfg=cfg,rows=rows,digest=digest(rows),checks=cases,
              probes=table(CHECK/'checks.csv',cases),table=table(f.with_suffix('.csv'),rows),
              seconds=monotonic()-tic,utc=utc()))
    a=read(f)
    assert a['cfg']==cfg and a['probes']==sha(CHECK/'checks.csv')and a['digest']==digest(a['rows'])
    assert a['table']==sha(f.with_suffix('.csv'))
    return a


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('step',choices=('prepare','judge','finish'))
    p.add_argument('--physical',choices=(0,1),type=int)
    a=p.parse_args()
    if a.step=='prepare':launch(only=True)
    elif a.step=='judge':
        # The worker checks physical 0 -> visible 2 or 1 -> 3 and verifies an RTX 3090 before load.
        assert a.physical in (0,1)
        launch(a.physical)
    else:
        d=answers()
        print(utc(),sum(r['correct']for r in d['checks']),len(d['checks']))
        print(Counter((r['mode'],r['step'],r['verdict'])for r in d['rows']if r['arm']==base.BOTH))
