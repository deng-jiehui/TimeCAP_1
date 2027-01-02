"""Commit by report name with actual fields visible. Preserve the all-stop letter experiment."""
from value_crosssearch import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,digest,lru_cache,WORK,BANK,LIVE,BULLETIN,calendar,credit,archive,TOPIC,TEXT,prepare,
    jobs_path,done_path,write,request,REVISION,SYSTEM,LIMIT,display,question,Counter,re,
    ISSUED as PREVIOUS,orders as initial,STEPS,offered,RESOLVED,OUTCOMES,DIRECTORY)
from value_weathercodes import FIELDS
from value_casebooks import catalog
import value_crosssearch,value_weathercodes,value_casebooks

SPACE=DIRECTORY/'binding'
ISSUED=SPACE/'orders.json'


def catalogue(c,kind):
    if kind==LIVE:return 'current surface observation',FIELDS
    z=catalog(c)
    return ('issued LAMP forecast'if kind==BULLETIN else str(z['about'])),z['observables']


def receipt(r):
    t=r['t'];h=credit(t);d=archive(t)
    j,k=r['who'],r['event'];items=r['offered']
    scores=display(1000.*h['mean'][:,j,k],h['usable'][:,j,k],r['feedback'])
    lines=['Design a historical study of which available source helps predict an independent event. '
       'Do not predict an outcome today. No evidence value at a future date is known.',
       'Forecasting goal: '+question(t),
       'External event to anticipate: '+d['meaning'][j]+' / '+d['events'][k]+'.',
       'The following records are available for a prospective trial. They are proxies. '
       'A record is not evidence that the event occurred.']
    for kind in dict.fromkeys(d['kind'][items]):
        name,fields=catalogue(calendar(t),kind)
        lines.append('Record type '+kind+' = '+name+'. Fields: '+', '.join(fields)+'.')
    lines.append('Choice of record. The final numbers are verified older examples and past '
        'reduction in squared error per 1000 dates vs event frequency. Higher is better. '
        'A question mark indicates hidden results.')
    for i in items:
        lines.append(f"{d['keys'][i]} | {d['kind'][i]} | {d['label'][i]} | {h['support'][i,j,k]} | {scores[i]}")
    lines.append('Return the exact record code you would investigate, or NONE to decline all. '
        'Use only one code. The model will separately learn whether and when to use it.')
    return '\n'.join(lines)


def jobs():
    batch={t:{}for t in TASKS}
    for r in initial():
        d=batch[r['t']].setdefault(str(r['slot']),{})
        if r['offered']:d[r['arm']]=receipt(r)
    return batch


def parse(text,keys,offered_):
    if not offered_:return 'na',-1
    s=text.strip().strip("\x60\"'").strip('. ').upper()
    if s in ('STOP','NONE'):return 'stop',-1
    for i in offered_:
        if s==keys[i].upper():return 'ok',i
    if s in (v.upper()for v in keys):return 'off_menu',-1
    return 'invalid',-1


def cfg():
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),control=sha(PREVIOUS),
        proposals=sha(RESOLVED),arms=list(OUTCOMES),temperature=0.,top_p=1.,limit=LIMIT,model=REVISION,
        template=digest(SYSTEM),parents=[sha(Path(f.__file__))for f in
             (value_crosssearch,value_weathercodes,value_casebooks)])


def launch(physical=None,only=False):
    p=jobs_path(SPACE,TEXT);spec=cfg()
    d=prepare(SPACE,TEXT,spec,jobs)
    a=read(p)
    print(utc(),a['size'],a['distinct'],a['longest'],flush=True)
    if not only:return write(done_path(SPACE,TEXT),p,d,spec,physical)


@lru_cache(1)
def orders():
    spec=cfg()|dict(book=sha(done_path(SPACE,TEXT)))
    if not ISSUED.exists():
        data=launch()
        rows=[]
        for v in initial():
            raw=data[v['t']][str(v['slot'])].get(v['arm'],'')
            status,i=parse(raw,archive(v['t'])['keys'],v['offered'])
            rows.append(v|dict(letter=v['reply'],earlier=v['source'],reply=raw,status=status,source=i))
        publish(ISSUED,dict(spec=spec,rows=rows,key=digest(rows),table=table(ISSUED.with_suffix('.csv'),rows)))
    m=read(ISSUED)
    assert m['spec']==spec and m['key']==digest(m['rows'])and m['table']==sha(ISSUED.with_suffix('.csv'))
    return m['rows']


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=('prepare','choose','finish'))
    p.add_argument('--physical',type=int,choices=(0,1))
    q=p.parse_args()
    if q.stage=='prepare':launch(only=True)
    if q.stage=='choose':
        # Physical RTX 3090 0/1 -> logical 2/3. Identity and UUID checked before model loading.
        assert q.physical is not None
        launch(q.physical)
    if q.stage=='finish':print(utc(),Counter((r['arm'],r['status'])for r in orders()))
