"""Answer the actual press conference requests and account for the age of the returned documents."""
from value_confarchive import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,lru_cache,
    ArgumentParser,DAY,Counter,defaultdict,datetime,date,timedelta,timezone,UTC,ROOM,REPO,TRANSCRIPTS,LATE,
    catalog,choose,transcript,AREA,re,hashkey)
from value_boardtext import INDEX,editions
from value_releaseauditseq import RESULT,TERM,TRAIN,prior
import value_confarchive,value_boardtext,csv

REPORT=AREA/'requested.json'
SPEECH='prepared_remarks'
PRESS='conference'
LIVE='unavailable_live'
HOUR=3600
ISSUER='www.federalreserve.gov/newsevents/speech/powell'
QUERY=re.compile(r'\bpowell\b',re.I)


def intent(query):
    v=query.lower()
    if not QUERY.search(v)or 'transcript'not in v:return None
    if any(k in v for k in ('live ','real-time','real time')):return LIVE
    if 'press conference'in v:return PRESS
    if 'speech'in v:return SPEECH
    return None


@lru_cache(1)
def remarks():
    out=[]
    for name,r in editions().items():
        if ISSUER not in r['url']or r['stream']!='board_speeches':continue
        out.append(dict(held=r['issued'],at=r['ts'],chars=len(r['body']),link=r['url'],
                 paper=r['edition'],ref=name))
    return sorted(out,key=lambda a:a['held'])


def receipt(query,cut,lag):
    k=intent(query)
    base=dict(cut=cut,kind=k,lag=lag,match='',edition='',issued=-1,available=-1,
            age=-1,days_after_release=-1,chars=0,source='',sha='')
    if k==LIVE:return base|dict(match=LIVE)
    assert k in (SPEECH,PRESS)
    rows=remarks()if k==SPEECH else catalog()
    j=choose(rows,cut,lag)
    if j<0:return base|dict(match='missing')
    r=rows[j]
    if k==SPEECH:
        # Written speech is not a verbatim transcript of delivery.
        verdict='related_only';text=editions()[r['ref']]['body']
    else:
        verdict='full_record';text=''.join(transcript(j))
    assert len(text)==r['chars']and r['held']<=r['at']+lag<cut
    return base|dict(match=verdict,edition=r['paper'],issued=r['held'],available=r['at']+lag,
          age=(cut-r['held'])/DAY,days_after_release=(cut-r['at']-lag)/DAY,
          chars=len(text),source=r['link'],sha=hashkey(text.encode()))


def config():
    return dict(script=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),press=sha(TRANSCRIPTS),
        remarks=sha(INDEX),proposals=sha(RESULT),lags=[0,LATE],
        parents=[sha(Path(v.__file__))for v in (value_confarchive,value_boardtext)])


def run():
    cfg=config();tic=monotonic();trace=REPORT.with_suffix('.csv')
    if REPORT.exists():
        d=read(REPORT);assert d['spec']==cfg and d['trace']==sha(trace)
        return
    assert sha(RESULT.with_suffix('.csv'))==read(RESULT)['summary']
    with RESULT.with_suffix('.csv').open()as f:
        wanted=[u for u in csv.DictReader(f)if u['arm']==TERM and intent(u['terms'])]
    rows=[]
    for v in wanted:
        t=v['t'];i=int(v['i']);z=prior(t,TRAIN)
        assert str(z['ids'][i])==v['id']
        for delay in (0,LATE):
            rows.append(dict(t=t,id=v['id'],query=v['terms'],
                    **receipt(v['terms'],int(z['times'][i]),delay)))
    for delay in (0,LATE):
        x=[r for r in rows if r['lag']==delay];p=[r for r in x if r['match']=='full_record']
        print(delay,dict(Counter(r['match']for r in x)),len(set(r['edition']for r in p)),
                np.median([r['age']for r in p])if p else 'none',flush=True)
    publish(REPORT,dict(spec=cfg,trace=table(trace,rows),utc=utc(),seconds=monotonic()-tic))


if __name__=='__main__':
    ArgumentParser().parse_args()
    run()
