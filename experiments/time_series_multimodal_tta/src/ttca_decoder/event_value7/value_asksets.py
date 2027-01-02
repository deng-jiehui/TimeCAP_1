"""Question invention before pricing. Count an event under a test that can be reused across publication dates."""
from value_eventjoin import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,lru_cache,
    ArgumentParser,DAY,Counter,defaultdict,ROOM,REPO,re,NAMES,FUTURES,ASSETS,LAG,HORIZON,HOUR,
    MINUTE,SETUP,data,digest,save_npz,OUT,BASE,CLOCKS,POINT,WX,GROUP,CONTRACT,MARKET,SCHEMAS,
    PAPER,TYPES,COLUMNS,LAST,ROLL,LOCK,MAX_LAG,get,news,BLOCK,tokens,write_file)
from value_replyloss import (TRAIN,CLOSE,EARLY,PHASES,prior,combine,eligible,FIRST_PASS,STAMP,SPEC,
     cuts,MIN,select as subset_,START,TRAIN_WIDTH)
from value_incrementask import (request,submit,settings,verify,REVISION,SYSTEM,LIMIT)
from value_data import fixed
from value_boundaryask import CONTRACT as DESCRIPTION,frequency
from itertools import permutations
import value_eventjoin,value_incrementask,value_replyloss

ROOT=ROOM/'tests'
PLAN=ROOT/'scope.json'
DRAFT=ROOT/'ideas.json'
FIELDS={
 POINT:('NWS regional outlooks. One row per station in the forecast region. Only intervals overlapping '
  'the target day. distance km to center, east and north signed km. age hours since available, coverage '
  'fraction, reports count of snapshots. chance and peakchance average and peak 12h precipitation probability '
  'percent. low and high average bounds of 12h amount in inches, peakamount highest upper amount, spread '
  'average width. temp F and rh percent averages, peakrh. rain thunder drizzle snow average mention grades '
  '0 to 4, peakrain peakthunder peaksnow maxima. Snow group includes frozen and mixed.'),
 WX:('One row per regional weather station. Trailing METAR observations ending 30 minutes before cutoff. '
  'distance east north in km, age hours, temp C, dewspread C, visibility miles, clouds ceiling hundreds of ft, '
  'wind gust excess and signed windx windy east north in knots, pressure in hundredths inch. spreadchange '
  'tempchange pressurechange over 3 hours. wet1 wet3 wet6 wet24 counts of hour bins with moderate or '
  'heavy rain. shower thunder drizzle mixed light heavy are counts of hour bins in the last 6 hours.'),
 GROUP:('One row per US industry fund for the 11 sectors. Intraday log percentage points ending 20 minutes '
  'before close. move since open, early before the last hour, hour in last hour, middle and late in first '
  'and second half of that hour, reversal late minus middle, range high to low. relative and lateedge '
  'are move and late minus SPY. volume log1p shares, activity minus median of previous 20 sessions.'),
 CONTRACT:('One row per continuous US equity futures series ES and NQ. Within-day point changes ending '
  '20 minutes before US cash close. move since US cash open, early before the last hour, hour in last hour, '
  'middle then late half hours, reversal late minus middle, range high to low in points. volume log1p '
  'contracts, activity minus median of previous 20 sessions. The series do not report settlements.'),
 PAPER:('One row per available article or bulletin, de-duplicated by body, within 14 days of availability. '
   'age in hours since availability, size in tokens. Can test any literal English word in a body, including '
   'words outside the examples. Co-occurrence is within one document. No answers inferred from a headline.')}
MODES=('prevalence','severity','dispersion')
FOCUS=('Seek how widespread a telltale event is across the available records.',
       'Seek an unusually strong, localized or recent exception that the regular background might miss.',
       'Seek divergence, reversal, or co-occurrence of conditions inside these records.')
IDEA='topic'
FIRST='base'
REWRITE='search'
VERSION='v1'
LENGTH=28
WORDS=20


def batches(z):
    for phase in (0,1):
        rows=np.flatnonzero(z['phase']==phase)
        start=(len(rows)*START//TRAIN_WIDTH)if not phase else 0
        while start<len(rows):
            clock=z['times'][rows[start]]
            if (not start or z['times'][rows[start-1]]<clock)and sum(z['end']<clock)>=MIN:break
            start+=1
        offered=rows[start:]
        for ix in cuts(subset_(z,offered)):
            j=offered[ix]
            older=np.flatnonzero(z['end']<z['times'][j[0]])
            assert len(older)>=MIN and max(older)<j[0]
            yield older,j


def eligible_rows(d,h):
    keep=np.zeros(len(d['offset'])-1,bool)
    keep[h]=True
    return keep[d['row']]


@lru_cache(36)
def hints(t,k):
    # Only a time prefix before the first feedback row can contribute to the public vocabulary.
    z=combine(t)
    first=next(batches(z))[1][0]
    stop=z['times'][first]
    frozen=z['ix'][z['end']<stop]
    d=get(t,k)
    if d is None:return
    use=eligible_rows(d,frozen)
    if not use.any():return
    assert np.all(d['at'][use]<stop)
    values=d['name'][use]
    summary='Historical record examples: '+', '.join(sorted(set(values))[:20])+'.'
    if k==PAPER:
        src=news();pos=np.unique(d['position'][use]);m=src['mat'][pos]
        df=np.asarray(m.getnnz(axis=0)).ravel()
        chosen=[w for w,i in src['terms'].items()if df[i]>0 and w not in BLOCK and re.fullmatch('[a-z]{3,}',w)]
        words=sorted(chosen,key=lambda w:(-int(df[src['terms'][w]]),w))
        summary+=' Earlier common words: '+', '.join(words[:WORDS])+'.'
    return dict(before=int(stop),summary=summary,n=int(use.sum()),count=len(frozen))


def context(t,v):
    a,b=v['main'],v['other'];names=SPEC[t]['classes']
    header=[SPEC[t]['question'],DESCRIPTION[frequency(t)],
         'Prior evidence: '+', '.join(fixed(t))+'. Candidate data: '+FIELDS[v['kind']],
         v['past']['summary'],
         f'Find evidence for "{names[b]}" against "{names[a]}" that adds to the prior evidence.',
         FOCUS[v['focus']]]
    return header


def goal():
    return ('Invent ONE specific, reusable search question for this candidate source. Only use fields '
       'actually provided and time ranges in the description. Specify which rows or observed words '
       'to match, a condition and an aggregate like fraction, mean, maximum, minimum, or range. '
       'No current measurements or outcomes are known. Use up to 28 English words, one line, '
       'no explanation. If there is no plausible evidence, say STOP.')


def config():
    return dict(code=sha(Path(__file__)),base=sha(SETUP),gates=[sha(v)for v in (FIRST_PASS,STAMP)],
      books=sha(LOCK),seed=SEED,seeds=list(SEEDS),sources=[sha(Path(x.__file__))for x in
     (value_incrementask,value_eventjoin,value_replyloss)],model=REVISION,limit=LIMIT,
      temperature=0.,top_p=1.,schema=digest(FIELDS))


def prepare():
    tic=monotonic();cfg=config()
    if PLAN.exists():plan();return
    records={}
    for t in TASKS:
        options={}
        if t in eligible():
            for k in TYPES:
                h=hints(t,k)
                if not h:continue
                for a,b in permutations(range(len(SPEC[t]['classes'])),2):
                    for f in range(len(FOCUS)):
                        v=dict(main=a,other=b,kind=k,focus=f,past=h)
                        options[str(len(options))]=v
        records[t]=options
        print(utc(),t,len(options),round(monotonic()-tic,1),flush=True)
    publish(PLAN,dict(spec=cfg,jobs=records,hash=digest(records),utc=utc(),seconds=monotonic()-tic))


@lru_cache(1)
def plan():
    r=read(PLAN)
    assert r['spec']==config()and r['hash']==digest(r['jobs'])
    return r['jobs']


def jobs():
    return {t:{i:{IDEA:'\n'.join([*context(t,v),goal()])}for i,v in d.items()}for t,d in plan().items()}


def output(path,batch,cfg,ready=False,physical=None,other=False):
    s=settings(PLAN,batch,cfg)
    if ready:submit(path,s,batch,physical,other)
    return verify(path,batch,s)


def valid(text):
    x=text.strip(" \t\n\r\x60\"")
    if not x or x.upper().rstrip('.')=='STOP':return 'stop'
    if '\n'in x or len(x.split())>LENGTH or len(x.split())<3 or len(x)>300:return 'invalid'
    if re.search(r'\b(?:19|20)\d{2}\b',x):return 'invalid'
    return 'valid'


def topics(ready=False,physical=None):
    return output(DRAFT,jobs(),config(),ready,physical)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('step',choices=('prepare','topic'))
    p.add_argument('--physical',type=int,choices=(0,1))
    args=p.parse_args()
    if args.step=='prepare':prepare()
    else:topics(True,args.physical)
