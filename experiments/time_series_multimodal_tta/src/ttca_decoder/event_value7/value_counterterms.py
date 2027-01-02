"""Express one question as a test using a fixed, common two-reading budget.
There are no condition codes or training responses in the writer's prompt.
"""
from value_countertopic import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,lru_cache,
    ArgumentParser,DAY,Counter,defaultdict,datetime,date,timedelta,timezone,UTC,ROOM,REPO,
    re,HOUR,MINUTE,write_file,GROUP,CONTRACT,MARKET,POINT,WX,PAPER,CLOCKS,get,ZONE,KEEP,
    fields,folder,eligible,prior,combine,TRAIN,CLOSE,EARLY,ORDER,PUBLIC,ASSETS,PEER,SPEC,digest,
    TRUE,ABSENT,SHIFT,PLAIN,ALL,OPEN,MIN,REVISION,SYSTEM,LIMIT,DESCRIPTION,frequency,HOME,write,
    PREVIOUS,PLAN,MENU,menu,request)
from value_topicterms import BLOCK,TOKEN
import value_countertopic,value_speechbank

WORDS=HOME/'writers.json'
RECEIPTS=HOME/'recipes.json'
STANDARD='unprompted'
POLICIES=(*ALL,PREVIOUS,STANDARD)
DESCRIPTION_={
   POINT:('region = across available stations, near = station closest to the city. first and last = first and '
       'second 12 hours of the target day. pop is precipitation probability, floor and ceiling are lower and upper '
       'amount forecasts, interval is their difference. average and maximum summarize snapshots of forecasts, '
       'weather types have grades of mention.'),
   WX:('region = average in the region, near = closest available station. Recent reports only. '
       'wet1/3/6/24 count bins of moderate or heavy rain. Other rain types count bins in last six hours. '
       'spread means air temperature minus dew point, changes over three hours.'),
   GROUP:('first = first regular hour. last = last hour observed before cutoff. move = log return. range = high '
       'minus low on log scale. lead = return relative to SPY. volume = log volume. activity = past median removed. '
       'width = dispersion, winning = share beating SPY, breadth = share positive, gap = absolute deviation vs SPY, '
       'slope = mean difference vs SPY, spread = best minus worst, momentum = mean. Sector codes: '
       +', '.join(k+' '+v for k,v in ASSETS.items()if k.startswith('XL'))+'.'),
   CONTRACT:('ES and NQ are US index futures. pre = hour before US cash open, first = first cash hour, '
       'last = last visible hour. move = close minus open points. volume = log volume, activity = deviation from '
       'past median log volume, range = high minus low points.'),
   PAPER:('Pick ANY two separate English content words as used in real articles. Each reading measures how often '
       'that word appears in recent published documents. Do not claim the event happened.')}

INSTRUCTION=('Write EXACTLY TWO different signed search terms. + means higher values would support the target, '
       '- means lower values would support it. The signs can match. Use a space between terms, no other text. '
       'Example of format: +one -two. A proposal costs nothing in this historical simulation. '
       'If there is no defensible measurement, return STOP.')
PAIR=re.compile(r'^([+-])\s*([a-z][a-z0-9_]*)[ ,|]+([+-])\s*([a-z][a-z0-9_]*)$')


@lru_cache(32)
def words(t,k):
    return [r['word']for r in fields(t)[0]if r['kind']==k]


def message(r,blank):
    t,k=r['t'],r['kind']
    a,b=(SPEC[t]['classes'][r[u]]for u in ('a','b'))
    x=[SPEC[t]['question'],DESCRIPTION[frequency(t)],f'Target is "{b}" versus "{a}".',PUBLIC[k],
          DESCRIPTION_[k]]
    if k!=PAPER:x+=['Use exact keys from this list only: '+' '.join(words(t,k))]
    if not blank:x+=['Goal to investigate: '+r['topic']]
    x.append(INSTRUCTION)
    return '\n'.join(x)


def proposals():
    for r in menu():
        yield r
        if r['arm']==TRUE:
            yield r|dict(arm=STANDARD,topic='',changed=False)


def prompts():
    g={t:{}for t in TASKS}
    for r in proposals():
        h=g[r['t']].setdefault(str(r['slot']),{})
        if r['status']=='ready':h[r['arm']]=message(r,r['arm']==STANDARD)
    return g


def config():
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),subjects=sha(MENU),parent=sha(PLAN),
        model=REVISION,temperature=0.,top_p=1.,limit=LIMIT,arms=list(POLICIES),
        dependencies=[sha(Path(m.__file__))for m in (value_countertopic,value_speechbank)])


def outcomes(physical=None):
    return write(WORDS,MENU,prompts(),config(),physical)


def parse(s,k,valid):
    y=s.strip().strip('\x60"').strip().lower().rstrip('.')
    if y=='stop':return 'stop',[],[]
    p=PAIR.fullmatch(y)
    if p is None:return 'format',[],[]
    terms=[p[2],p[4]]
    if len(set(terms))<2:return 'duplicate',[],[]
    if k==PAPER:
        if not all(TOKEN.fullmatch(w)and w not in BLOCK for w in terms):return 'term',[],[]
    elif not set(terms)<=set(valid):return 'field',[],[]
    return 'valid',terms,[1 if p[j]=='+'else -1 for j in (1,3)]


def collect():
    raw=outcomes()
    for r in proposals():
        text=raw[r['t']][str(r['slot'])].get(r['arm'],'')
        if r['status']=='ready':result,terms,sign=parse(text,r['kind'],words(r['t'],r['kind']))
        else:
            assert not text
            result,terms,sign='idea_'+r['status'],[],[]
        yield r|dict(raw=text,result=result,terms=terms,sign=sign)


@lru_cache(1)
def instructions():
    cfg=config()|dict(output=sha(WORDS))
    if not RECEIPTS.exists():
        tic=monotonic()
        rows=list(collect())
        counts={k:dict(Counter(r['result']for r in rows if r['arm']==k))for k in POLICIES}
        publish(RECEIPTS,dict(cfg=cfg,counts=counts,rows=rows,table=table(RECEIPTS.with_suffix('.csv'),rows),
             checksum=digest(rows),seconds=monotonic()-tic,utc=utc()))
    d=read(RECEIPTS)
    assert d['cfg']==cfg and d['checksum']==digest(d['rows'])and d['table']==sha(RECEIPTS.with_suffix('.csv'))
    return d['rows']


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('job',choices=('plan','write','seal'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.job=='plan':
        jobs_=request(prompts())[0]
        print(utc(),len(jobs_),max(len(r[0])for r in jobs_.values()))
    elif a.job=='write':outcomes(a.physical)
    else:instructions();print(utc(),read(RECEIPTS)['counts'])
