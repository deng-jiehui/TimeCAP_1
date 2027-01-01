"""Use the full release to measure novel statements and verify contemporaneous reactions.

Clock and content are joined only after a requested article has become available. The reaction may be
absent; a late edition cannot be paired with the original release instant.
"""
from value_momentary import (ROOT,OUT,SEED,SEEDS,TASKS,Path,read,sha,publish,table,np,ArgumentParser,
      monotonic,utc,data,digest,DAY,lru_cache,Counter,defaultdict,MINUTE,MAX_STALE,PAUSE,MARKET,MARKETS,
      REGULAR,OFFSET,H,RESOLUTION,LAG,timeline,aligned,quote,SETUP,CACHE,save_npz,fixed,SPEC,training,vote,
      stats,state,previous,history,controls,posterior,limit,clean,signature,GUIDANCE,WEATHER,PUBLIC,SPC,
      VX,QUOTE,sheets,prior,eligible,moved,reach,BOUND,absent,strict,freeze,review_calibration,pick,result,
      snapshot,delivery,LAYER,GUIDE,WITNESS,TERM,WEEKLY,PATCH,DRAIN,BULLETIN,SERIES,SLICE,MIN,EPS,
      STAGES,DEPLOY,brief,record,document,episodes)
from value_boardtext import editions,INDEX as BOARD,LAG as RELEASE_DELAY
from value_filings import load as filing,MARK as SEC,TERMS,HEADLINE
from value_leads import STOP,PATTERN
from value_exceptional import menu,MIX,NOTE
from value_literalindex import lookup
from value_dispatches import open_archive,closing,marker
import value_boardtext,value_filings,value_exceptional,value_momentary
import re

COST=2
LIFE=DAY
ALL=('official','talk','press')
METHODS=('past','theory','scramble','contrast')
MINUTES=60
HEADER=('number last day','number day before','next period 52 weeks earlier','prior day 52 weeks earlier',
        'last week activity','weekday median','standardized change','previous period count')
NEWS=('words','fraction new words since comparable edition','edited after first day',
      'number of numeric claims per 100 words','unique new numeric expressions','duration since release in hours',
      'published documents in last 24 h','published documents in last seven days')


def corporate(t):
    u=data(t);store=filing()
    n=len(u['ids']);x=np.full((n,len(TERMS)),np.nan);ts=np.zeros(n,np.int64)
    for i,pair in enumerate(zip(u['times'],u['end']-u['start'],strict=True)):
        if u['source'][i]=='support':continue
        if pair in store:ts[i],x[i]=store[pair]
    if np.any(ts):
        yield record(brief(DRAIN,'EDGAR',HEADLINE,'past 24h',HEADER,kind='SEC'),dict(zip(TERMS,x.T)),ts)


def amounts(text):return re.findall(r'(?<![a-zA-Z0-9])\d+(?:[.,]\d+)*(?:%|\b)',text)


def terms(text):
    return {k for k in re.findall(PATTERN,text.lower())if k not in STOP}


def news_fields(q,old):
    words=terms(q['body']);figures=amounts(q['body'])
    size=len(q['body'].split())
    if old is None:novelty=extra=np.nan
    else:
        assert old['ts']<q['ts']
        novelty=len(words-terms(old['body']))/max(1,len(words))
        extra=len(set(figures)-set(amounts(old['body'])))
    return [size,novelty,int(q['ts']>q['issued']+RELEASE_DELAY),len(figures)*100/size,extra]


@lru_cache(1)
def calendar():
    docs=sorted(editions().values(),key=lambda v:(v['ts'],v['source']))
    prior_=defaultdict(list);fields=[]
    for q in docs:
        group=re.split('[0-9]',q['source'])[0]
        old=next((r for r in reversed(prior_[group])if r['ts']<q['ts']),None)
        fields.append(news_fields(q,old));prior_[group].append(q)
    return docs,np.array(fields),np.array([d['ts']for d in docs])


@lru_cache(1)
def lines():
    with closing(open_archive('board'))as db:
        rows=db.execute('SELECT rowid,raw_key FROM releases ORDER BY rowid').fetchall()
    return dict(rows)


@lru_cache(7)
def matches(t):
    index=lines()
    docs,_,_=calendar()
    kinds={k:set()for k in METHODS}
    for row in menu(t):
        if row['method']in kinds:kinds[row['method']].update(row['terms'])
    ret={}
    with closing(open_archive('board'))as db:
        for k in METHODS:
            hit=Counter()
            for phrase in sorted(kinds[k]):
                hit.update({index[i]for i in lookup(db,phrase,'body')})
            ret[k]=np.array([hit[q['source']]for q in docs],float)
    return ret


def quote_response(p,ts,clock,event,visible):
    """Return the observed price response, already known at decision time, never after it."""
    sample=clock[:,None]+OFFSET[None,:]-LAG
    # Price columns use *availability* stamps. Convert to approximate end-of-minute event time.
    end=ts-PAUSE
    recent=(end<=event[:,None])&(end>=event[:,None]-2*RESOLUTION)&(ts>0)
    later=(end>=event[:,None]+MINUTES*MINUTE)&(end<=event[:,None]+MINUTES*MINUTE+2*RESOLUTION)&(ts>0)
    assert np.all((ts<=sample)|(ts==0))
    valid=visible&recent.any(1)&later.any(1)
    i=np.arange(len(clock))
    a=end.shape[1]-1-recent[:,::-1].argmax(1);b=later.argmax(1)
    valid&=a<b
    when=np.where(valid,ts[i,b],0)
    assert np.all(when[valid]<clock[valid])
    move=np.where(valid,100.*np.log(p[i,b]/p[i,a]),np.nan)
    return when,move


def featured(t,which):
    docs,values,issue=calendar()
    u=data(t);clock=u['times']
    keep=np.array([which=='official'or r['stream']==('board_press'if which=='press'else 'board_speeches')
             for r in docs])
    idx=np.flatnonzero(keep);ts=issue[idx]
    count=np.searchsorted(ts,clock,'left')
    n=count-np.searchsorted(ts,clock-LIFE,'left')
    week=count-np.searchsorted(ts,clock-7*DAY,'left')
    at=idx[(count-1).clip(min=0)]
    use=(n>0)&(u['source']!='support')
    if not np.any(use):return
    when=np.where(use,issue[at],0)
    assert np.all((when==0)|(when<clock))
    fields=np.column_stack([values[at],(clock-issue[at])/H,n,week])
    fields[~use]=np.nan
    keys=('length','novelty','revision','figures','new','age','recent','weekly')
    extras=dict(source=np.array([docs[i]['source']if ok else ''for i,ok in zip(at,use,strict=True)]))
    group='Federal Reserve latest '+dict(official='official disclosure',press='press release',talk='speech')[which]
    yield record(brief(BULLETIN,'FRB',group,'past day',NEWS,kind=which),dict(zip(keys,fields.T)),when,extras)
    if which!='official':return
    for how,x in matches(t).items():
        title=group+' matches for language from '+how
        spec=brief(BULLETIN,'FRB',title,'past day',('distinct matched phrases',),kind='body:'+how)
        yield record(spec,dict(vocabulary=np.where(use,x[at],np.nan)),when,extras)
    original=use&(fields[:,2]==0.)
    for symbol in MARKET:
        q,ts=aligned(symbol,clock)
        time,v=quote_response(q,ts,clock,issue[at]-RELEASE_DELAY,original)
        if not np.any(time):continue
        spec=brief(BULLETIN,'FRB + '+symbol,group+' one hour reaction in '+MARKET[symbol],
          'reaction',('move percent','absolute move percent'),COST,REGULAR.get(symbol),'reaction')
        yield record(spec,dict(move=v,size=abs(v)),np.maximum(when,time),extras)


def dispatches(t):
    yield from corporate(t)
    for v in ALL:yield from featured(t,v)
