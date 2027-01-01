"""Decouple trained query proposals, resolution, pre-purchase value, and post-reading acceptance."""
from value_immediate import (ROOT,OUT,SEED,SEEDS,TASKS,Path,read,sha,publish,table,np,ArgumentParser,
      monotonic,utc,data,digest,DAY,lru_cache,Counter,defaultdict,SETUP,CACHE,save_npz,fixed,SPEC,training,vote,
      stats,state,previous,history,controls,posterior,limit,clean,signature,eligible,moved,reach,BOUND,
      absent,strict,freeze,review_calibration,pick,result,snapshot,delivery,LAYER,GUIDE,WITNESS,TERM,WEEKLY,
      PATCH,DRAIN,BULLETIN,SERIES,SLICE,MIN,EPS,STAGES,DEPLOY,document,DONE,catalogue,query,
      BOOK,STYLES,BASIC,RIDGE,NORM,CONTEXT,DURATION,mark as sensors,load,changes,bounded)
from value_foregone import worth,prices,report,file as ledger,role,current,periods,FIELDS,LEXICAL
from value_turnstile import (FOLDER,PROPOSALS,AUTO,LEVELS,N,VARIETY,HINTS,pair,pairs,describe,rank,
        evidence,heading,brief,jobs,path as written,config as author,questions,re)
from value_turnquery import (span,qualifier,file as matchfile,links,MODES)
import value_turnquery,value_foregone,value_immediate

TRIAL='turntrade'
LOGS=ROOT/'purchases'
DEFAULT='current'
RULE='robust'
READ='sign'
SOURCE='verified'
CHECKS=('proper','decision','paired','hold','aligned','common','win','robust')
TOL=1.e-9


def explicit(text,options):
    # Deny unlisted acronyms instead of silently approximating e.g. an exchange with a different venue.
    acronyms=set(re.findall(r'\b[A-Z][A-Z0-9]{2,}\b',text))
    entities=set(re.findall(r'\b[A-Z][a-z]+(?: [A-Z][a-z]+)+\b',text))
    exact={r for r in entities if any(r.lower()in d['title'].lower()for d in options)}
    return np.array([all(v in (o['code']+' '+o['title']+' '+o['text']).upper().split()or
                  re.search(r'\b'+re.escape(v)+r'\b',(o['code']+' '+o['title']+' '+o['text']).upper())
                  for v in acronyms)and all(v.lower()in o['title'].lower()for v in exact)for o in options],bool)


@lru_cache(24)
def directory(t,s):
    d,rows=links(t,s)
    options=report(t,s)[1]
    lookup={(r['pair'],r['mode']):i for i,r in enumerate(rows)}
    assert len(lookup)==len(rows)
    cert=np.stack([explicit(row['text'],options)for row in rows])
    return dict(**d,cert=cert,rows=rows,lookup=lookup)


def rank_options(bank,labels,key,method,score,access,permit,kind):
    if method=='statistical':
        return int(score.argmax())if score.max()>0 else -1
    row=bank['lookup'][key,method]
    if bank['rows'][row]['status']!='search':return -1
    similarity=bank['sim'][row]
    if access=='semantic':ok=np.ones(len(score),bool)
    elif access=='qualified':ok=bank['valid'][row].copy()
    elif access=='verified':ok=bank['valid'][row]&bank['cert'][row]
    else:raise ValueError(access)
    allowed=ok&permit
    # No actual return, availability, direction, or label enters the offer.
    if kind=='complete':benefit=similarity
    elif kind=='closest':
        benefit=similarity
        allowed&=score>0
    elif kind=='weighted':
        benefit=np.maximum(similarity,0.)*score
        allowed&=benefit>EPS
    elif kind=='price':
        benefit=score;allowed&=score>0
    else:raise ValueError(kind)
    if not np.any(allowed):
        # A genuinely unresolvable request has an explicit empty receipt; a resolvable
        # one with no positive historical value is declined before serving it.
        return len(labels)if not np.any(ok)else -1
    return int(np.where(allowed,benefit,-np.inf).argmax())


@lru_cache(512)
def plan(t,s,method,style,rule,access,kind,extra):
    bank=directory(t,s)
    x,mask,options=prices(t,s,style)
    permitted=mask['allow']&mask['neutral']
    if extra:permitted&=~mask['repeat']
    score=worth(t,s,style,rule,extra)
    choices={}
    for a,b in pairs(t):
        key=pair(a,b)
        choices[key]=rank_options(bank,options,key,method,score,access,permitted,kind)
    return choices


@lru_cache(162)
def update(t,s,style,old):
    return changes(load(t,s)[1],style,old)


def apply(z,asked,idx,delta,present,account,post=READ,mask=False):
    n,m=present.shape;i=np.arange(n)
    j=idx.clip(0,m-1)
    observed=(idx>=0)&(idx<m)&present[i,j]
    shift=delta[i,j].copy()
    before,after=current(z)
    side=shift[i,before]-shift[i,after]
    if post=='all':accept=np.ones(n,bool)
    elif post=='none':accept=np.zeros(n,bool)
    elif post in ('sign','guard'):
        g=np.where(side>0,account['defend_g'][j],account['contest_g'][j])
        accept=(g>TOL)&(np.abs(side)>TOL)
        if post=='guard':
            freshness=np.where(side>0,account['timepos'][j],account['timeneg'][j])
            accept&=freshness>TOL
    else:raise ValueError(post)
    shift[~(observed&accept)]=0.
    if mask:shift[:]=0.
    return delivery(z,idx,asked,observed,shift)


def choose(t,s,method=DEFAULT,style=BASIC,rule=RULE,access=SOURCE,kind='weighted',extra=True,post=READ,
           old=0,budget=None,override=None,mask=False,widen=False):
    z,d=load(t,s)
    if t not in eligible():return absent(z)
    a,b=current(z)
    choices=plan(t,s,method,style,rule,access,kind,extra)
    account,_,labels=prices(t,s,style)
    offer=np.array([choices[pair(i,j)]for i,j in zip(a,b,strict=True)])
    take=np.ones(len(a),bool)if widen else reach(z)
    if budget is not None:take&=budget
    idx=np.where(take,offer,-1);asked=offer>=0
    if override is not None:idx=override['request'][0];asked=override['asked'][0]
    assert d['options']==labels
    delta,seen=update(t,s,style,old)
    return apply(z,asked,idx,delta,seen,account,post,mask)


def suite(t,s):
    z,d=load(t,s)
    def strategy(*args,**kw):return choose(t,s,*args,**kw)
    a=strategy()
    out=dict(routine=absent(z),agent=a)
    for method in (*LEVELS,'statistical'):
        if method!=DEFAULT:out[method]=strategy(method)
    out['force']=strategy(kind='complete')
    out['always']=strategy(kind='complete',post='all')
    out['all_times']=strategy(widen=True)
    out['no_veto']=strategy(post='all')
    out['guard']=strategy(post='guard')
    out['blind']=strategy(override=a,mask=True)
    out['previous']=strategy(override=a,old=1)
    out['full']=strategy(override=a,style='joint',post='all')
    out['nearest']=strategy(kind='closest')
    out['price']=strategy(kind='price')
    out['relax']=strategy(access='qualified')
    out['similar']=strategy(access='semantic')
    out['include_routine']=strategy(extra=False)
    out['same_auto']=strategy('statistical',budget=a['request'][0]>=0)
    out['same_question']=strategy('question',budget=a['request'][0]>=0)
    for k in CHECKS:
        if k==RULE:continue
        out['agent_'+k]=strategy(rule=k)
        out['auto_'+k]=strategy('statistical',rule=k)
    for key in STYLES[1:]:
        out['agent_'+key]=strategy(style=key)
        out['auto_'+key]=strategy('statistical',style=key)
    for v in out.values():strict(z,v)
    return out


def spec(s):
    return dict(code=sha(Path(__file__)),stage=s,model=BASIC,proposal=DEFAULT,access=SOURCE,seeds=list(SEEDS),
          rule=RULE,acceptance=READ,ranking=sha(matchfile(s)),strategy=sha(ledger(s)),release=sha(sensors(s)),
          tests=list(CHECKS),seed=SEED,helpers=[sha(Path(m.__file__))for m in
          (value_turnquery,value_foregone,value_immediate)])


def logs(s):
    f=LOGS/s/'complete.json'
    if f.exists():
        assert read(f)['predictions']==sha(snapshot(TRIAL,s))and read(f)['table']==sha(f.with_suffix('.csv'))
        return
    rows=[]
    for t in TASKS:
        z,d=load(t,s);a,b=current(z);pack=result(TRIAL,t,s);n,m=d['available'][0].shape
        for arm in pack['arms']:
            item=pick(pack,arm);req=item['request'][0];seen=item['observed'][0];use=item['step'].max(0)>0
            for i in np.flatnonzero(req>=0):
                j=int(req[i]);opt=d['options'][j]if j<m else None
                k=d['prior'][i]if arm=='previous'else z['ix'][i]
                r=query(t,k,opt['receipt'])if opt else None
                if seen[i]:assert r is not None and 0<r['ts']<z['times'][i]
                rows.append(dict(task=t,arm=arm,i=i,id=z['ids'][i],label=pair(a[i],b[i]),
                   query=j,title=opt['title']if opt else '',term=opt['text']if opt else '',
                   ungrounded=int(not opt),observed=int(seen[i]),applied=int(use[i]),missing=int(not seen[i]),
                   origin=opt['origin']if opt else '',underlying=r['cost']if r else 0,
                   at=r['ts']if r else 0,cut=z['times'][i],ref=r['id']if r else ''))
    publish(f,dict(predictions=sha(snapshot(TRIAL,s)),table=table(f.with_suffix('.csv'),rows),utc=utc()))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=DEPLOY);s=p.parse_args().stage
    freeze(TRIAL,s,spec(s),suite,False);logs(s)
    if s=='cal':review_calibration(TRIAL)
