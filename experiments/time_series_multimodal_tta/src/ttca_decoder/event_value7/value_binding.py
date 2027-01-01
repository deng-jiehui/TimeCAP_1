"""No cross-issuer substitution when the writer named an object. No silent window changes.

This is an intervention on previously recorded decisions. It does not reissue a single model query.
"""
from value_odds import (HOME,OUT,SEED,SEEDS,TASKS,Path,read,sha,publish,table,np,ArgumentParser,monotonic,utc,
       data,digest,DAY,HOUR,lru_cache,Counter,defaultdict,SETUP,CACHE,save_npz,fixed,SPEC,training,vote,stats,
       state,previous,history,controls,posterior,limit,clean,signature,eligible,moved,reach,BOUND,absent,strict,
       freeze,review_calibration,pick,result,snapshot,delivery,library,terms,STATION,ARTICLE,VIEW,MIN,KEYS,
       periods,current,FOLLOW,BILLS,prior,previous_indices,score,CONTRACT,frequency,re,groups,series,residual,
       feedback,select,match,VERSIONS,TOL,FOLDER,WRITERS,STAGES,DEPLOY,REFERENCE,AUTOMATIC,CLIP,CELLS,
       stamp as estimates,load,messages,open_,posterior_,fast,coupling)
import value_odds
from value_option import (COLUMNS,RULES,RANK,REDUCE,prior_value,marker as fees,quote,merit)
import value_option
from value_bidbook import (TRIAL as PREV,ANCHOR,baseline,value,propose,order,buy,
       permission,execute,play,reader_for,INDEXES,POST)
from value_antecedent import outputs,topic,parse
import value_bidbook,value_antecedent

TRIAL='binding'
HERE=HOME/'binding'
TICKER=re.compile(r'(?<![A-Za-z])(?:[A-Z]{3}(?:JPY|USD|EUR)|USD[A-Z]{3}|K[A-Z]{3})(?![A-Za-z])')
PERIODS=(r'\b(?:last|previous|preceding|past)\s+(\d+)\s*(minutes?|hours?|releases?)\b',
         r'\b(?:forecast\s+)?hours?\s+(\d+)\s+(?:to|-)\s+(\d+)\b',
         r'\bday\s+(\d+)\b')
RULES_=('issuer','interval','binding','literal','scoped','explicit')


def timing(text):
    x=text.lower();spans=set()
    for i,pattern in enumerate(PERIODS):
        for pos in re.finditer(pattern,x):
            if i==0:
                n,u=pos.groups()
                spans.add(('back',int(n),u.rstrip('s')))
            elif i==1:spans.add(('forward',*map(int,pos.groups())))
            else:spans.add(('day',int(pos.group(1))))
    return spans


def validation(query,code,title):
    q=set(TICKER.findall(query.upper()))
    listing=set(TICKER.findall(code.upper()+' '+title.upper()))
    ask=timing(query);bounds=timing(title)
    return dict(issuer=bool(q)and not bool(q&listing),interval=bool(ask)and not bool(ask&bounds),
                 named=bool(q),timed=bool(ask))


def reasons(query,r,chosen):
    out=validation(query,r['code'],r['title'])
    status,phrases=parse(query)
    fields=[r['tokens'][k]for k in chosen]
    if r['kind']==VIEW:
        out['literal']=any(x.casefold()not in phrases for x in fields)
    elif r['kind']==STATION:
        out['literal']=any(not any(q==x.casefold()or q==x.rsplit('(',1)[-1].rstrip(')').casefold()
                                for q in phrases)for x in fields)
    else:
        parts=[q.split()for q in phrases]
        # A one-word proxy cannot establish a requested phrase, particularly a negated one.
        out['literal']=any(not any([x]==piece for piece in parts)for x in fields)
    out['scoped']=r['kind']==ARTICLE
    return out


def fidelity(rec,kind):
    if kind in ('issuer','interval'):return not rec[kind]
    valid=not rec['issuer']and not rec['interval']
    if kind in ('literal','explicit'):valid&=not rec['literal']
    if kind in ('scoped','explicit'):valid&=not rec['scoped']
    if kind not in RULES_:raise ValueError(kind)
    return valid


@lru_cache(44)
def items(t,s,v):
    d=load(t,s);rows=library(t);answers=outputs()[t];all_=[]
    for j,x in enumerate(d['layout']):
        query=answers[topic(x['group'],x['focus'])][v]
        r=rows[x['column']]
        all_.append(reasons(query,r,d['choices'][j][v])|dict(text=query))
    return all_


def screen(t,s,v,mode):
    return np.array([fidelity(row,mode)for row in items(t,s,v)])


def intervene(t,s,arm,v,mode,how='decline'):
    z=baseline(t,s,ANCHOR)
    if t not in eligible():return absent(z)
    keep=screen(t,s,v,mode)
    if how=='replace':
        scores=propose(t,s,v,ANCHOR)
        j,ask=order(scores*keep)
        return execute(z,load(t,s),v,j,ask,quote(t,s,v))
    original=arm['request'][0]
    use=keep[original.clip(min=0)]
    out={k:x.copy()for k,x in arm.items()}
    out['p'][:,~use]=z['p'][:,~use];out['pred'][:,~use]=z['pred'][:,~use];out['step'][:,~use]=0.
    if how=='decline':
        out['request'][:,~use]=-1;out['observed'][:,~use]=False
    elif how!='audit':raise ValueError(how)
    strict(z,out)
    return out


def suite(t,s):
    src=result(PREV,t,s)
    out={v:pick(src,v)for v in ('routine','complete','agent','blank','scrambled','ranked','single','local')}
    for v in VERSIONS:
        arm=out['agent'if v==REFERENCE else v]
        for mode in RULES_:
            x=intervene(t,s,arm,v,mode)
            out[v+'_'+mode]=x
            if v==REFERENCE:
                out['paid_'+mode]=intervene(t,s,arm,v,mode,'audit')
                out['repair_'+mode]=intervene(t,s,arm,v,mode,'replace')
                out['auto_'+mode]=play(t,s,AUTOMATIC,match_=x)
                out['same_'+mode]=play(t,s,AUTOMATIC,keep=x)
                out['past_'+mode]=play(t,s,v,keep=x,channel='past')
    return out


def settings(s):
    return dict(code=sha(Path(__file__)),generation=sha(snapshot(PREV,s)),prices=sha(fees(s)),
            seed=SEED,steps=list(RULES_),modules=[sha(Path(m.__file__))for m in (value_bidbook,value_antecedent)])


def audit(s):
    dest=HERE/s/'complete.json'
    if dest.exists():assert read(dest)['trial']==sha(snapshot(TRIAL,s));return
    rows=[]
    for t in TASKS:
        x=result(PREV,t,s);d=load(t,s)
        for v in VERSIONS:
            key='agent'if v==REFERENCE else v
            a=pick(x,key);records=items(t,s,v)
            for i in np.flatnonzero(a['request'][0]>=0):
                j=int(a['request'][0,i]);meta=d['layout'][j]
                rows.append(dict(task=t,method=v,i=i,j=j,**meta,**records[j]))
    publish(dest,dict(trial=sha(snapshot(TRIAL,s)),log=table(dest.with_suffix('.csv'),rows),utc=utc()))


if __name__=='__main__':
    parser=ArgumentParser();parser.add_argument('stage',choices=DEPLOY);s=parser.parse_args().stage
    freeze(TRIAL,s,settings(s),suite,False);audit(s)
    if s=='cal':review_calibration(TRIAL)
