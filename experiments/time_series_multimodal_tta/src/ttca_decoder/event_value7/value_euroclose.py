"""Read official daily closes by trading date. A chart's UTC date key is NOT a publication time.

Assume 19 UTC: one hour past even 18:00 treated as UTC. Repeat with another 24-hour delay.
Retain raw responses only in the private cache. These are historical chart observations, not tick vintages.
"""
from value_data import (OUT,CACHE,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,
    np,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from datetime import datetime,timezone
from hashlib import sha1,sha256
from fcntl import LOCK_EX,LOCK_NB,flock
import csv,gzip,lzma,json,os,re,time,requests
from value_wireclock import PLAN,scope
from value_validity import BASE,TRAIN,CLOSE,PHASES,prior,informative,state,STAMP
from value_validity import (history,controls,posterior,normal,residual,freeze,snapshot,pick,result,strict,
        review_calibration,absent,delivery,moved,UNIT,MAXIMUM,EPSILON,infer,evaluate,PRIMARY,INCUMBENT,
        PRIOR,origin,STUDY,AUTOMATIC,softmax,logit,expit,product,chain)
from value_purchases import weights,value,ENOUGH
from value_skills import logits
from value_data import training,fixed
import value_wireclock,value_validity,value_trials,value_assimilate,value_actionloss,value_purchases

WHERE=OUT/'open_evidence'/'regional'
VAULT=CACHE/'regional_closes'
SIGN=WHERE/'daily.json'
SOURCE='https://stoxx.com/index/{}/'
LIST={
 'v2tx':'VSTOXX implied volatility of EURO STOXX 50 over 30 days, volatility points',
 'v1x':'VDAX implied volatility of German DAX over 30 days, volatility points',
 'sx5e':'EURO STOXX 50 Eurozone blue chip equity price index, EUR',
 'sx7e':'EURO STOXX banks Eurozone bank shares price index, EUR',
 'sxxp':'STOXX Europe 600 broad European equity price index, EUR'}
STAMPED=re.compile(r'window\.chart_data\s*=\s*(\[\s*\[.*?\]\s*\])\s*;',re.S)
H=3600
DELAY=19*H
LATER=DAY
MAX_AGE=4*DAY
HISTORY=63
START='2011-01-01'
ZONE=timezone.utc


def parse(html):
    results=STAMPED.findall(html)
    if not results or len(set(results))!=1:raise ValueError('Missing or ambiguous closing series')
    raw=json.loads(results[0])
    times=np.array([r[0]for r in raw],dtype=np.int64)
    levels=np.array([r[1]for r in raw],dtype=float)
    if not np.all((times%(1000*DAY))==0):raise ValueError('Non-midnight chart date key')
    if not np.all(np.diff(times)>0):raise ValueError('Non-unique chart date')
    return times//1000,levels


def bounds():
    high=max(int(data(t)['times'].max())for t in TASKS)
    low=int(datetime.fromisoformat(START).replace(tzinfo=ZONE).timestamp())
    return low,high


def dated(page,low,high):
    x,v=parse(page)
    ok=(x>=low)&(x+DELAY<high)
    if not np.isfinite(v[ok]).all()or not (v[ok]>0.).all():raise ValueError('Invalid close')
    y=np.column_stack([x[ok],v[ok]])
    if len(y)<HISTORY or int(y[0,0])-low>7*DAY or high-int(y[-1,0])>7*DAY:
        raise ValueError('Date coverage changed')
    if np.max(np.diff(y[:,0]))>9*DAY:raise ValueError('Unexpected publication gap')
    return y


def config():
    return dict(code=sha(Path(__file__)),inputs=sha(SETUP),seed=SEED,description=LIST,back=HISTORY,
           dates=list(bounds()),delay=DELAY,stress=LATER,sources=SOURCE,limit=MAX_AGE)


def capture(key,session,offline):
    f=VAULT/(key+'.html');m=f.with_suffix('.json')
    if not f.exists():
        if offline or m.is_file():raise FileNotFoundError(f)
        url=SOURCE.format(key)
        r=session.get(url,timeout=(15,40),allow_redirects=False)
        if r.status_code!=200:raise RuntimeError((key,r.status_code))
        if not (30000<len(r.content)<3000000):raise ValueError('Unexpected page length')
        payload=r.content.decode()
        if f'/index/{key}/'not in payload.lower():raise ValueError('Unrecognized instrument')
        d=dated(payload,*bounds())
        with f.open('xb')as fd:fd.write(r.content)
        time.sleep(.8)
    x=dated(f.read_text(),*bounds())
    version=digest(x.tolist())
    item=dict(url=SOURCE.format(key),bytes=f.stat().st_size,sha256=sha(f),days=len(x),series=version,
               first=int(x[0,0]),last=int(x[-1,0]))
    if m.exists():assert read(m)['source']==item
    else:publish(m,dict(source=item,utc=utc()))
    return x,item


def run(offline):
    tic=monotonic()
    VAULT.mkdir(mode=0o700,parents=True,exist_ok=True)
    with (VAULT/'pull.lock').open('a+')as fd,requests.Session()as session:
        flock(fd,LOCK_EX|LOCK_NB)
        session.trust_env=False
        d={};sources={}
        for key in LIST:
            x,row=capture(key,session,offline)
            print(utc(),key,len(x),row['series'],flush=True)
            d[key]=x;sources[key]=row
    f=VAULT/'prices.npz'
    if not f.exists():save_npz(f,**d)
    else:
        with np.load(f,allow_pickle=False)as raw:
            for k,x in d.items():np.testing.assert_array_equal(x,raw[k])
    params=dict(spec=config(),sources=sources,file=sha(f))
    if SIGN.exists():
        sig=read(SIGN)
        for k,v in params.items():assert sig[k]==v
    else:publish(SIGN,params|dict(utc=utc(),seconds=monotonic()-tic))


@lru_cache(1)
def raw():
    f=VAULT/'prices.npz';meta=read(SIGN)
    assert meta['spec']==config()and meta['file']==sha(f)
    with np.load(f,allow_pickle=False)as src:return {k:src[k]for k in LIST}


def positions(dates,cuts,delay):
    assert delay in (0,LATER)
    stamp=dates+DELAY+delay
    j=np.searchsorted(stamp,cuts,'left')-1
    ok=(j>=HISTORY)&(cuts-stamp[j]<=MAX_AGE)
    assert np.all(stamp[j[ok]]<cuts[ok])
    return j,ok


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--offline',action='store_true')
    run(p.parse_args().offline)
