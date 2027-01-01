"""Index timely original language, plus contemporary issued tables. One row per document version.

No target outcomes enter this program. Table adapters describe the fields of a release.
"""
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
from value_data import CACHE,fixed
from value_assimilate import limit
from value_archive import signature
from value_speechbank import (SIGN,source,articles as originals,layout,tokens,TOKEN,BLOCK)
from value_vintages import archive as forecasts,MARK as POINTS,locations,scalar
from value_transit import DONE as LIST, load as published, query as card
from value_brief import UNITS,LABELS,CODES
from value_casebook import CONTRACT,frequency
from value_sources import save
from value_seek import write,request,w,REVISION,SYSTEM,LIMIT
from value_recipe import verify
from datetime import datetime,timezone
from contextlib import closing
from fcntl import flock,LOCK_EX,LOCK_NB
import re,sqlite3,json,gzip
import value_speechbank,value_transit,value_vintages,value_brief

HOME=OUT/'reading'
STORE=CACHE/'dispatches/reader'
SIGNAL=HOME/'documents.json'
CHARS=1500
H=3600
DEPTH=('early','fit','cal','review')
MAIN='point'
ELAPSED=3600.
NARRATIVE='article'
STRUCTURED='dated table'


def stamp(t):return datetime.fromtimestamp(int(t),timezone.utc).strftime('%Y-%m-%d %H:%M UTC')


def render(doc,start,stop):
    """Precipitation totals end at the stated time. Do not move a forecast into a different day."""
    vals=defaultdict(list);events=defaultdict(list)
    for s in doc['spans']:
        k=s['field'];time=s['end'];x=scalar(s)
        if not np.isfinite(x):continue
        if k.endswith('12HR'):
            if not start<=time-12*H<time<=stop:continue
            line='Hours '+str(int((time-start)//H)-12)+' to '+str(int((time-start)//H))
            vals[line].append(UNITS.get(k,k)+' '+str(float(x)))
        elif start<=time<stop:
            if k in LABELS or k in value_vintages.table.RAIN or k in value_vintages.table.LIQUID+value_vintages.table.FROZEN:
                events[(time-start)//H].append(CODES.get(s['token'],s['token'])+' '+LABELS.get(k,k.lower()))
            elif k in ('TEMP','RH','DEWPT','WIND SPD'):
                vals[UNITS.get(k,k)+' at printed forecast hours'].append(str((time-start)//H)+'h '+s['token'])
    if not vals and not events:return ''
    text=['Forecast hours measured from '+stamp(start)+'.']
    for k,words in sorted(events.items()):text.append('Hour '+str(k)+' mentions '+', '.join(words)+'.')
    if not events:text.append('No named weather condition printed in these hours.')
    for k,v in vals.items():text.append(k+': '+', '.join(v)+'.')
    return '\n'.join(text)


def fulltext():
    d=source();uids=set(d['refs'].tolist());seen=set()
    for uid,cut,doc,ref,body in originals():
        key=digest([str(ref),doc['content'],int(doc['ts']),doc['title'],signature(body)])
        assert key in uids
        if key not in seen:
            yield key,dict(ts=int(doc['ts']),issuer=doc['issuer'],title=doc['title'],group=doc['stream'],
                           body=body,sha=signature(body),id=str(ref),edition=NARRATIVE,cost=1)
            seen.add(key)
    assert seen==uids


def eligible(row):
    return not row['related']and not row['origin'].startswith('body:')and ' + 'not in row['code']


def supplemental(t,i,d,g,books):
    origin=int(d['start'][i]);end=int(d['end'][i]);cut=int(d['times'][i])
    for region,look in books.items():
        key=look.get(str(cut))
        if not key or not key[-1]:continue
        doc=forecasts()['documents'][key[-1]]
        assert doc['ts']<cut
        body=render(doc,origin,end)
        if not body:continue
        yield dict(ts=doc['ts'],issuer=region,title=doc['title'],group=MAIN,body=body,sha=signature(body),
               id=doc['uid'],edition=STRUCTURED,cost=1)
    for j,r in g:
        if r['time'][i]<=0:continue
        a=card(t,i,j)
        yield dict(ts=a['ts'],issuer=a['code'],title=a['title'],group=r['group'],
            body=a['text'],sha=a['content'],id=a['id'],edition=STRUCTURED,cost=int(r['cost']))


def public(t):
    d=data(t);n=len(d['ids']);q=source();g=[(j,r)for j,r in enumerate(published(t))if eligible(r)]
    events=[];index={};region=forecasts()['lookup'];views=layout(t)
    books={k:region[k]for k in sorted(set(locations(t))&set(region))}
    for i in range(n):
        rows=[]
        if d['source'][i]!='support':
            for j in views[i]:rows.append(str(q['refs'][j]))
            for doc in supplemental(t,i,d,g,books):
                assert 0<doc['ts']<d['times'][i]
                key=digest([doc['id'],doc['sha'],doc['ts'],doc['group']])
                if key in index:assert index[key]==doc
                index[key]=doc
                rows.append(key)
        events.append(list(dict.fromkeys(rows)))
    return dict(ids=d['ids'].tolist(),links=events,extra=index)


def cfg():
    return dict(archive=sha(SIGN),source=sha(POINTS),feeds=sha(LIST),prior=sha(SETUP),
          code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),
          deps=[sha(Path(v.__file__))for v in (value_speechbank,value_transit,value_vintages,value_brief)])


def writefile(name,d):
    b=json.dumps(d,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()
    f=STORE/(name+'.gz')
    if f.is_file():assert gzip.decompress(f.read_bytes())==b
    else:save(f,gzip.compress(b,compresslevel=2,mtime=0))
    return sha(f)


def build():
    tic=monotonic();params=cfg()
    if SIGNAL.exists():
        for t in TASKS:readout(t)
        return
    assert not (OUT/'frozen.json').exists()
    STORE.mkdir(parents=True,exist_ok=True)
    files={};audit=[]
    for k in [NARRATIVE,*TASKS]:
        f=HOME/'documents'/(k+'.json')
        path=STORE/(k+'.gz')
        if not f.exists():
            docs=dict(fulltext())if k==NARRATIVE else public(k)
            n=len(docs)if k==NARRATIVE else len(docs['extra'])
            publish(f,dict(cfg=params,task=k,n=n,output=writefile(k,docs),utc=utc()))
            del docs
        r=read(f)
        assert r['cfg']==params and r['output']==sha(path)
        files[k]=sha(f);audit.append([k,r['n']])
        print(utc(),k,r['n'],round(monotonic()-tic,1),flush=True)
    publish(SIGNAL,dict(cfg=params,files=files,counts=audit,utc=utc(),seconds=monotonic()-tic))


@lru_cache(10)
def readout(t):
    path=STORE/(t+'.gz');flag=HOME/'documents'/(t+'.json')
    d=read(flag);s=read(SIGNAL)
    assert d['cfg']==s['cfg']==cfg()and s['files'][t]==sha(flag)and d['output']==sha(path)
    result_=json.loads(gzip.decompress(path.read_bytes()))
    if t in TASKS:np.testing.assert_array_equal(result_['ids'],data(t)['ids'])
    return result_


def live(t,i):
    d=readout(t);all_=readout(NARRATIVE)
    r=data(t)
    for key in d['links'][i]:
        doc=all_[key]if key in all_ else d['extra'][key]
        assert 0<doc['ts']<r['times'][i]and doc['cost']>0
        yield key,doc


if __name__=='__main__':
    ArgumentParser().parse_args()
    build()
