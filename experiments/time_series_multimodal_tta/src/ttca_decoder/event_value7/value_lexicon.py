"""Time-scoped terms that can be searched in a single released article, forecast or event report.

An issuer advertises a set of words, not a current answer. Every numerical descriptor is defined
using only an early training prefix. The returned document, and its issuance time, stay auditable.
"""
from value_immediate import (ROOT,OUT,SEED,SEEDS,TASKS,Path,read,sha,publish,table,np,ArgumentParser,
      monotonic,utc,data,digest,DAY,lru_cache,Counter,defaultdict,SETUP,CACHE,save_npz,fixed,SPEC,training,vote,
      stats,state,previous,history,controls,posterior,limit,clean,signature,eligible,moved,reach,BOUND,
      absent,strict,freeze,review_calibration,pick,result,snapshot,delivery,LAYER,GUIDE,WITNESS,TERM,WEEKLY,
      PATCH,DRAIN,BULLETIN,SERIES,SLICE,MIN,EPS,STAGES,DEPLOY,document,DONE,catalogue,query,
      BOOK,STYLES,BASIC,RIDGE,NORM,CONTEXT,DURATION,mark as sensors,load,changes,bounded)
from value_dispatches import open_archive,marker as tab,load as opened,ids as pointers
from value_boardtext import LABEL as BOARD
from value_broadcast import NOTE as RAW,load as outlook,AIR,fields,FOOT,hours
from value_proceeds import outcomes,KEYS,periods
from value_dissent import prior,FOLLOW,BILLS,performance,KEYS_
from value_immediate import normal,centered,score,previous_indices
from value_rehearse import current
from value_casebook import CONTRACT,frequency
from contextlib import closing
import re,value_broadcast,value_dispatches,value_transit
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

HOME=OUT/'discovery/lexicon'
END=HOME/'complete.json'
MINIMUM=6
MAXIMUM=96
HOUR=3600
STATION='terminal'
ARTICLE='article'
VIEW='record'
LEVELS=(.25,.75)
MEASURES=('normal','strict','excerpt','length')
EXCLUDE=set(ENGLISH_STOP_WORDS)|set('utc est edt cdt pst pdt cst gmt zulu thu tue wed fri mon sun sat monday tuesday wednesday thursday friday saturday sunday dec feb aug apr jan sep mar nov jun jul oct september july august october december november january february march april june yesterday monday january june today tomorrow thursday'.split())


def terms(text):
    return {v for v in re.findall('[a-z]{3,}',str(text).lower())if v not in EXCLUDE}


def frequent(seq,ix):
    count=Counter(w for i in ix if seq[i] is not None for w in seq[i])
    return [w for w,n in sorted(count.items(),key=lambda item:(-item[1],item[0]))if n>=MINIMUM][:MAXIMUM]


def frame(tokens,vocab):
    x=np.full((len(tokens),len(vocab)),np.nan)
    for i,codes in enumerate(tokens):
        if codes is not None:x[i]=[float(w in codes)for w in vocab]
    return x


def report(kind,title,code,service,clock,refs,tokens,channels,**info):
    if not tokens:return None
    assert all(x.shape==(len(clock),len(tokens))for x in channels.values())
    assert len(set(tokens))==len(tokens)
    assert len(clock)==len(refs)
    assert np.all(np.asarray([(bool(s))for s in refs])==(clock>0))
    assert not any(np.isfinite(x[clock==0]).any()for x in channels.values())
    return dict(kind=kind,title=title,code=code,service=service,clock=clock,links=np.array(refs),
                tokens=tokens,channels=channels,**info)


def constraints(r,a,b,version):
    if not r:return None
    # An empty set can inform the decision only when the *publisher* supplied a covering document.
    x=defaultdict(float);valid=False
    for g in r['groups']:
        lo=max(a,g['a']);hi=min(b,g['b'])
        if lo>=hi:continue
        if version=='excerpt'and (g['kind']=='initial'or not a<=g['a']<b):continue
        valid=True
        weight=min(1.,(hi-lo)/(b-a)) if version=='length'else 1.
        for k,v in fields(g['body']):
            key=v+' ('+k+')'
            x[key]=max(x[key],weight)
    if not valid:return None
    return dict(x)


def terminal(t,u,ix):
    for port in AIR.get(t,()):
        src=outlook(port);origin=u['times']
        clock=np.array([r['ts']if r else 0 for r in src])
        refs=[r['sha']if r else ''for r in src]
        channels={};vocab=[]
        for method in MEASURES:
            left=u['start']if method=='strict'else origin
            items=[constraints(r,int(a),int(a)+DAY,method)for a,r in zip(left,src,strict=True)]
            if method=='normal':vocab=frequent(items,ix)
            x=frame(items,vocab)
            if method=='length':
                for i,row in enumerate(items):
                    if row is not None:x[i]=[row.get(w,0.)for w in vocab]
            channels[method]=x
        yield report(STATION,'NWS '+port+' terminal weather outlook next 24 hours',port,
            'terminal forecast',clock,refs,vocab,channels)


def documents(t,u,ix):
    # The selection of the newest available edition is made without searching future statistics.
    for library in ('base',BOARD):
        by=defaultdict(dict)
        m=opened(library)
        with closing(open_archive(library))as db:
            for i,(uid,cut)in enumerate(zip(u['ids'],u['times'],strict=True)):
                if uid not in m['lookup']:continue
                entries=[int(q)for q in pointers(m,uid,cut)]
                if not entries:continue
                items=db.execute('SELECT rowid,published,channel,publisher,identity FROM releases '
                        'WHERE part=0 AND rowid IN ('+','.join('?'for _ in entries)+') ORDER BY published DESC,identity',entries)
                for j,ts,channel,issuer,identity in items:
                    if channel=='taf':continue
                    if i in by[channel,issuer]:continue
                    assert 0<ts<cut
                    raw=db.execute('SELECT title,body FROM articles WHERE rowid=?',(j,)).fetchone()
                    by[channel,issuer][i]=(ts,identity,j,terms(raw[1]),terms(raw[0]))
        for (g,w),rows in sorted(by.items()):
            if sum(i in rows for i in ix)<MIN:continue
            values=[rows.get(j,(0,'',-1,None,None))for j in range(len(u['ids']))]
            stamps,refs,rowid,words,head=zip(*values,strict=True)
            vocab=frequent(words,ix)
            x=frame(words,vocab)
            yield report(ARTICLE,w+' '+g+' newest released article',w,g,np.array(stamps),refs,vocab,
               dict(normal=x,excerpt=frame(head,vocab)),db=library,numbers=list(rowid))


def readings(t,u,ix):
    for j,d in enumerate(catalogue(t)):
        if d['related']or d['origin'].startswith('body:'):continue
        values=[];names=[];description=[]
        for column,v in enumerate(d['x'].T):
            w=v[ix];valid=np.isfinite(w);w=w[valid]
            if len(w)<MIN:continue
            a,b=np.quantile(w,LEVELS)
            for x,side,flag in [(a,'low',v<=a),(b,'high',v>=b)]:
                count=int(flag[ix].sum())
                if min(count,len(w)-count)<MINIMUM:continue
                values.append(np.where(np.isfinite(v),flag,np.nan))
                names.append(side+' '+d['fields'][column])
                description.append([column,side,float(x)])
        if not names:continue
        yield report(VIEW,d['title'],d['code'],d['group'],d['time'],list(d['receipt']),names,
                dict(normal=np.column_stack(values)),slot=j,tests=description)


def build(t):
    tic=monotonic();h,z=history(t,'fit');u=data(t)
    ix=h['ix']
    assert max(u['end'][ix])<limit(t,'fit')
    store={};rows=[];reporting=[]
    for function in (terminal,documents,readings):
        for r in function(t,u,ix):
            if not r:continue
            seen=r['clock']>0
            assert (r['clock'][seen]<u['times'][seen]).all()
            assert np.all(u['source'][u['times']==0]=='support')and not np.any(seen[u['times']==0])
            j=len(rows)
            for key in ('clock','links'):store[f'{j}.{key}']=r.pop(key)
            layouts=r.pop('channels')
            for channel,x in layouts.items():store[f'{j}.{channel}']=x
            r['modes']=list(layouts);rows.append(r)
            reporting.append(dict(task=t,receipt=j,kind=r['kind'],title=r['title'],code=r['code'],
                         size=len(r['tokens']),documents=int(np.sum(store[f'{j}.clock']>0))))
    return store,rows,reporting,monotonic()-tic


def settings():
    return dict(code=sha(Path(__file__)),seed=SEED,source=sha(SETUP),helper=[sha(Path(m.__file__))
             for m in (value_broadcast,value_dispatches,value_transit)],markets=sha(DONE),raw=sha(RAW),
             words=[sha(tab(i))for i in ('base',BOARD)],levels=list(LEVELS),minimum=MINIMUM,maximum=MAXIMUM)


# Three legacy packs used the strictly stronger assertion that even absent rows had a clock.
# Their headers are retained in place. Accept them only for inputs without an empty clock.
EARLIER='640b326cb857f06144052fd01ceaa6e69b6c1e7fb26e54fad6e368923ed6a960'


def compatible(t,cfg,stored):
    return stored==cfg or (np.min(data(t)['times'])>0 and stored==dict(cfg,code=EARLIER))


def make():
    tic=monotonic();cfg=settings()
    if END.exists():
        for t in TASKS:library(t)
        return
    assert not (OUT/'frozen.json').is_file()
    files={};reports=[]
    for t in TASKS:
        note=HOME/(t+'.json');file=note.with_suffix('.npz')
        if not note.exists():
            x,rows,report_,elapsed=build(t)
            if not file.exists():save_npz(file,**x)
            else:
                with np.load(file,allow_pickle=False)as f:
                    for k in x:np.testing.assert_array_equal(x[k],f[k])
            publish(note,dict(cfg=cfg,rows=rows,summary=report_,file=sha(file),seconds=elapsed,utc=utc()))
        q=read(note)
        assert compatible(t,cfg,q['cfg']) and sha(file)==q['file']
        files[t]=sha(note);reports.extend(q['summary'])
        print(utc(),t,len(q['rows']),sum(len(r['tokens'])for r in q['rows']),round(monotonic()-tic,1))
    publish(END,dict(cfg=cfg,files=files,report=table(END.with_suffix('.csv'),reports),utc=utc(),seconds=monotonic()-tic))


@lru_cache(7)
def library(t):
    m=read(END);n=HOME/(t+'.json');f=n.with_suffix('.npz');q=read(n)
    assert settings()==m['cfg']and compatible(t,m['cfg'],q['cfg'])and sha(n)==m['files'][t]and sha(f)==q['file']
    with np.load(f,allow_pickle=False)as src:
        return [r|{k:src[f'{j}.{k}']for k in ['clock','links',*r['modes']]}for j,r in enumerate(q['rows'])]


if __name__=='__main__':ArgumentParser().parse_args();make()
