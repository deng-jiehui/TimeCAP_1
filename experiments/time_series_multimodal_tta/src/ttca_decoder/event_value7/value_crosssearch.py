"""Search report descriptions, show the real results, and require an explicit choice or a stop."""
from value_crossconfirm import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,WORK,BANK,BULLETIN,LIVE,SERIES,PANEL,scope,calendar,
    TRAINED,MISPAIRED,AVERAGE,AXES,UNIT,K,RIDGE,stop,panel,receipt,eligible,aligned,archive,
    estimates,inputs,regions,SPEC,combine,prior,TRAIN,EARLY,CLOSE,batches,subset_,possible,
    pay,amounts,accepted,MAXIMUM,TOL,ENOUGH,PRIMARY,PRIOR,COMP,REDACT,ALWAYS,starting,strict,mark,
    freeze,metadata,review_calibration,evaluate,reserve,result,pick,write,request,REVISION,SYSTEM,LIMIT,
    storage,vi,META,signature,re,TOPIC,TEXT,FIRST,PAID,HIDDEN,MOVED,MOTIVE,plan,jobs_path,done_path,clean,
    prepare,question,fixed,LEVELS,FACTOR,BOTH,NO_TOPIC,NO_WORD,NEITHER,SHUFFLED,FLIPPED,Counter,
    control,normal,shift,fit_step,initial,ROUTES,OBSERVED,query,canon,order,SUMMARY,run,credit,witnesses)
import value_crosscredit,value_casequestions,value_gaugeask
from value_crossproposal import (TOPICS,FINAL,TOKENS,display,intro,sources_,interpreted,executed,
    code,cleanse,nearest,re as regex)
import value_crossproposal
from value_crossconfirm import (DIRECTORY,CLOSED,STATS,EXTRA,SCHEME,chosen,answers,statistical,supported)
import value_crossconfirm

ASKED=DIRECTORY/'phrases.json'
RESOLVED=DIRECTORY/'results.json'
ISSUED=DIRECTORY/'orders.json'
STEPS=DIRECTORY/'choice'
TAG='cross_report_feedback'
TITLE='automatic_text'
TERMS='terms_only'
DEPTH=3
OUTCOMES=tuple(SCHEME)+(TITLE,TERMS)


def config():
    return dict(code=sha(Path(__file__)),archive=sha(SUMMARY),header=sha(CLOSED),seed=SEED,
       seeds=list(SEEDS),model=REVISION,top_p=1.,temperature=0.,limit=LIMIT,system=digest(SYSTEM),
       replies=sha(done_path(DIRECTORY,TEXT)),retriever=vi.EMB.name,depth=DEPTH,
       scheme={k:list(v)for k,v in SCHEME.items()},controls=[TITLE,TERMS],
       modules=[sha(Path(m.__file__))for m in (value_crossproposal,value_crossconfirm,value_crosscredit)])


def texts():
    heads={(r['t'],r['slot'],r['arm']):r for r in chosen()}
    raw=answers(TEXT)
    for t in TASKS:
        for slot,p in plan(t).items():
            for k,(goal,feedback)in SCHEME.items():
                r=heads[t,int(slot),goal]
                j,e=r['who'],r['event']
                answer=raw[t][slot].get(k,'')if e>=0 else ''
                status,phrase=clean(answer)if answer else ('na','')
                yield dict(t=t,slot=int(slot),**p,arm=k,who=j,event=e,raw=answer,word_status=status,
                           phrase=phrase,feedback=feedback)
                if k!=BOTH:continue
                d=archive(t)
                tag=(d['entities'][j]+' '+d['events'][e])if e>=0 else ''
                trimmed=cleanse(phrase,d['keys'])if phrase else ''
                for arm,query_ in ((TITLE,tag),(TERMS,trimmed)):
                    yield dict(t=t,slot=int(slot),**p,arm=arm,who=j,event=e,raw=answer,
                         word_status='ok'if query_ else 'na',phrase=query_,feedback=feedback)


@lru_cache(1)
def phrases():
    cfg=config()
    if not ASKED.exists():
        rows=list(texts())
        publish(ASKED,dict(cfg=cfg,rows=rows,key=digest(rows),table=table(ASKED.with_suffix('.csv'),rows)))
    note=read(ASKED)
    assert note['cfg']==cfg and note['key']==digest(note['rows'])
    return note['rows']


def evidence(k):return 'Source: '+k


def terms(rows):
    strings=set()
    for r in rows:
        if not r['phrase']:continue
        strings.add(query(r['phrase'],0))
        strings.update(evidence(v)for v in archive(r['t'])['label'])
    return sorted(strings)


def context(rows):
    return config()|dict(words=digest(rows),embedding=digest(terms(rows)))


def embed(physical):
    assert physical in (0,1)
    rows=phrases()
    with storage():vi.ingest(TAG,terms(rows),physical,context(rows))


def rank(d,text,vec,valid):
    i=code(text,d['keys'])
    if not text:return -1,[]
    scores=np.stack([vec[signature(evidence(v))]for v in d['label']])@vec[signature(query(text,0))].astype(float)
    ids=np.flatnonzero(valid)
    if not len(ids):return i,[]
    assert np.isfinite(scores).all()
    return i,order(scores,ids,{i}if i>=0 else set())[:DEPTH].astype(int).tolist()


def search(r,vec):
    d=archive(r['t']);h=credit(r['t']);j,e=r['who'],r['event']
    if e<0 or not r['phrase']:return r|dict(named=-1,offered=[],supported=False)
    valid=h['usable'][:,j,e]
    i,choices=rank(d,r['phrase'],vec,valid)
    assert all(valid[m]for m in choices)
    return r|dict(named=i,offered=choices,supported=bool(i>=0 and valid[i]))


@lru_cache(1)
def offered():
    rows=phrases();path=META/(TAG+'.json')
    spec=context(rows)|dict(file=sha(path))
    if not RESOLVED.exists():
        assert read(path)['spec']['training']==context(rows)
        with storage():vec=vi.check_vectors(terms(rows),path)
        options=[search(r,vec)for r in rows]
        publish(RESOLVED,dict(cfg=spec,rows=options,key=digest(options),table=table(RESOLVED.with_suffix('.csv'),options)))
    a=read(RESOLVED)
    assert a['cfg']==spec and a['key']==digest(a['rows'])
    return a['rows']


def prompt(r):
    t=r['t'];d=archive(t);h=credit(t)
    j,k=r['who'],r['event'];who=r['offered']
    scores=display(1000.*h['mean'][:,j,k],h['usable'][:,j,k],r['feedback'])
    # Never show an unavailable item's result as if it answered the question.
    # The final choice is blinded to the original phrase to isolate changes in the returned material.
    out=intro(t,r)+['External event: '+d['entities'][j]+' '+d['events'][k]+'.',
        'These are actual search matches for CURRENT sources. A match may be a different object '
        'than your original search. Decide whether to authorize the source as printed here. '
        'The last value is its earlier probability gain over the event frequency per thousand dates. '
        'Positive is better. A question mark hides it.']
    if LIVE in d['kind']:out.append('OBS_ is an observation, an unprefixed entry is an issued forecast.')
    for m,i in enumerate(who):
        out.append(f'{chr(65+m)}: {d["keys"][i]} {d["label"][i]} | {scores[i]}')
    out.append('Choose only one listed letter or STOP if none is defensible. Do not explain.')
    return '\n'.join(out)


def jobs():
    batch={t:{}for t in TASKS}
    for r in offered():
        d=batch[r['t']].setdefault(str(r['slot']),{})
        if r['offered']:d[r['arm']]=prompt(r)
    return batch


def spec():return config()|dict(offers=sha(RESOLVED),arms=list(OUTCOMES))


def launch(physical=None,only=False):
    p=jobs_path(STEPS,TEXT);cfg=spec()
    a=prepare(STEPS,TEXT,cfg,jobs)
    h=read(p)
    print(utc(),h['size'],h['distinct'],h['longest'],flush=True)
    if not only:return write(done_path(STEPS,TEXT),p,a,cfg,physical)


def parse(text,offered):
    if not offered:return 'na',-1
    s=text.strip().strip('`"').strip('. ').upper()
    if s=='STOP':return 'stop',-1
    if len(s)==1 and 0<=ord(s)-65<len(offered):return 'ok',offered[ord(s)-65]
    return 'invalid',-1


@lru_cache(1)
def orders():
    cfg=spec()|dict(accepted=sha(done_path(STEPS,TEXT)))
    if not ISSUED.exists():
        answers_=launch()
        rows=[]
        for v in offered():
            raw=answers_[v['t']][str(v['slot'])].get(v['arm'],'')
            status,i=parse(raw,v['offered'])
            rows.append(v|dict(reply=raw,status=status,source=i))
        publish(ISSUED,dict(cfg=cfg,rows=rows,key=digest(rows),table=table(ISSUED.with_suffix('.csv'),rows)))
    m=read(ISSUED)
    assert m['cfg']==cfg and m['key']==digest(m['rows'])
    return m['rows']


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=('inputs','embed','prepare','select','finish'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.stage in ('embed','select'):
        # Loader verifies visible RTX 3090 and UUID before loading, physical 0/1, logical 2/3.
        assert a.physical is not None
        if a.stage=='embed':embed(a.physical)
        else:launch(a.physical)
    elif a.stage=='inputs':print(utc(),Counter((r['arm'],r['word_status'])for r in phrases()))
    elif a.stage=='prepare':launch(only=True)
    else:print(utc(),Counter((r['arm'],r['status'])for r in orders()))
