"""Revise a verifiable event, then write a search for a potentially different source."""
from value_crosscredit import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,WORK,BANK,BULLETIN,LIVE,SERIES,PANEL,scope,calendar,
    TRAINED,MISPAIRED,AVERAGE,AXES,UNIT,K,RIDGE,stop,panel,receipt,eligible,aligned,archive,
    estimates,inputs,regions,SPEC,combine,prior,TRAIN,EARLY,CLOSE,batches,subset_,possible,
    pay,amounts,accepted,MAXIMUM,TOL,ENOUGH,PRIMARY,PRIOR,COMP,REDACT,ALWAYS,starting,strict,mark,
    freeze,metadata,review_calibration,evaluate,reserve,result,pick,write,request,REVISION,SYSTEM,LIMIT,
    storage,vi,META,signature,re,TOPIC,TEXT,FIRST,PAID,HIDDEN,MOVED,MOTIVE,plan,jobs_path,done_path,clean,
    prepare,question,fixed,LEVELS,FACTOR,BOTH,NO_TOPIC,NO_WORD,NEITHER,SHUFFLED,FLIPPED,Counter,
    control,normal,shift,fit_step,initial,ROUTES,OBSERVED,query,canon,order,SUMMARY,run,credit,witnesses)
import value_crosscredit,value_casequestions,value_gaugeask

ROUND=WORK/'proposal'
TOPICS=ROUND/'interpreted.json'
WORDS=ROUND/'generated.json'
FINAL=ROUND/'executed.json'
TAG='cross_report_topic'
SECOND='cross_report_source'
SOURCE='original'
AGO='past'
BASIC='topic'
PLAIN='forecast'
AUTO='automatic'
ASK=('Which one external event could help resolve the forecast? It must be checkable in a later, '
 'independent record. Prioritize an economically or physically plausible proxy. Use only ONE listed '
 'witness code, then a short, free English description of one event at that witness. Copying a '
 'listed event is allowed. No predictions, explanations, numbering or alternatives. '
 'Use 2-16 words total or STOP if no defensible event.')
FIND=('Write ONE search for a current report that could predict this external event. A different '
 'reporting source is allowed. Use a single source code as printed below, then free English keywords '
 'describing the source and relevant conditions. Do not repeat the witness code unless it is '
 'the requested source. Do not assert observations or future outcomes. Return 2-16 words or STOP.')
SENTINEL='unavailable'
TOKENS=re.compile(r'[A-Za-z0-9]+(?:_[A-Za-z0-9]+)*')
INFO=('Evidence learned from older dates only. A missed request is worth zero. '
      'The decision system can leave the forecast unchanged and never buy any report.')


def display(scores,valid,mode):
    x=np.asarray(scores,float);mask=np.asarray(valid,bool)
    assert x.shape==mask.shape and mode in LEVELS
    values=x[mask]
    if mode==MOVED:values=np.roll(values,len(values)//2)
    out=np.full(x.shape,'-',dtype='U10')
    out[mask]='?'if mode==HIDDEN else [f'{q:+.1f}'for q in values]
    return out


def previous():
    return {(x['t'],str(x['slot'])):x for x in initial()}


def intro(t,r):
    a,b=(SPEC[t]['classes'][r[k]]for k in ('a','b'))
    return [question(t),f'Consider "{b}" against "{a}".',MOTIVE[r['aim']],
        'Already known: '+', '.join(fixed(t))+'.',INFO]


def topics_(t,r,old,mode):
    d=archive(t);h=credit(t)
    a,b=r['a'],r['b']
    valid=h['valid']&h['usable'].any(0)
    scores=display(100.*h['corr'][:,:,a,b],valid,mode)
    lines=intro(t,r)+['Your earlier draft: '+(old['topic']or old['topic_status'])+'.',
        'Earlier intended source: '+(old['x']or old['word_status'])+'.',
        'Each row is a possible verification record followed by historical correlations x100. '
        'A positive value supports the first outcome when the event occurs, a negative value supports '
        'the second. Large magnitudes may be informative either way. A dash lacks paired evidence, '
        'a question mark hides the score. Do not assume geographic proximity ensures coverage.',
        'Recorded events in column order: '+' / '.join(d['events'])+'.']
    for name,meaning,row in zip(d['entities'],d['meaning'],scores):
        lines.append(str(name)+' '+str(meaning)+' | '+' '.join(row))
    return '\n'.join([*lines,ASK])


def sources_(t,r,j,k,mode):
    d=archive(t);h=credit(t)
    allowed=h['usable'][:,j,k]
    amount=h['support'][:,j,k]
    scores=display(1000.*h['mean'][:,j,k],allowed,mode)
    lines=intro(t,r)+['Event to anticipate: '+d['entities'][j]+' '+d['events'][k]+'.',
           'Current archive: '+str(d['about'])+'.']
    if LIVE in d['kind']:
        lines.append('Codes starting OBS_ name recent observations, other codes are issued forecasts.')
    lines+=['Rows give source code, description, number of earlier verified predictions, then '
        'improvement over the event frequency in probability loss per 1000 dates. Positive is better. '
        'A question mark hides the gain. A dash means insufficient history, avoid that entry. '
        'No missing report will be replaced.']
    for name,meaning,n,v in zip(d['keys'],d['label'],amount,scores):
        lines.append(str(name)+' '+str(meaning)+' | '+str(n)+' '+v)
    return '\n'.join([*lines,FIND])


def jobs(step):
    batch={t:{}for t in TASKS}
    if step==TOPIC:old=previous()
    else:index={(r['t'],r['slot'],r['arm']):r for r in interpreted()}
    for t in TASKS:
        for i,r in plan(t).items():
            if step==TOPIC:d={k:topics_(t,r,old[t,i],k)for k in LEVELS}
            else:
                d={}
                for k,(a,b)in FACTOR.items():
                    item=index[t,int(i),a]
                    if item['event']>=0:
                        d[k]=sources_(t,r,item['who'],item['event'],b)
            batch[t][i]=d
    return batch


def cfg(step):
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),limit=LIMIT,revision=REVISION,
                top_p=1.,temperature=0.,system=digest(SYSTEM),draft=sha(ROUTES),older=sha(SUMMARY),
                question=sha(TOPICS)if step==TEXT else '',feedback={k:list(v)for k,v in FACTOR.items()},
                modules=[sha(Path(a.__file__))for a in (value_crosscredit,value_casequestions,value_gaugeask)])


def stage(step):
    run()
    d=prepare(ROUND,step,cfg(step),lambda:jobs(step))
    f=jobs_path(ROUND,step);p=read(f)
    print(utc(),step,p['size'],p['distinct'],p['longest'],flush=True)
    return d


@lru_cache(4)
def answers(step,physical=None):
    d=stage(step)
    return write(done_path(ROUND,step),jobs_path(ROUND,step),d,cfg(step),physical)


def code(text,keys):
    # Exact identifiers take priority. Multiple named sources never authorize picking one arbitrarily.
    tokens=set(TOKENS.findall(text.upper()))
    hits=[i for i,key in enumerate(keys)if key.upper()in tokens]
    return hits[0]if len(hits)==1 else (-2 if hits else -1)


def cleanse(text,names):
    return ' '.join(w for w in text.split()if code(w,names)<0)


def sentence(r):
    t=r['t']
    return question(t)+' '+SPEC[t]['classes'][r['b']]


def targets(rows,step):
    pool=set()
    for r in rows:
        d=archive(r['t'])
        if step==TOPIC:
            pool.update('Recorded outcome: '+v for v in d['events'])
            pool.update('Source: '+v for v in d['meaning'])
            for v in (r['topic'],sentence(r)):
                if not v:continue
                pool.add(query(v,0));pool.add(query(cleanse(v,d['entities'])or v,1))
        else:
            pool.update('Source: '+v for v in d['label'])
            for s in ('phrase','topic'):
                if r[s]:pool.add(query(r[s],0))
            pool.add(query(sentence(r),0))
    return sorted(pool)


def blueprint(rows,step):
    return cfg(step)|dict(data=digest(rows),terms=digest(targets(rows,step)),v=vi.EMB.name)


def encode(rows,step,physical):
    assert physical in (0,1)
    # Physical RTX 3090 0/1 -> logical 2/3. Verified by the shared loader before any embedding call.
    with storage():vi.ingest(TAG if step==TOPIC else SECOND,targets(rows,step),physical,blueprint(rows,step))


def vectors(rows,step):
    f=META/((TAG if step==TOPIC else SECOND)+'.json')
    assert read(f)['spec']['training']==blueprint(rows,step)
    with storage():return vi.check_vectors(targets(rows,step),f)


def nearest(values,query_,vec,index):
    label=('Source: ','Recorded outcome: ')[index]
    q=vec[signature(query(query_,index))].astype(float)
    a=np.stack([vec[signature(label+v)]for v in values])@q
    assert np.isfinite(a).all()
    return int(np.argmax(a))


def topic_rows():
    q=answers(TOPIC)
    rows=[]
    for t in TASKS:
        for i,r in plan(t).items():
            for k in LEVELS:
                ok,v=clean(q[t][i][k])
                rows.append(dict(t=t,slot=int(i),arm=k,**r,topic=v,topic_status=ok))
    return rows


def resolve(r,vec):
    t=r['t'];d=archive(t)
    def link(v):
        if not v:return -1,-1,False,False
        j=code(v,d['entities'])
        if j==-2:return -1,-1,False,False
        exact=j>=0
        if j<0:j=nearest(d['meaning'],v,vec,0)
        s=cleanse(v,d['entities'])or v
        exact_event=[k for k,x in enumerate(d['events'])if canon(x)==canon(s)]
        k=exact_event[0]if exact_event else nearest(d['events'],s,vec,1)
        return j,k,exact,bool(exact_event)
    j,k,known,literal=link(r['topic'])
    a,b,_,_=link(sentence(r))
    return r|dict(who=j,event=k,identified=known,literal=literal,auto_who=a,auto_event=b)


def lookup(r,vec):
    t=r['t'];d=archive(t)
    def find(v):
        if not v:return -1,False
        i=code(v,d['keys'])
        if i==-2:return -1,False
        if i>=0:return i,True
        return nearest(d['label'],v,vec,0),False
    i,exact=find(r['phrase'])
    return r|dict(source=i,exact=exact,title=find(r['topic'])[0],automatic=find(sentence(r))[0])


@lru_cache(1)
def interpreted():
    rows=topic_rows();spec=blueprint(rows,TOPIC)|dict(emb=sha(META/(TAG+'.json')))
    if not TOPICS.exists():
        v=vectors(rows,TOPIC)
        a=[resolve(r,v)for r in rows]
        publish(TOPICS,dict(spec=spec,rows=a,key=digest(a),table=table(TOPICS.with_suffix('.csv'),a)))
    z=read(TOPICS)
    assert z['spec']==spec and z['key']==digest(z['rows'])
    return z['rows']


@lru_cache(1)
def spoken():
    if not WORDS.exists():
        before={(r['t'],r['slot'],r['arm']):r for r in interpreted()}
        output=answers(TEXT)
        rows=[]
        for t in TASKS:
            for i,r in plan(t).items():
                for k,(a,b)in FACTOR.items():
                    head=before[t,int(i),a]
                    raw=output[t][i].get(k,'')if head['event']>=0 else ''
                    ok,s=clean(raw)if raw else ('na','')
                    rows.append(head|dict(arm=k,phrase=s,word_status=ok))
        spec=cfg(TEXT)|dict(outputs=sha(done_path(ROUND,TEXT)))
        publish(WORDS,dict(spec=spec,rows=rows,key=digest(rows),table=table(WORDS.with_suffix('.csv'),rows)))
    x=read(WORDS)
    assert x['spec']==cfg(TEXT)|dict(outputs=sha(done_path(ROUND,TEXT)))and x['key']==digest(x['rows'])
    return x['rows']


@lru_cache(1)
def executed():
    rows=spoken()
    spec=blueprint(rows,TEXT)|dict(emb=sha(META/(SECOND+'.json')))
    if not FINAL.exists():
        v=vectors(rows,TEXT)
        a=[lookup(r,v)for r in rows]
        publish(FINAL,dict(spec=spec,rows=a,key=digest(a),table=table(FINAL.with_suffix('.csv'),a)))
    m=read(FINAL)
    assert m['spec']==spec and m['key']==digest(m['rows'])
    return m['rows']


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('task',choices=('prepare',TOPIC,'topic_vectors','terms',TEXT,'vectors','finish'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args();job=a.task
    if job in (TOPIC,TEXT,'topic_vectors','vectors'):
        assert a.physical is not None
        if job in (TOPIC,TEXT):answers(job,a.physical)
        elif job=='topic_vectors':encode(topic_rows(),TOPIC,a.physical)
        else:encode(spoken(),TEXT,a.physical)
    elif job=='prepare':stage(TOPIC)
    elif job=='terms':
        print(utc(),Counter((r['arm'],r['identified'])for r in interpreted()))
        stage(TEXT)
    else:print(utc(),Counter((r['arm'],r['word_status'],r['exact'])for r in executed()))
