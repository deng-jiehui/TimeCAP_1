"""A second free question after seeing which of the first attempts could actually be checked and helped."""
from value_boundaryunits import (SEED,SEEDS,TASKS,SPEC,SETUP,OUT,np,sha,read,Path,publish,table,utc,DAY,
    monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,data,save_npz,informative,ROOT,state,
    MAXLEN,OBSERVER,REFERENCE,CLOCKS,PHASES,EARLY,TRAIN,CLOSE,FITSTAGES,PRIOR,PRIMARY,CLOUD,ROUTES,base,
    MAXIMUM,TOL,EPSILON,ENOUGH,UNIT,REGULARIZATION,cutoff,start,result,note,INDEPENDENT,COMBINED,UNIQUE,
    TITLE,training,stats,vote,moved,posterior,coefficient,passage,score,correct,bids,possible,FIX,PURCHASE,
    weights,value,signature,normalize,query,storage,vi,META,CONTRACT,frequency,fixed,AREA,INDEX,registry,
    marker,vectors,matrix,locations,assignments,book,history,slice_,disclosed,VERSIONS,write,
    SYSTEM,REVISION,LIMIT,request,clean,verify,READY,IDLE,embed,embeddings,receipt,FIRST,WORDS,STEPS,
    FRONT,DISPLAY,EXTRACT,REFORM,FACTUAL,HIDDEN,BACKWARD,decode,current,opportunity,history_costs,spread,
    samples,evidence,context,series,folder,file,examples,rephrase,initial,merge,text,label,lexicon,
    POINTS,VERTICAL,alias,conflict,compatible,lookup,choose,find,load,issued,bound)
from value_boundarystream import restore,patch,MAIN,AUX,SPACE
import value_boundaryunits,value_boundaryask,value_boundarystream,value_seek

SECOND=AREA/'adapt'
OUTCOMES=(FACTUAL,HIDDEN,BACKWARD)
FRESH='proposal'
TERMS='keyword'
REPLAY='actual'
SHARDS=(0,1)
DEMAND=('Refine your earlier proposed search according to settled search outcomes, including failures to '
 'obtain the requested measure. The archive supplies only the described fields. Choose one specific '
 'verifiable fact with incremental benefit beyond the current forecast. You may choose a different '
 'measure or site and use your own words. Preserve the exact instrument or location, statistic and '
 'aggregation. Prefer gains in both periods without net harm. If no useful improvement is likely '
 'or the evidence cannot be obtained, output STOP to keep the current forecast at zero cost. '
 'Return only STOP or a single English search topic of 4 to 18 words. No answer, numbers from the '
 'future, or explanation.')


def dest(s,k):return SECOND/s/(k+'.json')


def actual(t):
    # Settle every allocated request. Unavailable, abstained and unrelated requests receive zero update.
    if not registry()[t]:return []
    h=history(t,TRAIN)
    rows=[];index={int(i):j for j,i in enumerate(h['ix'])}
    for k,plans in bound(TRAIN)[t].items():
        x=examples(TRAIN)[t][k]
        j=index[int(k)]
        assert h['paid'][j]and str(h['ids'][j])==x['id']and h['clocks'][j]==x['cut']
        assert x['last']<x['cut']<h['end'][j]
        for name,d in plans.items():
            c=d['term'];ok=bool(d['yes']and c>=0 and h['seen'][j,c])
            val=lambda field:float(h[field][j,c])if ok else 0.
            rows.append(dict(arm=name,task=t,id=x['id'],cut=x['cut'],end=int(h['end'][j]),position=j,
                 query=d['query'],address=d['topic'],rejected=d['reason'],found=ok,changed=bool(val('active')),
                 gain=val('brier'),fixed=val('net'),effect=val('sign')))
    return rows


def enrolled():
    a={t:actual(t)for t in TASKS}
    for t,rows in a.items():
        assert len(rows)==len(STEPS)*len(examples(TRAIN)[t])
        assert all(r['end']<min(current(t,CLOSE)['times'])for r in rows)
    return a


def settle(h,w,rows):
    # Agent acts once per date in this arm. Missing offerings don't disappear from the denominator.
    if not rows:return {}
    i=np.array([r['position']for r in rows],int)
    assert len(set(i))==len(rows)and np.all(h['paid'][i])
    gains=np.array([r['gain']for r in rows]);net=np.array([r['fixed']for r in rows])
    v=w[:,i];total=np.maximum(EPSILON,v.sum(-1))
    split=h['paid'].sum()//2
    return dict(n=len(rows),seen=sum(r['found']for r in rows),
        a=v@(gains*(i<split)),b=v@(gains*(i>=split)),gain=(v@gains)/total,
        net=v@net,fix=v@np.maximum(0.,net),harm=v@np.maximum(0.,-net))


def experiences(t,p,rows):
    h=history(t,TRAIN);w=weights(p,h['p'])
    return {name:settle(h,w,[r for r in rows if r['arm']==name]) for name in STEPS}


def payment(summary,j):
    return {k:(float(v[j])if isinstance(v,np.ndarray)else v)for k,v in summary.items()}


def previous(d,prior,mode):
    key='Prior draft'if d['arm']==FIRST else 'Prior keywords'
    proposal='No direct match ('+d['reason']+')'if not d['yes']else 'Maps to '+d['topic']
    summary='Past decisions by this strategy: %d attempts, %d matching observations.'%(prior['n'],prior['seen'])
    if mode!=HIDDEN:
        f=1 if mode==FACTUAL else -1
        fix,harm=prior['fix'],prior['harm']
        if f<0:fix,harm=harm,fix
        summary+=' Gains %+.2f %+.2f; corrected %.1f and spoiled %.1f.'%(f*prior['a'],f*prior['b'],fix,harm)
    return key+' "'+d['query']+'". '+proposal+'. '+summary


def encode(x,mode):
    lines=[previous(x['before'][k],x['actual'][k],mode)for k in STEPS]
    return '\n'.join([*x['intro'],*lines,'Other possible archive searches evaluated on historical dates.',
         *evidence(x['alternatives'],mode),'STOP has gains 0 0, net fixes 0.',DEMAND])


def cases(s,t,a):
    front=examples(s)[t]
    if not front:return {}
    h=disclosed(t,s)
    p=current(t,s)['p'][:,[int(k)for k in front]].mean(0)
    past=experiences(t,p,a);scores=history_costs(h,p)
    units={}
    for j,(k,x)in enumerate(front.items()):
        alternatives=samples(t,h,{k:v[j]for k,v in scores.items()})
        record=dict(id=x['id'],cut=x['cut'],last=int(max(h['end'])),before=bound(s)[t][k],intro=x['intro'],
           actual={k:payment(r,j)for k,r in past.items()},alternatives=alternatives)
        assert record['last']<record['cut']
        units[k]=record
    return units


def config(s):
    assert s in PHASES
    return dict(program=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),phase=s,archive=sha(INDEX),
        previous=[sha(issued(x))for x in (TRAIN,s)],records=[sha(book(x))for x in FITSTAGES],
        cases=[sha(file(x,'cases'))for x in (TRAIN,s)],libraries=[sha(Path(m.__file__))for m in
           (value_boundaryunits,value_boundaryask,value_boundarystream,value_seek)])


def plan(s):
    tic=monotonic();f=dest(s,REPLAY);cfg=config(s)
    if f.exists():learn(s);return
    rows=enrolled()
    entries={t:cases(s,t,rows[t])for t in TASKS}
    publish(f,dict(spec=cfg,entries=entries,hash=digest(entries),utc=utc(),seconds=monotonic()-tic,
           records=table(f.with_suffix('.csv'),sum(rows.values(),[]))))
    print(utc(),s,'resolved',sum(map(len,rows.values())),'proposals',sum(map(len,entries.values())))


@lru_cache(2)
def learn(s):
    f=dest(s,REPLAY)
    a=read(f)
    assert a['spec']==config(s)and a['hash']==digest(a['entries'])and a['records']==sha(f.with_suffix('.csv'))
    return a['entries']


@lru_cache(2)
def allocation(s):
    full={t:{i:{k:encode(x,k)for k in OUTCOMES}for i,x in batch.items()}for t,batch in learn(s).items()}
    keys,index=request(full)
    addresses={key:i%len(SHARDS)for i,key in enumerate(keys)}
    return [{t:{i:{k:q for k,q in plans.items()if addresses[index[t][i][k]]==j}
               for i,plans in batch.items()}for t,batch in full.items()}for j in SHARDS]


def inputs(s,k):
    if k==TERMS:
        return {t:{i:{mode:rephrase(t,r)for mode,r in actions.items()if r['status']==READY}
                     for i,actions in b.items()}for t,b in proposed(s).items()}
    return allocation(s)[k]


def settings(s,k):
    return dict(plans=sha(dest(s,REPLAY)),code=sha(Path(__file__)),stage=k,model=REVISION,system=digest(SYSTEM),
           seed=SEED,limit=LIMIT,temperature=0.,top_p=1.,input=digest(inputs(s,k)))


def answers(s,k):return verify(dest(s,FRESH+str(k)),inputs(s,k),settings(s,k))


def respond(s,k,physical):
    assert k in (*SHARDS,TERMS)and physical in (0,1)
    f=dest(s,FRESH+str(k));cfg=settings(s,k);plans=inputs(s,k)
    if not f.exists():
        shard=k==1
        source,target,location=(MAIN,AUX,SPACE)if shard else (AUX,MAIN,value_seek.ARCHIVE)
        required=set(request(plans)[0])
        if k!=TERMS:assert required.isdisjoint(request(inputs(s,1-k))[0])
        copied=restore(target,[source],required)
        print(utc(),k,len(required),'copied',copied,flush=True)
        with patch.multiple(value_seek,CACHE=target,ARCHIVE=location):write(f,cfg,plans,physical)
    answers(s,k)


@lru_cache(2)
def proposed(s):
    batches=[answers(s,j)for j in SHARDS]
    groups={}
    for t,units in learn(s).items():
        groups[t]={}
        for i in units:
            r={k:decode(q)for batch in batches for k,q in batch[t][i].items()}
            assert set(r)==set(OUTCOMES)and sum(len(b[t][i])for b in batches)==len(r)
            groups[t][i]={k:r[k]for k in OUTCOMES}
    return groups


def approval(s):
    return settings(s,TERMS)|dict(outputs=[sha(dest(s,FRESH+str(k)))for k in (*SHARDS,TERMS)])


def seal(s):
    tic=monotonic();f=dest(s,'accepted')
    if f.exists():final(s);return
    a=merge(proposed(s),answers(s,TERMS))
    rows=[dict(task=t,position=i,arm=k,**q)for t,b in a.items()for i,v in b.items()for k,q in v.items()]
    publish(f,dict(spec=approval(s),entries=a,hash=digest(a),table=table(f.with_suffix('.csv'),rows),
             utc=utc(),seconds=monotonic()-tic))
    print(utc(),s,dict(Counter((x['arm'],x['action'])for x in rows)))


@lru_cache(2)
def final(s):
    f=dest(s,'accepted');m=read(f)
    assert m['spec']==approval(s)and m['hash']==digest(m['entries'])and sha(f.with_suffix('.csv'))==m['table']
    return m['entries']


def handle(s):return 'daily_questions_'+s+'_revision'


def certificate2(s):return dest(s,'quantity')


@lru_cache(2)
def decisions(s):return load(dest(s,'accepted'),handle(s),certificate2(s))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('phase',choices=PHASES)
    p.add_argument('step',choices=('plan','seal','embed','resolve',TERMS,'0','1'))
    p.add_argument('--physical',type=int,choices=(0,1));a=p.parse_args();s=a.phase;k=a.step
    if k=='plan':plan(s)
    elif k in ('0','1',TERMS):respond(s,k if k==TERMS else int(k),a.physical)
    elif k=='seal':seal(s)
    elif k=='embed':embed(handle(s),dest(s,'accepted'),final(s),a.physical)
    else:
        f=dest(s,'accepted')
        find(f,handle(s),final(s),embeddings(handle(s),f,final(s)),certificate2(s),a.physical)
