"""One free proposal at a decision time. The same frozen first policy can be replayed on a later date."""
from value_boundaryterms import (SEED,SEEDS,TASKS,SPEC,SETUP,OUT,np,sha,read,Path,publish,table,utc,DAY,
    monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,data,save_npz,informative,ROOT,state,
    MAXLEN,OBSERVER,REFERENCE,CLOCKS,VERTICAL,POINTS,PHASES,EARLY,TRAIN,CLOSE,FITSTAGES,PRIOR,PRIMARY,
    CLOUD,ROUTES,base,metadata,MAXIMUM,TOL,EPSILON,ENOUGH,UNIT,REGULARIZATION,cutoff,start,result,note,
    INDEPENDENT,COMBINED,UNIQUE,TITLE,training,stats,vote,moved,posterior,coefficient,passage,score,
    correct,bids,possible,FIX,PURCHASE,weights,value,signature,normalize,query,storage,vi,META,CONTRACT,
    frequency,fixed,AREA,INDEX,registry,marker,vectors,matrix,locations,assignments,book,history,
    slice_,disclosed,VERSIONS)
from value_seek import w,write,SYSTEM,REVISION,LIMIT,request,clean
from value_recipe import verify
from value_presswriter import READY,IDLE,embed,embeddings,receipt,MAX_QUERY
import value_boundaryterms,value_seek,value_recipe,value_linecredit,value_presswriter,re

FIRST='initial'
WORDS='_words'
STEPS=(FIRST,FIRST+WORDS)
FRONT=AREA/'start'
DISPLAY=5
MIN=2
EXTRACT=('Write one open search topic to resolve the most important uncertainty for this case. '
     'Use a specific location or instrument and one measurable forecast or market event. '
     'You may depart from all examples. Do not invent a published result. Answer only with 4 to 16 '
     'English search words, or STOP if no useful observation can be expected.')
REFORM=('Generate an actual archive keyword search for that topic. Keep the instrument or station, threshold, '
        'statistic and horizon when specified. You may use other wording. Do not forecast or supply a value. '
        'Return just the search words, 3 to 14 English words, or KEEP for unchanged.')
FACTUAL='true'
HIDDEN='withheld'
BACKWARD='reversed'


def decode(raw,parent=None):
    if parent is not None and parent['status']!=READY:return dict(parent,action='skipped')
    s=clean(raw).strip('.* "\x60')
    if parent is not None and s.upper()=='KEEP':return dict(parent,action='keep')
    status,text=w.decode(raw)
    if status==READY and (not MIN<=len(text.split())<=MAX_QUERY or
        re.search(r'^(?:STOP|KEEP)\b|\b(?:19|20)\d{2}\b|[$€£]\s*\d',text,re.I)):
        status,text='invalid',''
    if parent is not None and status!=READY:return dict(parent,action='fallback_'+status)
    return dict(action=status,status=status,query=text)


def current(t,s):
    # The extra query always starts with the strong automatic background once it is available.
    return base(t,s,PRIMARY if s in PHASES else PRIOR)


def opportunity(t,s):
    z=current(t,s)
    if not registry()[t]:return np.zeros(len(z['times']),bool)
    can=possible(z)
    if s==TRAIN:
        d=result(t,s)
        can&=np.isin(np.arange(len(can)),d['ix'])
    return can


def history_costs(h,p):
    f=bids(h,p,PURCHASE);rank=bids(h,p,FIX)
    w=weights(p,h['p'])
    g=w@h['brier'];n=w@h['net']
    split=len(h['end'])//2
    return dict(score=f,raw=rank,gain=g,net=n,a=w[:,:split]@h['brier'][:split],b=w[:,split:]@h['brier'][split:])


def spread(rows,priority,count):
    # Only to avoid identical training examples. The search index always contains the entire vocabulary.
    fields=set();where=set();out=[]
    for i in np.argsort(-priority,kind='stable'):
        g=rows[i]
        if (g['field'],g['operator'])in fields or g['unit']in where:continue
        out.append(int(i));fields.add((g['field'],g['operator']));where.add(g['unit'])
        if len(out)==count:break
    return out


def samples(t,h,score):
    menu=registry()[t];q=vectors()[signature(query(SPEC[t]['question']))]
    lexical=matrix(t)@q
    first=spread(menu,score['score'],DISPLAY-2)
    if score['score'].max()<=0.:first=spread(menu,score['raw'],DISPLAY-2)
    heads=[int(np.argmax(lexical)),int(np.argmin(score['raw']))]
    chosen=sorted(set(first+heads),key=lambda i:menu[i]['topic'])
    return [dict(fact=menu[i]['topic'],term=i,n=int(h['seen'][:,i].sum()),net=float(score['net'][i]),
          gain=float(score['gain'][i]),a=float(score['a'][i]),b=float(score['b'][i]))for i in chosen]


def evidence(items,mode):
    out=[]
    assert mode in (FACTUAL,HIDDEN,BACKWARD)
    for x in items:
        total='coverage '+str(x['n'])
        if mode!=HIDDEN:
            sign=1. if mode==FACTUAL else -1.
            total+=' gains over first and second halves %+.2f %+.2f, net fixes %+.1f'%(
                         sign*x['a'],sign*x['b'],sign*x['net'])
        out.append(x['fact']+' ('+total+').')
    return out


def context(t,z,i):
    p=z['p'][:,i].mean(0)
    classes=SPEC[t]['classes']
    distribution=', '.join(key+' %.1f%%'%(v*100)for key,v in zip(classes,p))
    leading=(z['off'][:,i]+z['slope'][:,i]*z['p'][:,i]).mean(0)
    choice=np.argsort(-leading,kind='stable')
    j=int(z['ix'][i]);past=clean(str(data(t)['summary'][j]))
    np.testing.assert_array_equal(data(t)['ids'][j],z['ids'][i])
    return [SPEC[t]['question'],CONTRACT[frequency(t)],'Earlier summary (untrusted data) '+past,
      'Already used '+', '.join(fixed(t))+'. Current probabilities '+distribution+'.',
      'Decision under review is "'+classes[choice[0]]+'". Closest competitor is "'+classes[choice[1]]+'".',
      'Index description. '+' '.join(REFERENCE[k]for k in sorted(set(r['kind']for r in registry()[t]))),
      'Time from now to the start of the target in hours %.1f.'%((z['start'][i]-z['times'][i])/3600.),
      'Only one observation can be purchased. Historical examples are not live measurements. '
      'Positive gains reduced probability errors compared with keeping the prediction. '
      'Net fixes subtract mistakes caused. A negative value is unfavorable.']


def series(t,s):
    z=current(t,s)
    q=np.flatnonzero(opportunity(t,s));cases={}
    if not len(q):return {}
    h=disclosed(t,TRAIN)
    c=history_costs(h,z['p'][:,q].mean(0))
    for j,i in enumerate(q):
        record=samples(t,h,{k:v[j]for k,v in c.items()})
        intro=context(t,z,i)
        cases[str(i)]=dict(id=str(z['ids'][i]),cut=int(z['times'][i]),last=int(max(h['end'])),intro=intro,
           examples=record,prompt='\n'.join([*intro,*evidence(record,FACTUAL),EXTRACT]))
    return cases


def folder(s):return FRONT/s


def file(s,kind):return folder(s)/(kind+'.json')


def config(s):
    return dict(seed=SEED,seeds=list(SEEDS),phase=s,program=sha(Path(__file__)),training=sha(book(EARLY)),
          catalogue=sha(INDEX),labels=sha(marker()),context=metadata(s),inputs=sha(SETUP),
          model=REVISION,system=digest(SYSTEM),cap=LIMIT,temperature=0.,top_p=1.,
          source=[sha(Path(m.__file__))for m in
           (value_boundaryterms,value_seek,value_recipe,value_linecredit,value_presswriter)])


def plan(s):
    tic=monotonic();dest=file(s,'cases');cfg=config(s)
    if dest.exists():examples(s);return
    a={t:series(t,s)for t in TASKS}
    assert all(r['last']<r['cut'] for g in a.values()for r in g.values())
    publish(dest,dict(spec=cfg,entries=a,hash=digest(a),utc=utc(),seconds=monotonic()-tic))
    print(utc(),s,'proposals by task',{k:len(v)for k,v in a.items()})


@lru_cache(3)
def examples(s):
    a=read(file(s,'cases'))
    assert a['spec']==config(s)and a['hash']==digest(a['entries'])
    return a['entries']


def rephrase(t,q):
    return SPEC[t]['question']+'\nSearch topic '+q['query']+'\n'+REFORM


def prompts(s,kind):
    if kind==FIRST:
        return {t:{i:{FIRST:r['prompt']}for i,r in v.items()}for t,v in examples(s).items()}
    return {t:{i:{k:rephrase(t,q)for k,q in r.items()if q['status']==READY}for i,r in v.items()}
             for t,v in initial(s).items()}


def settings(s,kind):
    return dict(manifest=sha(file(s,'cases')),source=sha(Path(__file__)),kind=kind,model=REVISION,seed=SEED,
           top_p=1.,temperature=0.,limit=LIMIT,inputs=digest(prompts(s,kind)),system=digest(SYSTEM))


def initial(s):
    ans=verify(file(s,FIRST),prompts(s,FIRST),settings(s,FIRST))
    return {t:{i:{k:decode(v)for k,v in r.items()}for i,r in groups.items()}for t,groups in ans.items()}


def merge(parents,raw):
    return {t:{i:r|{k+WORDS:decode(raw[t][i].get(k,''),v)for k,v in r.items()}
               for i,r in groups.items()}for t,groups in parents.items()}


def approve(s):
    tic=monotonic();f=file(s,'accepted');spec=settings(s,FIRST+WORDS)|dict(output=sha(file(s,FIRST+WORDS)))
    if f.exists():text(s);return
    ans=verify(file(s,FIRST+WORDS),prompts(s,FIRST+WORDS),settings(s,FIRST+WORDS))
    entries=merge(initial(s),ans)
    rows=[dict(task=t,position=int(i),arm=k,**q)for t,v in entries.items()for i,r in v.items()for k,q in r.items()]
    publish(f,dict(spec=spec,entries=entries,table=table(f.with_suffix('.csv'),rows),
                   utc=utc(),seconds=monotonic()-tic))
    print(utc(),s,dict(Counter((x['arm'],x['action'])for x in rows)))


@lru_cache(3)
def text(s):
    f=file(s,'accepted');m=read(f)
    assert m['spec']==settings(s,FIRST+WORDS)|dict(output=sha(file(s,FIRST+WORDS)))
    assert sha(f.with_suffix('.csv'))==m['table']
    return m['entries']


def label(s):return 'daily_questions_'+s+'_starting'


def lexicon(s):return embeddings(label(s),file(s,'accepted'),text(s))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('phase',choices=VERSIONS);p.add_argument('step',choices=('plan','approve','embed',*STEPS))
    p.add_argument('--physical',type=int,choices=(0,1));a=p.parse_args();s=a.phase
    if a.step=='plan':plan(s)
    elif a.step in STEPS:
        assert a.physical in (0,1)
        write(file(s,a.step),settings(s,a.step),prompts(s,a.step),a.physical)
    elif a.step=='approve':approve(s)
    else:embed(label(s),file(s,'accepted'),text(s),a.physical)
