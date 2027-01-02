"""Revise a question using chronological, observed payoffs. Control the menu and the feedback separately."""
from value_sethistory import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,lru_cache,
    ArgumentParser,DAY,Counter,defaultdict,ROOM,REPO,re,NAMES,FUTURES,ASSETS,LAG,HORIZON,HOUR,
    MINUTE,SETUP,data,digest,save_npz,OUT,BASE,CLOCKS,POINT,WX,GROUP,CONTRACT,MARKET,SCHEMAS,
    PAPER,TYPES,COLUMNS,LAST,ROLL,LOCK,MAX_LAG,get,news,BLOCK,tokens,write_file,TRAIN,CLOSE,EARLY,
    PHASES,prior,combine,eligible,FIRST_PASS,STAMP,SPEC,batches,subset_,START,TRAIN_WIDTH,MIN,
    request,submit,settings,verify,REVISION,SYSTEM,LIMIT,fixed,ROOT,PLAN,DRAFT,FIELDS,MODES,FOCUS,
    IDEA,FIRST,REWRITE,VERSION,LENGTH,WORDS,eligible_rows,hints,context,plan,output,valid,topics,
    parse,Query,AGG,execute,WORDS_FILE,BASELINE,label,collect,infer,pay,ENOUGH,amounts,MAXIMUM,
    RIDGE,UNIT,TOL,possible,evaluate_actions,choose,price,vote,value,INITIAL,ESTIMATE,RAW,FIX,AUTO,
    INACTIVE,FAILED,POINTS,EFFECTS,NUMERICAL,NUM_WORDS,QUANTILES,MAP,FEEDBACK,key,lookup,identifier,
    services,prefix,vocabulary,mechanical,archive,trajectory,records,specification,note,write,
    scope,validate,load,earlier,check,normalize)
from value_setwords import prompt as translator
from value_asksets import goal
import value_sethistory,value_setwords

WORK=ROOT/'revision'
PROMPTS=WORK/'input.json'
IDEAS=WORK/'topics.json'
ACTIONS=WORK/'expressions.json'
INDEX=WORK/'ideas.json'
TRUE='reward'
ABSENT='unlabeled'
SHIFT='permuted'
ARMS=(TRUE,ABSENT,SHIFT)
NUM=4
FIELDS_= ('gain','net','fixed','broken')


def balances(h,z):
    # The arms differ in alignment between questions and their outcome record, not in the available history.
    np.testing.assert_array_equal(z['ids'],h['ids'])
    delta=h['net']
    raw=np.column_stack([v.sum(0)for v in
          (h['brier'],delta,np.maximum(delta,0.),-np.minimum(delta,0.))])
    support=h['active'].sum(0)
    return raw,support


def shortlist(names,ix,history):
    # No performance-based shortlist for any feedback condition.
    v=history['value'][ix]
    active=history['active'].sum(0)
    ordered={}
    for m,k in enumerate(names):
        q=lookup(k)
        if len(q.words())!=1 or (q.op not in ('rate','mean')):continue
        count=int(np.isfinite(v[:,m]).sum())
        distinct=len(np.unique(v[np.isfinite(v[:,m]),m]))
        if not active[m]or distinct<2:continue
        target=q.words()[0]
        score=(int(active[m]),count,min(distinct,16),-len(k))
        if target not in ordered or score>ordered[target][0]:ordered[target]=(score,m)
    return [v[1]for v in sorted(ordered.values(),key=lambda a:(tuple(-i for i in a[0]),names[a[1]]))]


def uncorrelated(codes,positions,key_):
    u=np.asarray(positions,int)
    # Fixed rotation within a service, shared by all contexts and both stages.
    if len(u)<=1:return u
    n=1+int(digest([SEED,key_,[codes[i]for i in u]])[:8],16)%(len(u)-1)
    return np.roll(u,n)


def evidence(t):
    names,h=earlier(t);z=subset_(combine(t),h['index'])
    end=int(max(z['end']))
    assert end<min(prior(t,TRAIN)['times'])
    raw,counts=balances(h,z);ix=z['ix'];initial=shortlist(names,ix,h)
    groups={k:[j for j,c in enumerate(names)if lookup(c).kind==k]for k in services(t)}
    perm=np.arange(len(names))
    for k,ids in groups.items():perm[ids]=uncorrelated(names,ids,[t,k])
    assert np.array_equal(np.sort(perm),np.arange(len(names)))
    return dict(names=names,history=h,end=end,prior=z,raw=raw,counts=counts,
              examples=initial,permutation=perm)


def describe(obj,j,arm):
    r=obj['history'];key_=obj['names'][j];code=lookup(key_)
    values=r['value'][obj['prior']['ix'],j]
    finite=values[np.isfinite(values)]
    visible=f'{code.text()} received {len(finite)}/{len(values)}, usable {int(obj["counts"][j])}'
    if len(finite):
        visible+=', quartiles '+' '.join(format(v,'.3g')for v in np.quantile(finite,QUANTILES))
    if arm==ABSENT:return visible+'. Outcomes withheld.'
    p=obj['permutation'][j]if arm==SHIFT else j
    g,net,fixed,broken=obj['raw'][p]
    return visible+f'. Loss saved {g:+.3f}, net fixes {net:+.2f} ({fixed:.2f} fixed, {broken:.2f} broken).'


def examples(v,obj,seed):
    ids=[j for j in obj['examples']if lookup(obj['names'][j]).kind==v['kind']]
    rng=np.random.default_rng(int(digest([SEED,seed])[:16],16))
    return [int(q)for q in rng.permutation(ids)[:NUM]]


def intro(row,t,v,obj):
    # The selection of related measurements is pre-outcome and exactly the same in all three arms.
    old=identifier(row)
    if old:why='Previous query executed successfully.'
    elif row['status']=='stop':why='Previous proposal was STOP. At least try to find a testable hypothesis before declining.'
    else:why='Previous expression did not match the database. Do not invent unavailable columns.'
    idx=[]if not old else [obj['names'].index(old)]
    idx.extend(j for j in examples(v,obj,[t,row['slot']])if j not in idx)
    history=[*context(t,v),why,'Previous question: '+row['topic']]
    if row['generated']:history.append('Previous expression: '+row['generated'])
    history+=['Earlier experiments only. Positive saved probability loss is good; net fixes count corrected '
          'minus spoiled decisions. No search and no update score zero. Large gains from very few cases '
          'are fragile. Other questions remain allowed.']
    return history,idx


def message(history,stats):
    return '\n'.join([*history,*stats,
       'Propose a different or more precise test using the historical lessons. Reuse an effective test '
       'if there is no improvement. Reason about whether several observations together would be useful. '
       'Later cases will determine whether to purchase this information, not you.',goal()])


def jobs_for(t,rows):
    if not rows:return {},{}
    obj=evidence(t);scope=plan()[t]
    out={};metadata={}
    for row in rows:
        i=str(row['slot']);v=scope[i]
        history,idx=intro(row,t,v,obj)
        out[i]={k:message(history,[describe(obj,j,k)for j in idx])for k in ARMS}
        metadata[i]=dict(through=obj['end'],shown=idx,
            displaced=[int(obj['permutation'][j])for j in idx],previous=identifier(row))
    return out,metadata


def config():
    return dict(source=sha(Path(__file__)),scope=sha(PLAN),first=sha(note(INITIAL)),base=sha(BASELINE),
             seed=SEED,seeds=list(SEEDS),model=REVISION,upper=LIMIT,temperature=0.,top_p=1.,
             scripts=[sha(Path(m.__file__))for m in (value_sethistory,value_setwords)])


def prepare():
    tic=monotonic();cfg=config()
    if PROMPTS.exists():jobs();return
    initial=collect();jobs_={};metadata={}
    for t in TASKS:
        jobs_[t],metadata[t]=jobs_for(t,[r for r in initial if r['t']==t])
        print(utc(),t,len(jobs_[t]),round(monotonic()-tic,1),flush=True)
    publish(PROMPTS,dict(spec=cfg,entries=jobs_,support=metadata,hash=digest([jobs_,metadata]),
                    utc=utc(),seconds=monotonic()-tic))


def jobs():
    d=read(PROMPTS)
    assert d['spec']==config()and d['hash']==digest([d['entries'],d['support']])
    return d['entries']


def proposals(ready=False,physical=None):
    return output(IDEAS,jobs(),dict(input=sha(PROMPTS),spec=config()),ready,physical)


def expressions(ready=False,physical=None):
    h=plan();ideas=proposals()
    q={t:{i:{a:translator(h[t][i]['kind'],text)for a,text in g.items()if valid(text)=='valid'}
          for i,g in d.items()}for t,d in ideas.items()}
    return output(ACTIONS,q,dict(input=sha(PROMPTS),ideas=sha(IDEAS),spec=config()),ready,physical,True)


def proposals_(ideas,answers):
    for t,d in plan().items():
        for i,v in d.items():
            for a in ARMS:
                name=ideas[t][i][a]
                q=answers[t][i].get(a,'')
                stat,r=label(v['kind'],name,q)
                row=dict(t=t,slot=int(i),kind=v['kind'],a=v['main'],b=v['other'],focus=v['focus'],
                    arm=a,topic=name,generated=q,status=stat,tool=r)
                yield row|dict(code=identifier(row))


def rows():
    cfg=dict(config=config(),prompts=sha(PROMPTS),ideas=sha(IDEAS),queries=sha(ACTIONS))
    if INDEX.exists():
        r=read(INDEX)
        assert r['spec']==cfg and r['table']==sha(INDEX.with_suffix('.csv'))and r['hash']==digest(r['rows'])
        return r['rows']
    tic=monotonic();r=list(proposals_(proposals(),expressions()))
    counts=dict(Counter(v['arm']+'_'+('valid'if v['code']else v['status']) for v in r))
    publish(INDEX,dict(spec=cfg,rows=r,hash=digest(r),table=table(INDEX.with_suffix('.csv'),r),
                       counts=counts,utc=utc(),seconds=monotonic()-tic))
    print(utc(),counts,flush=True)
    return r


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('step',choices=('prepare','topic','write','seal'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.step=='prepare':prepare()
    elif a.step=='topic':proposals(True,a.physical)
    elif a.step=='write':expressions(True,a.physical)
    else:rows()
