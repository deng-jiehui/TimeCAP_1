"""Learn sparse, testable exceptions to the leading prediction from settled timelines."""
from value_literals import (OUT,SEED,SEEDS,DAY,Path,TASKS,CACHE,SETUP,SPEC,read,utc,sha,digest,publish,
       table,np,lru_cache,Counter,defaultdict,monotonic,ArgumentParser,save_npz,data,stats,vote,training,
       signature,history,limit,controls,state,posterior,previous,ROOT,PRIVATE,LABEL,H,WIDTH,marker,
       normalized,open_archive,closing,re,frequency,CONTRACT,current,fixed,eligible,details,
       INDEX,PATTERN,BLIND,FRESHNESS,visible,elapsed,evidence,HOME,DEST,TREATMENTS,EVENTS,K,MAX_WORDS,
       LOOP,cases,pair,parse,write,request,w,REVISION,SYSTEM,LIMIT,verify)
from value_leads import assembled,CountVectorizer,STOP,shortlist,sklearn
from value_dispatches import TYPED
import value_leads,value_literals,value_seek,value_recipe,value_dispatches

ROOT_=HOME/'contrast'
LEX=ROOT_/'training.json'
NOTE=ROOT_/'draft.json'
MIX=('theory','past','scramble','ordinary')
DUTY=dict(
    boundary='Identify a near miss. What distinct process can look like the leading class to the regular sources while the target definition puts it in the alternative? Name the confounder itself.',
    timing='Identify one change in timing or duration likely to turn this prediction into a mistake. Search for a physical or economic driver of the change.',
    revision='Identify a concrete surprise or revision that overrides information already inside the regular sources. Name a reported condition, not opinions.')
MIN=3
LITERAL=('contrast','recurrent','ubiquitous')
TOKENS=K*len(DUTY)


def local(t,z,kind=LABEL,broad=False):
    d=details(kind)
    for rows in visible(t,z,kind):
        both=np.isin(d['family'][rows],TYPED)
        yield rows[both]if not broad and both.any()else rows


def matrix(t,h,kind=LABEL):
    text=[];n=[]
    with closing(open_archive(kind))as db:
        for ix in local(t,h,kind):
            text.append(' zzparagraphzz '.join(assembled(db,ix)))
            n.append(len(ix))
    vectorizer=CountVectorizer(ngram_range=(1,2),token_pattern=PATTERN,min_df=MIN,max_df=1.,
                               lowercase=True,binary=True,dtype=np.int32)
    full=vectorizer.fit_transform(text)
    names=vectorizer.get_feature_names_out()
    keep=[j for j,k in enumerate(names)if 'zzparagraphzz'not in k and all(v not in STOP for v in k.split())]
    return full[:,keep].astype(float),names[keep],np.array(n)


def condition(t,h,x,labels,a,b,mode):
    p=h['p'];y=h['y']
    choices=np.argsort(-p,axis=1,kind='stable')[:,:2]
    mask=((y==a)|(y==b))&(choices==a).any(1)&(choices==b).any(1)
    if t not in eligible()or mask.sum()<2*MIN:return []
    odds=p[mask,b]/(p[mask,a]+p[mask,b]).clip(1.e-9)
    response=((y[mask]==b).astype(float)-odds)*(1.-odds)
    if mode=='scramble':response=np.random.default_rng(SEED).permutation(response)
    mat=x[mask];n=mask.sum()
    c=np.array(mat.sum(0))[0];frac=c/n
    v=mat.T@(response-response.mean())
    parts=np.stack([mat[idx].T@(response[idx]-response[idx].mean())for idx in np.array_split(np.arange(n),2)])
    score=v/np.sqrt(n*frac*(1.-frac)+2.)
    return shortlist(labels,c,score,parts,(c>=MIN)&(n-c>=MIN))[:TOKENS]


def learn(t):
    h,z=history(t,'fit')
    x,labels,n=matrix(t,h)
    c=np.array(x.sum(0))[0];frac=c/len(n);support=np.sqrt(frac*(1.-frac))
    typical=shortlist(labels,c,support,np.ones((2,len(c))),c>=MIN)[:TOKENS]
    parts={}
    for a,b in cases(t):
        parts[pair(a,b)]={'ordinary':typical,**{v:condition(t,h,x,labels,a,b,v)for v in ('past','scramble')}}
    assert max(h['end'])<min(z['times'])
    return dict(parts=parts,n=int(len(n)),available=int(np.sum(n>0)),ids=digest(h['ids'].tolist()),
            last=int(max(h['end'])),cut=int(min(z['times'])),dictionary=len(labels))


def cfg():
    return dict(code=sha(Path(__file__)),database=sha(marker()),forecast=sha(SETUP),words=TOKENS,min_docs=MIN,
        seed=SEED,training=sorted(eligible()),seeds=list(SEEDS),library=sklearn.__version__,scope=list(TYPED),
        parents=[sha(Path(m.__file__))for m in (value_leads,value_literals,value_dispatches)])


def build():
    tic=monotonic();params=cfg()
    if LEX.is_file():records();return
    assert not (OUT/'frozen.json').exists()
    items={}
    for t in TASKS:
        items[t]=learn(t)
        print(utc(),t,items[t]['dictionary'],round(monotonic()-tic,2))
    publish(LEX,dict(cfg=params,items=items,hash=digest(items),seconds=monotonic()-tic,utc=utc()))


@lru_cache(1)
def records():
    r=read(LEX)
    assert r['cfg']==cfg()and digest(r['items'])==r['hash']
    return r['items']


def intent(t,a,b,goal,style):
    classes=SPEC[t]['classes']
    info=records()[t]['parts'][pair(a,b)]
    text=['Write a hypothesis to test on past documents before deployment. You need not predict today.',
          'Question: '+SPEC[t]['question'],'Exact rule: '+CONTRACT[frequency(t)],
          'The existing predictor uses '+', '.join(fixed(t))+'.',
          'Leading prediction to CHALLENGE: '+classes[a]+'. Evidence must instead favor: '+classes[b]+'.',
          DUTY[goal]]
    if style!='theory':
        head=('Common words in prior publications'if style=='ordinary'else
             'Weak hints from prior excess errors for this alternative, mixed with noise')
        text.append(head+': '+', '.join(v['text']for v in info[style])+'. Ignore if unrelated.')
    text.extend(['Translate your hypothesis into ONE narrow search of reports issued before the target.',
         'Use up to six short synonyms for that single event. Exclude generic words for the predicted outcome, '
         'the entity, and its location. Each phrase should be informative ALONE. Any phrase is a match.',
         'Respond with comma-separated English search phrases (one to four words apiece), no reasoning. '
         'The historical test can reject your search. Only return STOP if a search is impossible.'])
    return '\n'.join(text)


@lru_cache(1)
def prompts():
    return {t:{pair(a,b)+'/'+g:{v:intent(t,a,b,g,v)for v in MIX}for a,b in cases(t)for g in DUTY}for t in TASKS}


def config():
    return dict(code=sha(Path(__file__)),prior=sha(LEX),goals=DUTY,sources=list(MIX),model=REVISION,
              seed=SEED,tokens=LIMIT,temperature=0.,top_p=1.,system=digest(SYSTEM),
              helpers=[sha(Path(m.__file__))for m in (value_seek,value_recipe)])


@lru_cache(1)
def written():return verify(NOTE,prompts(),config())


def manual(t,a,b,g,v):
    p=records()[t]['parts'][pair(a,b)]
    x=p['ordinary']if v=='ubiquitous'else p['past']
    if v=='recurrent':x=sorted(x,key=lambda r:not r['consistent'])
    offset=list(DUTY).index(g)*K
    terms=[r['text']for r in x[offset:offset+K]]
    return ('search',terms)if terms else ('empty',[])


@lru_cache(7)
def menu(t):
    items=[]
    for a,b in cases(t):
        for goal in DUTY:
            q=pair(a,b)+'/'+goal
            for v in (*MIX,*LITERAL):
                status,terms=(parse(written()[t][q][v])if v in MIX else manual(t,a,b,goal,v))
                items.append(dict(first=a,second=b,goal=goal,method=v,flag=status,terms=list(terms)))
    return items


def check():
    f=NOTE.with_suffix('.csv');p=NOTE.with_name('decisions.json')
    if p.exists():
        m=read(p);assert m['input']==sha(NOTE)and sha(f)==m['table'];return
    rows=[dict(task=t,lead=r['first'],against=r['second'],goal=r['goal'],method=r['method'],flag=r['flag'],
                  text=', '.join(r['terms']))for t in TASKS for r in menu(t)]
    cnt=dict(Counter(r['flag']for r in rows if r['method']in MIX))
    publish(p,dict(input=sha(NOTE),counts=cnt,table=table(f,rows),utc=utc()))
    print(utc(),cnt)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('step',choices=('prepare','write','parse'))
    p.add_argument('--physical',type=int,choices=(0,1));a=p.parse_args()
    if a.step=='prepare':
        build();print(len(request(prompts())[0]),'distinct')
    elif a.step=='write':
        # Caller sets physical 0/1 -> logical 2/3. The shared writer checks GPU name and UUID.
        write(NOTE,config(),prompts(),a.physical);check()
    else:check()
