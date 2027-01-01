"""Issue a free search query for a current decision boundary. Attribute title hints and feedback separately."""
from value_prospect import (TASKS,SPEC,SEED,SEEDS,Path,DEVELOP,AREA,monotonic,utc,publish,table,
       read,digest,sha,np,lru_cache,file,config,history,published,mark,current,earn,ArgumentParser)
from value_rehearse import (write,request,w,REVISION,LIMIT,SYSTEM,clean,regular)
from value_manual import (vi,storage,query,signature,Vectors,DB,closing,sqlite3,META,controls,data)
from value_exposures import REGIONS,locations,DRIFT,POINT,EDITION,QPF
from itertools import permutations
import value_prospect,value_seek

TYPES=('broad','list','earlier','random','refute')
AUTO=('target','history')


def description(t,item):
    g,c,issuer,name=item
    area=' '.join(sorted(REGIONS[a]for a in locations(t)if a in REGIONS))
    original={EDITION:'NWS Point Forecast Matrix and change since earlier issue for this area',
       DRIFT:'NWS precipitation radar near '+area+' reflectivity, movement and intensity',
       POINT:'NWS local forecast rain snow humidity for the target day in '+area}
    return (area+' '+original[c]if c==EDITION else original.get(c,name))


def cost_line(rows):
    gains=[q['quality']['sqrt']['all']for q in rows]
    if not rows:return 'No prior trial.'
    useful=all(g['brier']>0. and g['f']>0. and g['spent']>=24 for g in gains)
    return ('Helped.'if useful else 'Inconclusive.')+(
          f" Had {sum(d['fixes'] for d in gains)} fixes, {sum(d['harms']for d in gains)} new errors, "
          f"saved {sum(d['brier']for d in gains):+.3f} in cumulative probability loss.")


def catalogue(t,s):
    records=history(t,s)
    z,d=published(t,s)
    menu=[]
    for label,i in zip(d['keys'],d['position'],strict=True):
        name=description(t,label)
        message=cost_line([r['rows'][str(i)]for r in records if str(i)in r['rows']])
        menu.append((name,message))
    return menu


def tasks(s):
    out={}
    for t in TASKS:
        menu=catalogue(t,s)
        labels=[v for name,v in menu]
        wrong=np.random.default_rng(SEED).permutation(labels).tolist()
        def list_(key):
            if key=='broad':return ''
            extra=wrong if key=='random' else labels
            return 'Records in the past, with optional scores vs doing nothing:\n'+'\n'.join(
                name+(' '+extra[i]if key!='list'else '')for i,(name,_)in enumerate(menu))+'\n'
        brief=('Forecast: '+SPEC[t]['question']+'\nAlready in the forecast: '+', '.join(regular(t))+'. ')
        options=SPEC[t]['classes']
        goal=('You can look for any independent, relevant observation before the cutoff. '
             'An archive item may be spurious or unavailable. Do not ask for the final answer. '
             'Use instrument or station names when known. If no useful search is justified return STOP. '
             'Otherwise write just one free English text retrieval query in 6 to 18 words, no date or link.')
        h={}
        for a,b in permutations(range(len(options)),2):
            prompt=brief+'Leading case: '+options[a]+'. Alternative: '+options[b]+'.\n'
            h[f'{a}v{b}']={k:prompt+list_(k)+(
               'Look for independent evidence that could refute the leader. 'if k=='refute'else '')+
               goal for k in TYPES}
        out[t]=h
    return out


def answers(s):return AREA/s/'requests.json'


def cfg(s):
    return dict(prior=sha(file(s)),stage=s,trees=sha(mark(s)),evidence=config(s),code=sha(Path(__file__)),
             writer=sha(Path(value_seek.__file__)),model=REVISION,seed=SEED,tokens=LIMIT,temperature=0.,
             top_p=1.,system=digest(SYSTEM))


@lru_cache(2)
def responses(s):
    jobs,index=request(tasks(s));meta=read(answers(s))
    assert meta['spec']==cfg(s)and meta['mapping']==index and set(jobs)==set(meta['results'])
    assert meta['identity']==digest(meta['checked'])
    assert all(tuple(meta['checked'][k])==w.decode(x)for k,x in meta['results'].items())
    return {t:{pair:{k:meta['checked'][j]for k,j in plans.items()}for pair,plans in g.items()}
               for t,g in index.items()}


def rows(t,s):
    z,_=published(t,s)
    f,g=current(z)
    source=responses(s)[t];u=data(t)
    for i,a,b in zip(z['ix'],f,g,strict=True):
        yield {**controls(t,u,i),**source[f'{a}v{b}']}


def terms(s):
    for t in TASKS:
        for label,_ in catalogue(t,s):yield query(label)
        for d in rows(t,s):
            for state,text in d.values():
                if state=='search':yield query(text)


def tag(s):return 'branch_questions_'+s
def header(s):return META/(tag(s)+'.json')
def spec(s):return dict(config=cfg(s),requests=sha(answers(s)),seed=SEED,model=vi.EMB.name)


@lru_cache(14)
def similarities(t,s):
    assert read(header(s))['spec']['training']==spec(s)
    bank=catalogue(t,s)
    requests=list(rows(t,s))
    result={}
    with closing(sqlite3.connect(f'file:{DB}?mode=ro',uri=True))as conn:
        vectors=Vectors(conn)
        @lru_cache(8192)
        def vector(text):
            u=vectors[signature(query(text))]
            assert abs(np.linalg.norm(u)-1.)<.01
            return u
        docs=np.stack([vector(x)for x,v in bank])
        for k in AUTO+TYPES:
            status=np.array([row[k][0]for row in requests])
            asked=status=='search'
            sim=np.full((len(asked),len(bank)),-np.inf)
            if asked.any():
                sim[asked]=np.stack([vector(row[k][1])for row in requests if row[k][0]=='search'])@docs.T
            index=np.where(asked,sim.argmax(1),-1)
            result[k]=dict(index=index,score=sim,status=status,text=[q[k][1]for q in requests])
    return result


def audit(s):
    results=[]
    for t in TASKS:
        j=catalogue(t,s)
        for mode,item in similarities(t,s).items():
            link={}
            for k,status,text in zip(item['index'],item['status'],item['text'],strict=True):
                key=(k,status,text)
                link[key]=link.get(key,0)+1
            for (k,status,text),n in link.items():
                results.append(dict(task=t,mode=mode,status=status,n=n,query=text,i=k,
                     name=j[k][0]if k>=0 else ''))
    dest=AREA/s/'choices.csv'
    if not dest.exists():table(dest,results)
    for k in TYPES+AUTO:
        print(k,sum(x['n']for x in results if x['mode']==k and x['i']>=0))


if __name__=='__main__':
    a=ArgumentParser()
    a.add_argument('stage',choices=DEVELOP)
    a.add_argument('step',choices=['write','embed','audit'])
    a.add_argument('--physical',type=int,choices=[0,1])
    p=a.parse_args()
    s=p.stage
    if p.step=='write':write(answers(s),cfg(s),tasks(s),p.physical)
    elif p.step=='embed':
        # On ustc physical RTX 3090 0/1 must be CUDA 2/3 respectively. GPU routines check the UUID.
        assert p.physical in (0,1)
        with storage():vi.ingest(tag(s),terms(s),p.physical,spec(s))
    else:audit(s)
