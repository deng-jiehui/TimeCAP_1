"""One textual search followed by one precommitted predicate. Never chase an unsuitable article."""
from value_exceptions import (TRIAL as PARENT,SEED,SEEDS,TASKS,ROOT,OUT,Path,read,publish,sha,np,utc,monotonic,
        table,Counter,digest,lru_cache,ArgumentParser,available,PLANNED,LEXICAL,NUMERIC,canonical,
        summarize,mark,pick,result,DEPLOY,condition,posterior,strict,freeze,review_calibration)
from value_scrutiny import edited,questions,w
from value_predicates import rules,match,passages,latest
from value_seekindex import (vi,META,storage,expanded,closing,sqlite3,DB,Vectors,Retriever,patch,initial,
          lifetime,validate,section,signature,query,store)
from value_almanac import shelf,schedule,description,response
import value_exceptions,value_scrutiny,re

TRIAL='verbal'
MODES=('literal','template','diagnosed','open','unparsed')
HOME=ROOT/'words'


def normalize(text,rule):
    """Only translate a literal comparison to the exact same signed cutpoint in the nominated claim."""
    decoded=w.decode(text)
    if decoded[0]!='invalid' or rule[0]!=NUMERIC:return decoded
    op,x=rule[-2:]
    expr=op+' '+format(x,'.6g')
    phrase='at most' if op=='<='else 'at least'
    if op not in ('>=','<=')or text.count(expr)!=1:return decoded
    safe=re.sub(re.escape(expr)+r'(?=\s|[.,;]?(?:\s|$))',phrase+' '+format(x,'.6g'),text)
    return w.decode(safe)


@lru_cache(14)
def offers(t,s):
    current=edited(s)[t]
    r=read(questions(s));defs=rules(t)
    texts={}
    for j,row in current.items():
        rule=defs[j]
        literal=canonical(rule)
        template=' '.join(rule[1:4])
        rewrite={k:normalize(r['results'][r['mapping'][t][str(j)][k]],rule)for k in row}
        texts[j]=dict(literal=('search',literal),template=('search',template),
                      **rewrite,unparsed=row['diagnosed'])
    return texts


def material(s):
    for t in TASKS:
        for row in offers(t,s).values():
            for status,text in row.values():
                if status=='search':yield query(text)


def tag(s):return 'phrased_conditions_'+s


def embedding(s):return META/(tag(s)+'.json')


def parameters(s):
    return dict(source=sha(mark(PARENT,s)),queries=sha(questions(s)),program=sha(Path(__file__)),
               parents=[sha(Path(m.__file__))for m in (value_scrutiny,value_exceptions)],stage=s,seed=SEED)


def embed(s,physical):
    assert physical in (0,1)
    # Ustc 0/1 map to logical 2/3. The shared embedding loader checks the RTX 3090 UUID first.
    with storage():vi.ingest(tag(s),material(s),physical,parameters(s))


def answers(t,s,db,engine):
    z,defs,flags,_=available(t,s)
    current=offers(t,s)
    request=pick(result(PARENT,t,s),'agent')['request'][0]
    ledger=[]
    for i,j in enumerate(request):
        if j<0:continue
        rule=defs[j]
        uid=z['ids'][i]
        row=current[j]
        assert rule[0]!=PLANNED,'Calendar queries require the separate annual index'
        lookup=db['views'][uid]
        aliases={q:k for k,q in row.items()}
        new={k:q for q,k in aliases.items()}
        hits=engine.find(lookup,new)
        validate(lookup,db,hits,new)
        for mode,(status,text)in row.items():
            hit=hits[aliases[status,text]]
            target=hit['article'];heard=bool(target)
            actual=(target,hit['body'],hit['published'])if heard else None
            approved=False
            if heard:
                assert status=='search'and hit['published']<z['times'][i]
                d=db['docs'][target]
                if rule[0]==LEXICAL:
                    body=section(d,hit['passage'])
                    approved=d['stream']==rule[1]and rule[3]in body.lower()and (
                                 rule[3]in passages(target)and passages(target)[rule[3]]==hit['passage'])
                else:approved=match(z,i,rule)==actual
                assert not approved or flags[i,j]
            ledger.append(dict(i=i,proposal=int(j),mode=mode,status=status,text=text,identity=target,
                     hash=hit['body'],published=int(hit['published']),approved=bool(approved)))
    return ledger


def note(t,s):return HOME/s/(t+'.json')


def recipe(s):return dict(base=parameters(s),vectors=sha(embedding(s)),modes=list(MODES))


def collect(s):
    with storage():vi.check_vectors(material(s),embedding(s))
    cfg=recipe(s)
    db=expanded()
    with closing(sqlite3.connect(f'file:{DB}?mode=ro',uri=True))as sql,patch.object(initial,'file_at',lifetime):
        engine=Retriever(db['docs'],Vectors(sql))
        for t in TASKS:
            file=note(t,s)
            if file.exists():
                assert read(file)['spec']==cfg
                continue
            assert not (OUT/'frozen.json').exists()
            tic=monotonic()
            rows=answers(t,s,db,engine)
            count=dict(Counter(r['mode']for r in rows if r['approved']))
            publish(file,dict(spec=cfg,rows=rows,claims=count,digest=digest(rows),utc=utc(),seconds=monotonic()-tic))
            print(utc(),t,count)


def suite(t,s):
    z,defs,flags,_=available(t,s)
    original=result(PARENT,t,s)
    out={k:pick(original,k)for k in ('agent','routine','auto','agent_time_auto','agent_every')}
    info=read(note(t,s))
    assert info['spec']==recipe(s)and info['digest']==digest(info['rows'])
    parent=out['agent']
    for mode in MODES:
        rows=[r for r in info['rows']if r['mode']==mode]
        n=len(z['ids']);attempt=np.zeros(n,bool);paid=attempt.copy();seen=attempt.copy();apply=attempt.copy()
        for r in rows:
            i=r['i'];j=r['proposal']
            assert parent['request'][0,i]==j
            attempt[i]=r['status']!='stop'
            paid[i]=r['status']=='search';seen[i]=bool(r['identity'])
            apply[i]=r['approved']
        assert len(rows)==int(parent['asked'][0].sum())
        repeat=lambda x:np.broadcast_to(x,z['pred'].shape).copy()
        item=dict(asked=repeat(attempt),request=np.where(paid,parent['request'],-1),observed=repeat(seen),
            step=parent['step']*apply,p=np.where(apply[None,:,None],parent['p'],z['p']))
        item['pred']=posterior(z,item['p'])
        strict(z,item)
        out[mode]=item
    return out


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=DEPLOY);p.add_argument('job',choices=('embed','search'))
    p.add_argument('--physical',type=int,choices=(0,1))
    args=p.parse_args()
    s=args.stage
    if args.job=='embed':embed(s,args.physical)
    else:
        collect(s)
        freeze(TRIAL,s,dict(spec=recipe(s),evidence=[sha(note(t,s))for t in TASKS]),suite,restrict=False)
        if s=='cal':review_calibration(TRIAL)
