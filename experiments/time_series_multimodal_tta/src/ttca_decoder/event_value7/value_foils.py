"""Two hypothetical phrases define one retrieval direction. They never count as real publications."""
from value_foilindex import (ROOT,VAULT,DAY,SEED,SEEDS,TASKS,SPEC,Path,read,sha,utc,digest,publish,table,
       ArgumentParser,monotonic,defaultdict,Counter,OUT,lru_cache,query,storage,vi,signature,section,
       vector_text,DB,META,queries,clean,SOURCES,Vectors,sqlite3,closing,state,previous,catalogue,archive,
       BOOK,CONTRACT,frequency,np,fixed,limit,history,data,vectors,rows,paragraph)
from value_syllabus import lessons_for,LESSONS
from value_seek import write,request,w,REVISION,SYSTEM,LIMIT
from value_recipe import verify
import value_seek,value_foilindex,value_syllabus

PROMPTS=ROOT/'phrases.json'
TAG='hypotheses_foil'
CHECK=META/(TAG+'.json')
VERSIONS=('trained','bare','reversed')
FLEET=(*VERSIONS,'statistical','literal')
SIDES=('positive','negative')
GENERIC='any'


def template(t,c):
    return dict(task=t,family=GENERIC,issuer='open',title='an external report of your choosing',
        n=0,focus=c,positive=[],negative=[],common=[])


def opportunities(t):
    # Eligibility is based on settled past records only. A fully open query can name an untried source.
    present=set()
    for uid in history(t,'fit')[0]['ids']:
        bank=archive()
        present.update(bank['docs'][k]['stream']for k in bank['views'][uid]['items'])
    return present


@lru_cache(7)
def options(t):
    kinds=opportunities(t)
    result=[]
    for r in lessons_for(t):
        assert r['until']<r['cutoff']==limit(t,'fit')
        if r['family']in kinds:result.append(r)
    k=len(SPEC[t]['classes'])
    result.extend(template(t,c)for c in range(int(k==2),k))
    return result


def meaning(t,c,side):
    labels=SPEC[t]['classes']
    return labels[c] if side=='positive'else ' OR '.join(v for j,v in enumerate(labels)if j!=c)


def message(t,r,side,version):
    intent=meaning(t,r['focus'],side)
    other=meaning(t,r['focus'],SIDES[1-SIDES.index(side)])
    context=('Task: '+SPEC[t]['question']+' '+CONTRACT[frequency(t)]+
       '\nRoutine background includes '+', '.join(fixed(t))+'. '
       'Write a hypothetical archive passage fragment to search for evidence missing from this background. '
       'It will NOT be treated as evidence and must retrieve a real document.\n')
    place='Use language typical of '+r['title']+'. '
    if r['family']!=GENERIC:place+='Issuer: '+r['issuer']+'. Other sources welcome. '
    if version!='bare' and r['n']:
        key=side if version=='trained'else SIDES[1-SIDES.index(side)]
        clue=', '.join(r[key])or 'none'
        place+=('In two historical periods the following phrases tended to support this side when the '
                'usual forecast erred: '+clue+'. These may be chance correlations. Ignore implausible hints. ')
    goal=('What specific fact stated BEFORE the event would make "'+intent+'" more plausible than "'+other+
          '"? Do not use subsequent outcomes. Include relevant local or market details, timing and strength. '
          'Give just ONE short English search phrase, 8 to 19 words, as it might appear in the report. '
          'No quotes, reasoning, date or command. Return STOP if there is no plausible evidence.')
    return context+place+'\n'+goal


def types(t):
    for j,r in enumerate(options(t)):
        for key in VERSIONS:
            if r['family']==GENERIC and key!='bare':continue
            yield j,r,key


@lru_cache(1)
def tasks():
    return {t:{f'{i}/{ver}':{side:message(t,r,side,ver)for side in SIDES}for i,r,ver in types(t)}
            for t in TASKS}


def settings():
    return dict(code=sha(Path(__file__)),support=sha(LESSONS),bank=sha(BOOK),
       helpers=[sha(Path(m.__file__))for m in (value_seek,value_syllabus,value_foilindex)],
       llm=REVISION,system=digest(SYSTEM),temperature=0.,top_p=1.,seed=SEED,seeds=list(SEEDS),limit=LIMIT)


@lru_cache(1)
def raw():return verify(PROMPTS,tasks(),settings())


def words(t,i,version):
    r=options(t)[i];context=r['title'] if r['family']!=GENERIC else ''
    if version in VERSIONS:
        response=raw()[t][f'{i}/{version}']
        parsed=[w.decode(response[s])for s in SIDES]
        return tuple(text if action=='search'else ''for action,text in parsed)
    origin=SPEC[t]['question']+' '+context+' '
    if version=='statistical':return tuple(clean(origin+' '.join(r[s]))for s in SIDES)
    assert version=='literal'
    return tuple(clean(origin+meaning(t,r['focus'],s))for s in SIDES)


def trials(t):
    for j,r in enumerate(options(t)):
        for mode in FLEET:
            if r['family']==GENERIC and mode not in ('bare','literal'):continue
            a,b=words(t,j,mode)
            yield dict(group=r['family'],focus=r['focus'],title=r['title'],version=mode,
                       choice=j,a=a,b=b,valid=bool(a and b and a.lower()!=b.lower()))


def texts():
    for t in TASKS:
        yield query(SPEC[t]['question'])
        for d in trials(t):
            if d['valid']:
                for name in ('a','b'):
                    yield d[name]
                    yield query(d[name])


def spec():
    return dict(previous=settings(),phrases=sha(PROMPTS),embedding=vi.EMB.name)


def audit():
    rec=read(CHECK);assert rec['spec']['training']==spec()
    items=[dict(task=t,**d)for t in TASKS for d in trials(t)]
    p=PROMPTS.with_suffix('.csv')
    if not p.is_file():table(p,items)
    for mode in FLEET:
        print(mode,Counter(d['valid']for d in items if d['version']==mode))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('step',choices=('build','write','embed','log'))
    p.add_argument('--physical',type=int,choices=(0,1));a=p.parse_args()
    # Both shared loaders assert physical RTX 3090 0 -> logical 2 and 1 -> 3 before loading weights.
    if a.step=='write':
        write(PROMPTS,settings(),tasks(),a.physical)
        raw()
    elif a.step=='embed':
        assert a.physical in (0,1)
        with storage():vi.ingest(TAG,texts(),a.physical,spec())
        audit()
    elif a.step=='log':audit()
    else:print(utc(),len(request(tasks())[0]),'unique paired hypothesis prompts')
