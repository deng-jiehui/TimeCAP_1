"""Work backwards from a testable statement to a free query for an earlier precursor."""
from value_revise import (STUDY,SEED,SEEDS,SETUP,TASKS,OUT,CACHE,Path,read,sha,publish,table,np,
    ArgumentParser,monotonic,utc,data,digest,DAY,lru_cache,Counter,defaultdict,FIELDS,ACTUAL,
    menu,settle,limit,SIGN,SURFACE,TAPE,WEEKLY,SPEC,history,request,write,REVISION,verify,clean,w,SYSTEM,LIMIT,
    labels,fixed,relation,MARK,reports,evaluate,decode,normal,center,STYLES,INTENT,MIN,inventory,title,
    full_cfg,PREFIX,SCHEMAS)
from value_precursor import vi,query,storage,Vectors,sqlite3,closing,signature,META,DB,identify
import value_revise,value_warrant,value_precursor

WRITTEN=STUDY/'pursue.json'
TAG='resolved_claims'
META_FILE=META/(TAG+'.json')
MATCH=STUDY/'indexed.json'
MODES=(*STYLES,'open','factual')
AUTO=('target','history','initial','different')


def description(rec):
    family,code,name=rec['witness'];expr=rec['expression']
    words=', '.join(d for k,d in FIELDS[family].items()if k in expr)
    return f'{name}, {expr} measuring {words}'


def intention(t,rec,tag):
    c=int(rec['focus'].split('/')[0])
    lead=SPEC[t]['classes'][c]
    goal=description(rec)
    row=['Forecast: '+SPEC[t]['question']+' Candidate answer: '+lead+'.',
        'We already see '+', '.join(fixed(t))+'. A future observation worth anticipating would be '+goal+'.',
        'Search only for its precursors available BEFORE the decision. Never search for subsequent results.']
    learn=tag in ('settled','shuffle')
    if learn:
        row.append('In earlier cases the unexpected component of that observation had correlation '
              f'{rec["association"][c]:+.2f} with this answer being underestimated.')
    if tag!='open':
        row.append('Previously tried series follow. You can go outside them.')
        if learn:row.append('Hints show past correlations with the future observation, net of the routine forecast. '
                            'They can be spurious. Check which records actually make sense.')
        for q in rec['sources']:
            v=q['measure'];name=q['document']
            if learn:
                g=labels(t)[q['index']][0]
                name+=f'. {SCHEMAS[g][v["name"]]} {v["r"]:+.2f} n={v["n"]}.'
            row.append(name)
    row.append('Return only ONE free English archive search phrase in 6 to 18 words for the best timely '
        'precursor. Be specific about issuer, location or instrument, and observable measure. '
        'Do not output hints, explanations, links, dates, numbers or formulae. Reply STOP if no plausible lead.')
    return '\n'.join(row)


def plans(t):
    for rec in inventory()[t]['rows']:
        if rec['status']!='ok':continue
        yield rec['focus'],rec['mode'],rec
        if rec['mode']=='settled':
            yield rec['focus'],'open',rec
            yield rec['focus'],'factual',rec


@lru_cache(1)
def jobs():
    d={}
    for t in TASKS:
        target=defaultdict(dict)
        for focus,tag,rec in plans(t):
            target[focus][tag]=intention(t,rec,tag)
        d[t]=dict(target)
    return d


def cfg():
    return dict(code=sha(Path(__file__)),parent=full_cfg(),evidence=sha(PREFIX),seed=SEED,
        model=REVISION,temperature=0.,top_p=1.,tokens=LIMIT)


@lru_cache(1)
def responses():return verify(WRITTEN,jobs(),cfg())


def strings():
    for t in TASKS:
        for ix,tag,rec in plans(t):
            yield query(description(rec))
            action,text=decode(responses()[t][ix][tag])
            if action=='search':yield query(text)
        for k in labels(t):yield query(title(k))


def stamp():
    return dict(cfg=cfg(),writing=sha(WRITTEN),model=vi.EMB.name)


def settings():
    assert read(META_FILE)['spec']['training']==stamp()
    return dict(before=stamp(),vectors=sha(META_FILE),
                parser=sha(Path(value_warrant.__file__)),matcher=sha(Path(value_precursor.__file__)))


def make():
    tic=monotonic()
    if not MATCH.is_file():
        assert not (OUT/'frozen.json').exists()
        matches={};rows=[]
        with closing(sqlite3.connect(f'file:{DB}?mode=ro',uri=True))as db:
            v=Vectors(db)
            for t in TASKS:
                sources=labels(t);p=defaultdict(dict)
                for focus,tag,rec in plans(t):
                    raw=responses()[t][focus][tag]
                    action,q=decode(raw)
                    j,score=identify(v,sources,q)if action=='search'else (-1,None)
                    desc=description(rec)
                    a,_=identify(v,sources,desc)
                    best=max(rec['sources'],key=lambda r:abs(r['measure']['r']))
                    row=dict(task=t,focus=focus,tag=tag,status=action,index=j,score=score,
                         words=q,original=raw,name=title(sources[j])if j>=0 else '',claim=desc,
                         semantic=a,statistical=best['index'])
                    p[focus][tag]=row;rows.append(row)
                matches[t]=dict(p)
        publish(MATCH,dict(spec=settings(),tasks=matches,hash=digest(matches),
           table=table(MATCH.with_suffix('.csv'),rows),seconds=monotonic()-tic,utc=utc()))
    for tag in MODES:
        print(tag,Counter(r[tag]['status']for cases in ground().values()for r in cases.values()if tag in r))


@lru_cache(1)
def ground():
    x=read(MATCH)
    assert x['spec']==settings() and x['hash']==digest(x['tasks'])
    return x['tasks']


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('step',choices=('build','write','embed','search'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    # Shared hardware checks before both models. On ustc allow only RTX 3090 0->2 and 1->3.
    if a.step=='write':
        write(WRITTEN,cfg(),jobs(),a.physical)
        responses()
    elif a.step=='embed':
        assert a.physical in (0,1)
        with storage():vi.ingest(TAG,strings(),a.physical,stamp())
    elif a.step=='search':make()
    else:print(utc(),len(request(jobs())[0]),'query jobs')
