"""Discover missing public records using strictly past feedback. The online step may fetch public words only."""
from value_relearning import (SEED,SEEDS,TASKS,OUT,Path,sha,read,publish,table,digest,np,monotonic,utc,
   lru_cache,ArgumentParser,topics,regular,clean,answers,responses,config,SPEC,write,w,SYSTEM,REVISION,LIMIT)
from value_web import public_words
from value_marketwire import MARKETS,VOLATILITY
import value_relearning,value_seek

BASE=OUT/'discovery'/'missing'
SOURCE='https://www.histdata.com/f-a-q/'
# Connector vocabulary from the archive provider. The writer can look for an arbitrary source outside it.
CONNECTIONS={'AUXAUD':'Australian stocks','ETXEUR':'Euro area stocks','FRXEUR':'French stocks',
   'HKXHKD':'Hong Kong stocks','UKXGBP':'United Kingdom stocks','EURUSD':'euro dollar',
   'USDCHF':'dollar Swiss franc','GBPUSD':'pound dollar','USDCAD':'dollar Canadian dollar',
   'EURJPY':'euro yen','CHFJPY':'Swiss franc yen','CADJPY':'Canadian dollar yen','NZDJPY':'New Zealand dollar yen',
   'USDHKD':'dollar HK dollar','AUDUSD':'Australian dollar USD','XAGUSD':'silver','BCOUSD':'Brent crude'}
ASKS=('A new public event, press release, alert or local bulletin whose timing might change the forecast.',
     'A frequently released external measurement which can verify or overturn a forecast at this horizon.',
     'An external forecast from an independent institution, published before the target interval.',
     'A shift in behavior or reporting coverage that might explain apparent surprise events.',
     'Which public record can distinguish a large negative outcome from an uneventful one?',
     'Which public record could directly contradict the currently available evidence?',
     'A market price or spread from another related instrument. Include its symbol, or STOP if irrelevant.',
     'A second, independent economic exposure, with its symbol when applicable. Stop for unrelated tasks.')
TYPES=('open','learned','catalogue')


def instructions(t,s):
    logs=responses(t,s)['valid']
    entries=topics(t,s)
    clues=[]
    for j,r in enumerate(logs):
        if not r['eligible']:continue
        # Only report motivation discovered before the decision period.
        if r['gain']>0. and r['f1']>0.:
            clues.append((r['gain'],entries[j]['title'],r['fixed'],r['hurt']))
    return ' '.join(clean(a)+f' ({b} fixes, {c} new errors).'for _,a,b,c in sorted(clues,reverse=True)[:4])


def prompts(t,s):
    shared='Forecast: '+SPEC[t]['question']+' We already use '+', '.join(regular(t))+'. '
    intro=('Find one missing type of public evidence, not the answer. Propose something we might source '
           'from a contemporaneous archive or official public news. No specific date, link or later result. ')
    final=' Return only a single free archive search query in English, 5 to 16 words, or STOP.'
    history=instructions(t,s)
    feedback=('Earlier searches with potential, though not guaranteed transferable: '+history+' Look for a different '
              'cause, another instrument or independent confirmation. ')if history else ''
    catalogue=('The connector can request public reports of an instrument, for example: '+
               ', '.join(k+' '+v for k,v in CONNECTIONS.items())+'. Other sources can be requested. ')
    existing='Prior quotes already include '+', '.join((*MARKETS,'USDJPY','JPXJPY','SPXUSD',*VOLATILITY))+'. '
    result={}
    for j,goal in enumerate(ASKS):
        variants=dict(open='',learned=feedback)
        if j>=6:variants['catalogue']=feedback+existing+catalogue
        result[str(j)]={tag:shared+intro+guide+goal+final for tag,guide in variants.items()}
    return result


def file(s):return BASE/s/'open.json'


def cfg(s):return dict(previous=sha(answers(s)),learning=config(s),software=sha(Path(__file__)),
         reader=sha(Path(value_seek.__file__)),model=REVISION,seed=SEED,temperature=0.,top_p=1.,limit=LIMIT,
         source=SOURCE,terms=CONNECTIONS)


def tasks(s):return {t:prompts(t,s)for t in TASKS}


def suggestions(s):
    dest=file(s);ref=read(dest)
    jobs,index=value_seek.request(tasks(s))
    assert ref['spec']==cfg(s) and ref['mapping']==index and set(jobs)==set(ref['results'])
    assert ref['identity']==digest(ref['checked'])
    rows=[]
    for t,d in index.items():
        for idx,v in d.items():
            for label,h in v.items():
                status,q=w.decode(ref['results'][h])
                assert (status,q)==tuple(ref['checked'][h])
                safe=status=='search'and public_words(q)
                rows.append(dict(task=t,purpose=int(idx),treatment=label,output=status,
                    public=bool(safe),query=q if safe else '',key=h))
    return rows


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=('cal','review'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    # Ustc physical 0/1 use CUDA logical 2/3 with model hard verification before allocation.
    s=a.stage
    if not file(s).is_file():write(file(s),cfg(s),tasks(s),a.physical)
    rows=suggestions(s)
    f=file(s).with_suffix('.csv')
    if not f.is_file():table(f,rows)
    print(utc(),len(rows),sum(x['public']for x in rows))
