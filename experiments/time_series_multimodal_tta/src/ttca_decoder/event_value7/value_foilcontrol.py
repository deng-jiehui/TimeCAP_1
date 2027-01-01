"""Automatic two-sided questions with the complete target definition and the same historical vocabulary."""
from value_foils import (ROOT,VAULT,DAY,SEED,SEEDS,TASKS,SPEC,Path,read,sha,utc,digest,publish,table,
       ArgumentParser,monotonic,defaultdict,Counter,OUT,lru_cache,query,storage,vi,signature,section,
       vector_text,DB,META,queries,clean,SOURCES,Vectors,sqlite3,closing,state,previous,catalogue,archive,
       BOOK,CONTRACT,frequency,np,fixed,limit,history,data,vectors,rows,paragraph,trials as baseline,
       CHECK,spec,FLEET as BASIC,GENERIC,PROMPTS,VERSIONS,options,SIDES,meaning)
import value_foils

TAG='contrast_control'
NAME=META/(TAG+'.json')
EXTRA=('definition','dictionary')
FLEET=(*BASIC,*EXTRA)


def text(t,r,side,mode):
    prefix=SPEC[t]['question']+' '+CONTRACT[frequency(t)]+'. '+r['title']+'. '
    answer=meaning(t,r['focus'],side)
    addition=' '.join(r[side])if mode=='dictionary'else ''
    return clean(prefix+answer+'. '+addition)


def controls(t):
    for i,r in enumerate(options(t)):
        for mode in EXTRA:
            if mode=='dictionary'and r['family']==GENERIC:continue
            a,b=(text(t,r,k,mode)for k in SIDES)
            yield dict(group=r['family'],title=r['title'],choice=i,focus=r['focus'],version=mode,
                  a=a,b=b,valid=bool(a and b and a!=b))


def trials(t):
    yield from baseline(t)
    yield from controls(t)


def texts():
    for t in TASKS:
        for d in controls(t):
            for k in ('a','b'):
                yield d[k]
                yield query(d[k])


def cfg():return dict(helpers=sha(Path(value_foils.__file__)),root=sha(CHECK),code=sha(Path(__file__)),seed=SEED)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--physical',required=True,type=int,choices=(0,1))
    # Only verified RTX 3090 physical 0/1 mapped to CUDA 2/3, same model checkpoint and index.
    with storage():vi.ingest(TAG,texts(),p.parse_args().physical,cfg())
    assert read(NAME)['spec']['training']==cfg()
