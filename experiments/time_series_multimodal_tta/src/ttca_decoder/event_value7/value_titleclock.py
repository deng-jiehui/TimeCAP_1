"""Separate the visible time and publisher from what the archived headline actually says."""
from value_eventclock import (HOME,EARLY,TRAIN,CLOSE,STARTS,SEED,SEEDS,TASKS,SETUP,DAY,
    monotonic,utc,Path,sha,digest,np,data,labels,publish,save_npz,table,ArgumentParser,lru_cache,
    signature,clean,read,lookup,normalize,heading,informative,META,vi,storage,calendar,state,
    text,Counter,defaultdict,DIM,PLANNED,TODAY,SCHEDULED,CAUSES,marker,receipt,catalog,volume)
import value_eventclock
from replay_data import stamp

ROOT=HOME/'headlines'
LABEL='report_clock_'
WHEN='when'
WORDS='words'
AUDIT=(WHEN,WORDS)


def divide(message):
    note,separator,title=message.partition('. Title:')
    assert separator and note.startswith('Available by ')and '. Released by ' in note
    contents=clean(title);assert contents
    return {WHEN:note+'.',WORDS:contents}


@lru_cache(3)
def versions(s):
    c=catalog(s);mapping={}
    for t in TASKS:
        for r in c['tasks'][t]['rows']:
            if r['kind']==PLANNED:continue
            key=r['head']
            if key not in mapping:
                split=divide(c['terms'][key])
                assert split[WHEN]==clean('Available by '+stamp(r['time'])+'. Released by '+r['issuer']+'.')
                mapping[key]=split
    return mapping


def messages(s):
    return list(dict.fromkeys(q[k]for q in versions(s).values()for k in AUDIT))


def spec(s):
    return dict(seed=SEED,seeds=list(SEEDS),phase=s,script=sha(Path(__file__)),setup=sha(SETUP),
          code=sha(Path(value_eventclock.__file__)),documents=sha(marker(s)),order=digest(messages(s)))


def note(s):return META/(LABEL+s+'.json')


def build(s,physical):
    # Common code verifies physical 0/1, logical 2/3 and RTX 3090 UUID before loading.
    with storage():vi.ingest(LABEL+s,messages(s),physical,spec(s))


@lru_cache(3)
def vectors(s):
    assert read(note(s))['spec']['training']==spec(s)
    with storage():return vi.check_vectors(messages(s),note(s))


def rows(t,s):
    links=versions(s);x=vectors(s);v=catalog(s)['tasks'][t]['rows']
    d=volume(t,s);n=len(v);cols={k:np.zeros((n,DIM),np.float32)for k in AUDIT}
    for i,r in enumerate(v):
        if d['planned'][i]:
            assert r['kind']==PLANNED
            continue
        for k in AUDIT:cols[k][i]=x[signature(links[r['head']][k])]
    assert len(d['owner'])==n
    for k in AUDIT:np.testing.assert_allclose(np.linalg.norm(cols[k],axis=1),(~d['planned']).astype(float),atol=.003)
    return cols


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('phase',choices=STARTS)
    p.add_argument('--physical',type=int,required=True,choices=(0,1))
    a=p.parse_args();build(a.phase,a.physical)
