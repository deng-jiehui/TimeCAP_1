"""Describe requested clues in the exact returned text. Separately inspect inventories, not labels."""
from value_publicationtrial import (RUN,TASKS,CLOSE,BOTH,MANDATORY,TITLE,PASSAGE,PRIMARY,LEARNED,
       TRIAL,mark,Path,read,publish,table,sha,np,SEED,SEEDS,program,prior,Counter,monotonic,utc,ArgumentParser,re)
from value_fragmentindex import text,provenance
from value_announced import ledger,BUFFER,NOTE,PILS,PAIRS
from value_topicviews import stemming
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
import value_fragmentindex,value_announced,value_topicviews

FOLDER=RUN/'audit'
FIELDS=(BOTH,TITLE,MANDATORY,PASSAGE,LEARNED)


def contains(what,body):
    def tokens(x):return {stemming(v)for v in re.findall('[a-z0-9]+',x.lower())if v not in ENGLISH_STOP_WORDS}
    terms=tokens(what)
    return len(terms),len(terms&tokens(body))


def inspect(t,at,word,body):
    # Verify a *past issuance*, not presence in the target window or active status.
    if t not in PILS or 'flash flood warning issued after 18z today'!=word.lower():return None
    office,zone=PILS[t]
    uplimit=at-1
    start=uplimit//86400*86400+18*3600
    matches=[m for m in ledger()['events']if m['region']==zone and m['office']==office[3:]
             and m['hazard']=='FF'and m['level']=='W'and start<m['at']-BUFFER and m['at']<at]
    return dict(match=len(matches),applicable=sum(m['printed_end']>at for m in matches),
                mention=int('flash flood'in body),warning=int('warning'in body),
                phrase=int('flash flood warning'in body),office=office,zone=zone,
                county=PAIRS[zone],time_of_day=int(at%86400))


def audit():
    tic=monotonic();f=FOLDER/'complete.json';traces=RUN/CLOSE/'complete.json'
    spec=dict(script=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),stage=CLOSE,
         queries=sha(mark(TRIAL,CLOSE)),record=sha(traces),announcements=sha(NOTE),
         src=[sha(Path(x.__file__))for x in (value_fragmentindex,value_announced,value_topicviews)])
    if f.exists():
        a=read(f);assert a['spec']==spec
        for k,v in a['files'].items():assert sha(FOLDER/(k+'.csv'))==v
        return
    rows=[];events=[]
    for t in TASKS:
        z=prior(t,CLOSE)
        trace=traces.parent/(t+'.json');p=trace.with_suffix('.npz')
        assert sha(trace)==read(traces)['files'][t]and sha(p)==read(trace)['file']
        with np.load(p,allow_pickle=False)as d:g=dict(d)
        np.testing.assert_equal(z['ids'],g['ids'])
        for k in FIELDS:
            j=g['arms'].tolist().index(k)
            for i in np.flatnonzero(g['seen'][j]):
                q=g['actual'][j,i];assert q>=0
                subject,word=program(t)[q];a,b=g['segment'][j,i],g['ref'][j,i]
                s=int(z['times'][i])
                left=provenance(a);right=provenance(b)
                assert left[:4]==right[:4]and left[1]<s
                body=' '.join(text(a).lower().split())
                tokens,count=contains(word,body)
                same=contains(word,text(b))[1]
                rows.append(dict(task=t,arm=k,position=int(i),query=int(q),source=left[2],
                      age_sec=s-left[1],time=s,length=len(body),terms=tokens,covered=count,
                      typical_covered=same,identical=int(a==b),
                      changed=int(g['modified'][j,i]),changed_class=int(g['flip'][j,i])))
                if k==BOTH:
                    item=inspect(t,s,word,body)
                    if item:events.append(dict(task=t,position=int(i),source=left[2],**item))
    files={k:table(FOLDER/(k+'.csv'),v)for k,v in [('material',rows),('checks',events)]}
    publish(f,dict(spec=spec,files=files,utc=utc(),seconds=monotonic()-tic))
    print('announcements',len(events),Counter(e['source']for e in events))
    for k in ('match','applicable','mention','warning','phrase'):
        print(k,sum(e[k]for e in events))


if __name__=='__main__':
    ArgumentParser().parse_args()
    audit()
