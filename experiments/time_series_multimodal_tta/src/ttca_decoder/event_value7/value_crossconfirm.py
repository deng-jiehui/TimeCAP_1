"""After search, ask for a verifiable receipt. Never turn a free-text miss into a financial claim."""
from value_crossproposal import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,WORK,BANK,BULLETIN,LIVE,SERIES,PANEL,scope,calendar,
    TRAINED,MISPAIRED,AVERAGE,AXES,UNIT,K,RIDGE,stop,panel,receipt,eligible,aligned,archive,
    estimates,inputs,regions,SPEC,combine,prior,TRAIN,EARLY,CLOSE,batches,subset_,possible,
    pay,amounts,accepted,MAXIMUM,TOL,ENOUGH,PRIMARY,PRIOR,COMP,REDACT,ALWAYS,starting,strict,mark,
    freeze,metadata,review_calibration,evaluate,reserve,result,pick,write,request,REVISION,SYSTEM,LIMIT,
    storage,vi,META,signature,re,TOPIC,TEXT,FIRST,PAID,HIDDEN,MOVED,MOTIVE,plan,jobs_path,done_path,clean,
    prepare,question,fixed,LEVELS,FACTOR,BOTH,NO_TOPIC,NO_WORD,NEITHER,SHUFFLED,FLIPPED,Counter,
    control,normal,shift,fit_step,initial,ROUTES,OBSERVED,query,canon,order,SUMMARY,run,credit,witnesses)
import value_crosscredit,value_casequestions,value_gaugeask
from value_crossproposal import (TOPICS,FINAL,TOKENS,display,intro,sources_,interpreted,executed,
    code,cleanse,nearest,re as regex)
import value_crossproposal

DIRECTORY=WORK/'confirmation'
CLOSED=DIRECTORY/'settlement.json'
STATS='ranked'
EXTRA='ranked_written'
SCHEME=FACTOR|{EXTRA:(STATS,PAID)}


def supported(h):
    return h['valid']&h['usable'].any(0)


def alternatives(h,a,b):
    return h['corr'][:,:,a,b]*np.sqrt(h['counts'])


def statistical(h,r):
    v=supported(h)
    potential=np.abs(alternatives(h,r['a'],r['b']))
    allowed=np.flatnonzero(v)
    if not len(allowed):return -1,-1
    i=np.argsort(-potential.ravel()[allowed],kind='stable')
    order=r['aim']+len(MOTIVE)*int(r['a']>r['b'])
    # Use a separate outcome where available rather than six identical candidates.
    j,k=np.unravel_index(allowed[i[order%len(i)]],v.shape)
    return int(j),int(k)


def feedback(t,r):
    a,b=r['a'],r['b']
    d=archive(t);h=credit(t);v=supported(h)
    scores=display(100.*h['corr'][:,:,a,b],v,r['arm'])
    lines=intro(t,r)+['Search text: '+(r['topic']or r['topic_status'])+'.']
    j=r['who'];e=r['event']
    if e<0:
        lines.append('Your draft selected no valid external witness.')
    else:
        matched='Printed code'if r['identified']else 'Unconfirmed nearest match only'
        history='No supported history for this result.'if not v[j,e]else 'Paired earlier data exist.'
        lines+=['Proposed interpretation: '+d['entities'][j]+' / '+d['events'][e]+'. '+matched+'. '+history]
    lines+=['You can change your question. Only printed outcomes will be verified, exactly as described. '
        'An outcome can be a useful indicator but cannot verify its possible cause. '
        'When the draft is unsupported, choose another plausible '
        'question or stop. All listed records have older evidence. The numbers are historical correlation '
        'x100 with the residual favoring the first class over the second. Either sign can help. '
        'A question mark means the number is withheld. Unlisted events for a witness cannot be ordered.']
    for k,txt in enumerate(d['events']):lines.append('E'+str(k)+' = '+txt)
    for i,key in enumerate(d['entities']):
        if not v[i].any():continue
        offers=['E'+str(k)+'('+str(scores[i,k])+')'for k in np.flatnonzero(v[i])]
        lines.append(str(key)+' '+d['meaning'][i]+' | '+' '.join(offers))
    lines+=['Confirm or replace the draft by returning only ONE listed witness code and ONE available '
            'event code, separated by a space. Use the codes, no description, no commentary. Or STOP.']
    return '\n'.join(lines)


def parse(raw,names,support):
    text=raw.strip().strip('`"').strip('. ').upper()
    if text=='STOP':return -1,-1,'stop'
    m=re.fullmatch(r'([A-Z0-9_]+)[\s|,:-]+E(\d{1,2})',text)
    if not m:return -1,-1,'invalid'
    j=code(m[1],names);k=int(m[2])
    if j<0 or k>=support.shape[1]or not support[j,k]:return -1,-1,'unavailable'
    return j,k,'ok'


def jobs(step):
    batch={t:{}for t in TASKS}
    if step==TOPIC:
        for r in interpreted():
            t=r['t'];i=str(r['slot'])
            batch[t].setdefault(i,{})[r['arm']]=feedback(t,r)
        return batch
    keyed={(v['t'],v['slot'],v['arm']):v for v in chosen()}
    for t in TASKS:
        for i,r in plan(t).items():
            d={}
            for label,(a,b)in SCHEME.items():
                x=keyed[t,int(i),a]
                if x['event']>=0:d[label]=sources_(t,r,x['who'],x['event'],b)
            batch[t][i]=d
    return batch


def cfg(step):
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),model=REVISION,limit=LIMIT,
        temperature=0.,top_p=1.,system=digest(SYSTEM),draft=sha(TOPICS),
        prior=sha(CLOSED)if step==TEXT else '',identity=sha(SUMMARY),scheme={k:list(v)for k,v in SCHEME.items()},
        ancestors=[sha(Path(q.__file__))for q in (value_crossproposal,value_crosscredit)])


def stage(step):
    b=prepare(DIRECTORY,step,cfg(step),lambda:jobs(step))
    v=read(jobs_path(DIRECTORY,step))
    print(utc(),step,v['size'],v['distinct'],v['longest'],flush=True)
    return b


@lru_cache(4)
def answers(step,physical=None):
    x=stage(step)
    return write(done_path(DIRECTORY,step),jobs_path(DIRECTORY,step),x,cfg(step),physical)


def options():
    a=answers(TOPIC);out=[]
    for r in interpreted():
        t=r['t'];i=str(r['slot']);d=archive(t);h=credit(t)
        raw=a[t][i][r['arm']]
        j,k,status=parse(raw,d['entities'],supported(h))
        out.append(dict(t=t,arm=r['arm'],slot=int(i),a=r['a'],b=r['b'],aim=r['aim'],
                        proposed=r['topic'],previous_who=r['who'],previous_event=r['event'],
                        raw=raw,status=status,who=j,event=k))
        if r['arm']==PAID:
            j,k=statistical(h,r)
            out.append(dict(t=t,arm=STATS,slot=int(i),a=r['a'],b=r['b'],aim=r['aim'],proposed='',
                     previous_who=-1,previous_event=-1,raw='',status='ok'if j>=0 else 'stop',who=j,event=k))
    return out


@lru_cache(1)
def chosen():
    spec=cfg(TOPIC)|dict(replies=sha(done_path(DIRECTORY,TOPIC)))
    if not CLOSED.exists():
        rows=options()
        publish(CLOSED,dict(spec=spec,rows=rows,key=digest(rows),summary=table(CLOSED.with_suffix('.csv'),rows)))
    d=read(CLOSED)
    assert d['spec']==spec and d['key']==digest(d['rows'])
    return d['rows']


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('step',choices=('prepare',TOPIC,'terms',TEXT))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.step in (TOPIC,TEXT):
        # Shared loader checks physical RTX 3090 0/1 -> logical 2/3 and UUID before model creation.
        assert a.physical is not None
        answers(a.step,a.physical)
    elif a.step=='prepare':stage(TOPIC)
    else:
        print(utc(),Counter((v['arm'],v['status'])for v in chosen()))
        stage(TEXT)
