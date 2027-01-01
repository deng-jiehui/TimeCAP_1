"""Learn what a hit must actually mention. Each constraint is written before the historical payoff replay."""
from value_data import (OUT,SEED,SEEDS,TASKS,SPEC,SETUP,np,sha,Path,read,publish,table,
    monotonic,utc,ArgumentParser,digest,lru_cache,Counter,defaultdict,save_npz,training,vote,DAY)
from value_topicviews import (press,open_terms,DESK,CROWD,DIGITS,frequencies,stemming,PLAIN,subset,
       zeros,issued)
from value_lexfetch import retrieve as inventory,phase as acquired,address,STAGES,check_result
from value_lexprice import (ledger as ability,TRAINED,prepare as prior_data,observe as prior_read,VARS)
from value_actionloss import infer,measure,UNIT,EPSILON,evaluate,TRAIN,CLOSE,PHASES
from value_assimilate import state,posterior
from value_firmness import origin,PRIOR,PRIMARY
from value_purchases import plans as priced,DYNAMIC,act
from value_backcast import delivery,absent
from value_reachability import band,possible
from value_trials import freeze,mark as snapshot,pick,result,review_calibration,strict
from unittest.mock import patch
import value_topicviews,value_lexprice,value_lexfetch,value_actionloss
from value_liveissue import combine,ledger as recent,path as fresh,versions
from value_purchases import value as credibility
from value_lexbid import T0,T1,T2,ALL as POST
from value_topicviews import (clean_terms,open_terms,match,participants,USUAL,LEN,ALL as LATEST,
                     panel,tokenized,lexical)
from value_beats import book
from value_streamtext import MARK as INDEX,scope
from value_forumposts import connection
from value_seek import write,request,w,REVISION,LIMIT,SYSTEM
from value_recipe import verify
import value_liveissue,value_purchases,value_seek,value_recipe,value_streamtext
import re

BASE=OUT/'required_words'
HINTS=BASE/'feedback.json'
SUGGESTIONS=BASE/'writers.json'
CASES=BASE/'bindings.json'
RANK='rewards'
PERM='shifted'
BLIND='blind'
COUNTS='exposure'
RARE='specific'
COMMON='popular'
RESIDUAL='tracked'
LEARNED=(RANK,PERM,COUNTS,BLIND)
POLICIES=(*LEARNED,RARE,COMMON,RESIDUAL)
ACCEPT='search'
COHORT=6


def roots(t):
    # Eligibility is inherited from the original settled policy. No calibration or future query logs.
    keys,grid,_,_,_=inventory(t,TRAIN);h=ability(t)
    pos=credibility(h['brier'],h['net'],h['active'],np.ones((1,len(h['net']))))[0][0]>EPSILON
    return [j for j,r in enumerate(keys)if pos[j]and r['channel']in (DESK,CROWD)and
               r['side']==PLAIN and tuple(r['words'])!=LATEST and len(r['words'])>0]


def matches(q,con,db,i,words,cut,d,j):
    found=match(con,q,cut,' '.join(words))
    assert len(found)==d['bill'][i,j] and found[0]==d['latest'][i,j]and found[-1]==d['id'][i,j]
    pos={int(v):k for k,v in enumerate(q['seq'][found])}
    sql='SELECT seq,available,body FROM comments WHERE seq IN ('+','.join('?'for _ in pos)+')'
    out=np.zeros((len(found),len(words)))
    n=0
    for seq,stamp,text in db.execute(sql,list(pos)):
        assert q['at'][found[pos[seq]]]==stamp<cut
        x=Counter(lexical(tokenized(text)))
        out[pos[seq]]=[x[a]for a in words]
        n+=1
    assert n==len(found)
    return out


def feedback(frequency,residual):
    m=len(frequency)
    assert len(residual)==m and not np.any(frequency<0.)
    x=np.log1p(frequency);x-=x.mean(0)
    raw=x[:,:,None]*residual[:,None,:]
    return raw.sum(0)/np.sqrt((raw*raw).sum(0)+1.e-9)


def controls(names,counts,signal):
    n=np.array(counts);ids=np.flatnonzero(n>=COHORT)
    if not len(ids):return {k:''for k in (RARE,COMMON,RESIDUAL)}
    def top(x):return names[int(ids[x[ids].argmax()])]
    return {RARE:top(-n),COMMON:top(n),RESIDUAL:top(np.max(np.abs(signal),axis=1))}


def cues(t,q,c,db):
    z=state(t,TRAIN);keys,_,_,d,_=combine(t,TRAIN);memo=ability(t)
    start=int(memo['clock'][0])
    keep=np.flatnonzero(z['end']<start)
    assert not np.isin(keep,memo['example']).any()and np.array_equal(memo['episodes'][keep],keep)
    rows={}
    for j in roots(t):
        k=keys[j];terms=k['words'];words=list(terms)
        eligible=keep[d['hit'][keep,j]]
        if len(eligible)<COHORT:continue
        if k['channel']==DESK:
            ids=d['id'][eligible,j]
            x=frequencies(ids,[stemming(a)for a in terms],PLAIN)
            occurrences=(x>0).sum(0)
            full=int((x>0.).all(1).sum())
            number=len(x)
        else:
            batch=[matches(q,c,db,i,terms,int(z['times'][i]),d,j)for i in eligible]
            all_=np.concatenate(batch)
            occurrences=(all_>0).sum(0)
            full=int((all_>0.).all(1).sum())
            number=len(all_)
            x=np.array([(obs>0).mean(0)for obs in batch])
        y=memo['truth'][eligible];p=memo['pre'][eligible]
        delta=np.eye(p.shape[-1])[y]-p
        scores=feedback(x,delta)
        false=feedback(x,np.roll(delta,max(1,len(y)//2),axis=0))
        rows[str(j)]=dict(source=k['channel'],words=words,periods=len(eligible),records=number,
                occur=occurrences.tolist(),complete=full,eligibility=start,last=int(z['end'][eligible].max()),
                controls=controls(words,occurrences,scores),scores=scores.tolist(),placebo=false.tolist())
    return rows


def params():
    return dict(code=sha(Path(__file__)),early=sha(fresh(TRAIN)),initial=sha(TRAINED),posts=sha(INDEX),
        shift='half of settled residual records',minimum=COHORT,seed=SEED,seeds=list(SEEDS),
        modules=[sha(Path(m.__file__))for m in(value_topicviews,value_streamtext,value_purchases,
               value_liveissue,value_lexfetch,value_lexprice)])


def prepare():
    start=monotonic()
    if HINTS.exists():assert read(HINTS)['spec']==params();return
    rows={}
    with open_terms()as(c,q),connection()as db:
        for t in TASKS:
            rows[t]=cues(t,q,c,db)
            print(utc(),t,'eligible queries',len(roots(t)),len(rows[t]),
                   'supported prompts',round(monotonic()-start,2),flush=True)
    publish(HINTS,dict(spec=params(),work=rows,seconds=monotonic()-start,utc=utc()))


@lru_cache(1)
def hints():
    a=read(HINTS);assert a['spec']==params();return a['work']


def demand(t,row,level):
    lines=['Specify what must be mentioned in a historical search result.',
          'Forecast question: '+SPEC[t]['question'],'Search service: '+book()[t][row['source']],
          'Existing keywords: '+', '.join(row['words'])+'. Any single one currently qualifies a record.']
    if level!=BLIND:
        lines.append('Early replay: '+str(row['complete'])+' of '+str(row['records'])+
                ' returned records contained every keyword. Counts below are records containing each word.')
        if level in (RANK,PERM):
            lines.append('After each count are noisy historical associations with prediction errors. '
               'Positive means more of that outcome than expected, negative means less. Outcome order: '+
               ' / '.join(SPEC[t]['classes'])+'.')
        for j,a in enumerate(row['words']):
            score=row['placebo'if level==PERM else 'scores'][j]
            tag=' | '+', '.join('%+.2f'%b for b in score)if level in (RANK,PERM)else ''
            lines.append(a+' '+str(row['occur'][j])+tag)
    lines.append('Which single word must occur to identify the essential subject of this search, '
       'not an incidental match? Prefer a precise object, event or indicator. Use an existing keyword or a '
       'better searchable term. Use one English word, without punctuation, or STOP if no word is defensible.')
    return '\n'.join(lines)


def jobs():
    return {t:{j:{k:demand(t,row,k)for k in LEARNED}for j,row in m.items()}for t,m in hints().items()}


def settings():
    return dict(data=sha(HINTS),model=REVISION,code=sha(Path(__file__)),limit=LIMIT,temp=0.,top_p=1.,
          system=digest(SYSTEM),api=sha(Path(value_seek.__file__)),seed=SEED,seeds=list(SEEDS))


def parse(text):
    status,word=w.decode(text)
    if status!=ACCEPT:return status,''
    word=word.strip().lower()
    if (not re.fullmatch(r'[a-z][a-z0-9]{1,23}',word)or clean_terms(word)!=(word,)or
             lexical(tokenized(word))!=[word]):return 'invalid',''
    return ACCEPT,word


def assemble():
    cfg=dict(spec=settings(),response=sha(SUGGESTIONS))
    if CASES.exists():assert read(CASES)['spec']==cfg;return
    raw=verify(SUGGESTIONS,jobs(),settings())
    table_={};summary=[]
    for t,d in hints().items():
        active={}
        for j,r in d.items():
            a={k:parse(raw[t][j][k])for k in LEARNED}
            a.update({key:(ACCEPT if term else 'empty',term)for key,term in r['controls'].items()})
            active[j]={k:dict(status=g,anchor=w)for k,(g,w)in a.items()}
        table_[t]=active
        for k in POLICIES:
            n=Counter(r[k]['status']for r in active.values())
            summary.append(dict(task=t,arm=k,total=len(active),valid=n[ACCEPT],stop=n['stop'],
               failed=len(active)-n[ACCEPT]-n['stop'],novel=sum(r[k]['anchor']!=''and
                 r[k]['anchor']not in d[j]['words']for j,r in active.items())))
    for k in POLICIES:
        print(k,*(sum(v[a]for v in summary if v['arm']==k)for a in('total','valid','stop','failed','novel')))
    publish(CASES,dict(spec=cfg,cases=table_,summary=table(CASES.with_suffix('.csv'),summary),utc=utc()))


def bindings():
    r=read(CASES)
    assert r['spec']==dict(spec=settings(),response=sha(SUGGESTIONS))
    return r['cases']


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('mode',choices=('prepare','write','assemble'))
    p.add_argument('--physical',type=int,choices=(0,1))
    x=p.parse_args()
    if x.mode=='prepare':prepare()
    elif x.mode=='assemble':assemble()
    else:
        a=jobs();print(utc(),len(request(a)[0]),'distinct prompts',flush=True)
        if x.physical is not None:write(SUGGESTIONS,settings(),a,x.physical)
