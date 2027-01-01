"""Counterfactual search lessons. Distinguish what a matched story says from merely naming its topic."""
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
from value_data import CACHE
from value_actionloss import partitions
from value_speechbank import BLOCK
from value_forumposts import FINAL
from value_entrant import informative
from scipy.sparse import csr_matrix
import value_forumposts
from value_underlay import (ROOT,LOCAL,marker as token_stamp,text_ok,catalogue,orders,counts)
from value_demands import roots as funded
from value_purchases import ENOUGH
from value_actionloss import REGULARIZATION,condition
import value_underlay,value_demands

NOTES=ROOT/'lessons.json'
WRITING=ROOT/'suggestions.json'
READY=ROOT/'probes.json'
ARM='errors'
FAKE='rotated'
HITS='common'
AUTO='score'
FAKEAUTO='placebo'
COLD='unprompted'
MODELS=(ARM,FAKE,HITS,COLD)
GROUPS=(*MODELS,AUTO,FAKEAUTO)
ANSWER='search'
FLOOR=6
WORDS=12
CAP=3
HEAD='A'
TAIL='B'


def directions(tags,grid,j,p):
    index={tags[i][0]for rows in grid.values()for i in np.flatnonzero((rows==j).any(1))}
    top=list(map(int,(-p.mean(0)).argsort(kind='stable')))
    a=int(min(index))if len(index)==1 else top[0]
    b=next(u for u in top if u!=a)
    return a,b


def eligible(v,words,mask):
    # Vocabulary, support and frequencies depend on settled receipts only.
    block=set(map(stemming,words))
    return np.array([int(j)for j in np.flatnonzero(mask)if text_ok(str(v[j])) and
                    stemming(str(v[j]))not in block],int)


def score(bits,control,residue):
    # Remove a predictable word count from the prior, exposure volume, and the old reader's scalar.
    d=control.shape[1];penalty=np.diag([EPSILON]+[REGULARIZATION]*(d-1))
    proj=np.linalg.solve(control.T@control+penalty,control.T@bits)
    x=bits-control@proj
    prod=x*residue[:,None]
    return prod.sum(0)/np.sqrt(EPSILON+np.square(prod).sum(0))


def ranked(names,signal,f):
    def order(s):
        ids=np.lexsort((names,-f,-s))
        return [str(names[j])for j in ids if s[j]>EPSILON][:WORDS]
    return [order(signal),order(-signal)]


def history_for(t):
    if t not in informative():return {}
    z=state(t,TRAIN);old=ability(t)
    keys,grid,tags,d,_=combine(t,TRAIN);start=int(old['clock'][0])
    chosen=funded(t)
    first=np.flatnonzero(z['end']<start)
    assert not np.intersect1d(old['example'],first).size and z['end'][first].max()<start
    # Restrict the expensive proposal pool to questions already qualifying for an offer.
    # The selection itself uses the full fit region. Do not interpret its replay as a held-out score.
    out={}
    for j in chosen:
        row=keys[j];ids=first[d['hit'][first,j]]
        if len(ids)<2*FLOOR:continue
        names,x,ok=counts(t,TRAIN,d,row,j)
        x=x[ids].tocsr();x.eliminate_zeros()
        f=x.getnnz(0);cols=eligible(names,row['words'],(f>=FLOOR)&(f<=len(ids)-FLOOR))
        if not len(cols):continue
        keep=names[cols].astype(str);support=f[cols]
        bits=(x[:,cols].toarray()>0).astype(float)
        y=old['truth'][ids];p=old['pre'][ids]
        a,b=directions(tags,grid,j,p)
        delta=(np.eye(p.shape[1])[y]-p)
        residue=delta[:,a]-delta[:,b]
        if len(np.unique(y))<2:continue
        volume=np.log1p(x.sum(1).A1);volume-=volume.mean()
        r=d['raw'][ids,j,2 if row['channel']==CROWD else 0]
        control=np.column_stack([condition(p),volume,r-r.mean()])
        valid=score(bits,control,residue)
        perm=score(bits,control,np.roll(residue,len(ids)//2))
        common=np.lexsort((keep,-support))[:2*WORDS]
        out[str(j)]=dict(service=row['channel'],words=list(row['words']),a=a,b=b,
           n=len(ids),eligible=len(cols),before=start,settled=int(z['end'][ids].max()),
           errors=ranked(keep,valid,support),rotated=ranked(keep,perm,support),
           common=keep[common].tolist(),freq=support[common].tolist())
    return out


def config():
    return dict(version=sha(Path(__file__)),queries=sha(TRAINED),texts=sha(token_stamp(TRAIN)),
       reader=sha(fresh(TRAIN)),parents=[sha(Path(m.__file__))for m in
           (value_underlay,value_demands,value_liveissue,value_purchases,value_actionloss)],
       seed=SEED,seeds=list(SEEDS),frequency=FLOOR,limit=WORDS,words=CAP,training=TRAIN)


def prepare():
    tic=monotonic();cfg=config()
    if NOTES.exists():assert read(NOTES)['spec']==cfg;return
    x={}
    for t in TASKS:
        x[t]=history_for(t)
        print(utc(),t,len(x[t]),'eligible sets',round(monotonic()-tic,2),flush=True)
    publish(NOTES,dict(spec=cfg,work=x,utc=utc(),seconds=monotonic()-tic))


@lru_cache(1)
def lessons():
    a=read(NOTES);assert a['spec']==config();return a['work']


def prompt(t,r,mode):
    label=SPEC[t]['classes']
    lines=[SPEC[t]['question'],'Available evidence: '+book()[t][r['service']],
      'Current search keywords: '+' '.join(r['words'])+'.',
      'A report can mention this subject in opposite situations. Identify facts to check in a result.',
      'Situation A: '+label[r['a']]+'. Situation B: '+label[r['b']]+'.']
    if mode in (ARM,FAKE):
        lines+=['In '+str(r['n'])+' earlier search results these words accompanied underprediction of each situation,'
          ' controlling for routine forecasts, volume and the earlier reading. Some are coincidences.']
        for sign,terms in zip((HEAD,TAIL),r[mode]):lines.append(sign+' cues: '+', '.join(terms)+'.')
    if mode==HITS:lines+=['Frequent words in earlier results: '+', '.join(r[HITS])+'.']
    lines+=['Write two contrasting sets of searchable words. A then B. Choose literal clues to what is happening, '
          'not metadata. Use your own words when helpful. No dates or proper names of specific past events.',
          'Write only 1 to 3 single English keywords for A followed by a slash and 1 to 3 for B. '
          'No labels, no punctuation except that slash. If you cannot give both, write STOP.']
    return '\n'.join(lines)


def jobs():
    return {t:{j:{mode:prompt(t,r,mode)for mode in MODELS}for j,r in opts.items()}
           for t,opts in lessons().items()}


def specs():
    return dict(questions=sha(NOTES),model=REVISION,code=sha(Path(__file__)),temperature=0.,top_p=1.,
       limit=LIMIT,system=digest(SYSTEM),setup=sha(Path(value_seek.__file__)),seed=SEED,seeds=list(SEEDS))


def valid(groups):
    if len(groups)!=2 or any(not 1<=len(g)<=CAP for g in groups):return False
    for g in groups:
        if len(g)!=len(set(g))or any(not text_ok(x)for x in g):return False
    return not set(map(stemming,groups[0])).intersection(map(stemming,groups[1]))


def parse(line):
    status,y=w.decode(line)
    if status!=ANSWER:return dict(status=status,groups=[])
    groups=[g.lower().replace(',',' ').split()for g in y.split('/')]
    return dict(status=ANSWER,groups=groups)if valid(groups)else dict(status='invalid',groups=[])


def control(row,mode,amount=None):
    pairs=row[ARM if mode==AUTO else FAKE]
    if amount is None:amount=[CAP,CAP]
    groups=[x[:n]for x,n in zip(pairs,amount)]
    if valid(groups):return dict(status=ANSWER,groups=groups)
    return dict(status='stop',groups=[])


def assemble():
    cfg=dict(spec=specs(),answers=sha(WRITING))
    if READY.exists():assert read(READY)['spec']==cfg;return
    raw=verify(WRITING,jobs(),specs());counts_=defaultdict(Counter);cases={}
    for t,items in lessons().items():
        cases[t]={}
        for j,row in items.items():
            a={k:parse(v)for k,v in raw[t][j].items()}
            for k in (AUTO,FAKEAUTO):a[k]=control(row,k)
            for k,v in a.items():counts_[k][v['status']]+=1
            cases[t][j]=a
    publish(READY,dict(spec=cfg,items=cases,counts=dict(counts_),utc=utc()))
    print(utc(),dict(counts_))


@lru_cache(1)
def recipes():
    v=read(READY)
    assert v['spec']==dict(spec=specs(),answers=sha(WRITING))
    return v['items']


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('mode',choices=('prepare','write','assemble'))
    p.add_argument('--physical',type=int,choices=(0,1));x=p.parse_args()
    if x.mode=='prepare':prepare()
    elif x.mode=='assemble':assemble()
    else:
        a=jobs()
        print(utc(),len(request(a)[0]),'prompts',flush=True)
        if x.physical is not None:write(WRITING,specs(),a,x.physical)
