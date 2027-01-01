"""Return forward mistakes and a choice of competing subjects to the same frozen 9B proposer."""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
      training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from value_entrant import informative,STAMP
from value_assimilate import history,state,previous,controls,posterior,normal,residual
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_check import metrics
from value_atlas import HOUSE,BOOK,bank
from value_last import receipt as records
from value_backcast import absent
from hashlib import sha256
import value_atlas,value_assimilate,value_trials
from value_partition import (FOLDER,DESCRIPTOR,MEASURE,BULLETIN,CONTRACT,CALENDAR,
   AXES,SMOOTH,EPS,CAP,MEAN,MARGINAL,MINIMUM,matrix,partitions,proportions,move,
   load,mark as indexed,signal,fit)
from value_seek import write,request,w,REVISION,SYSTEM,LIMIT
from value_recipe import verify
from value_data import fixed
from value_casebook import CONTRACT as RULES,frequency
from value_assimilate import limit
import re,value_partition,value_seek,value_casebook
from value_outline import (HOME,STAGE,PROMPTS,TABLE,THEMES,BRIEFS,PRIOR,PAPERS,CONTEXT,SUBJECTS,ADVICE,
            keys,title,combined,describe,advice,shortlist,samples,FORMAT,ask,tag,jobs,parse,direct)
from value_precursor import vi,query as vectorize,storage,signature,META,DB,Vectors,sqlite3,closing
from value_voices import heading as oldheading,words as oldwords
from value_witnesses import entries as oldentries
from value_speechbank import TOKEN,BLOCK
import value_outline,value_precursor,value_voices
from value_earmarks import (EXTRA,MODES,RESOLUTION,labels,issued,tokens,joined,Search,
        docs,texts,publish_,match_literal,overlap,receipt)
import value_earmarks
from value_inspection import (INFO,FORECAST,HISTORY,TRAIN,BATCH,POS,FIRST,NARROW,BROADER,
    ALPHA,ARTIFICIAL,VARIATIONS,paid,rewards)
import value_inspection
from value_earmarks import config as search_cache

PAPER=HOME/'appeal'
WRITTEN=PAPER/'replies.json'
FINAL=PAPER/'index.json'
MODEL='coverage_revision'
SEAL=META/(MODEL+'.json')
OPTIONS=('blind','placebo','updated')
NAMES=OPTIONS+('lesson','question')
REFERENCE='updated'
LIMITED=10
POLICY='guided'
OUTSIDE='source'
TERMS='wording'


def results(t,a,j,version):
    r=rewards(t)
    fix=r['fix'][j,a];harm=r['harm'][j,a]
    b=r['brier'][j,a];l=r['likelihood'][j,a]
    direction=r['suggest'][j,a]
    prefix=combined(labels(t)[j])
    if version=='blind':return prefix
    return f'{prefix} (sign {direction:+.1f}; saved {b:+.2f} log {l:+.2f} right/wrong {fix}/{harm})'


def pick_replies(t,a):
    meta=labels(t);r=rewards(t)
    q=r['credit'][:,a]
    groups=Counter()
    ordered=[]
    for j in np.argsort(-q,kind='stable'):
        if q[j]<=0.:break
        issuer=meta[j]['issuer']
        if groups[issuer]:continue
        ordered.append(int(j));groups[issuer]+=1
        if len(ordered)==LIMITED:break
    return ordered


def feedback(t,a,v):
    ordered=pick_replies(t,a)
    seed=SEED+10*a
    rng=np.random.default_rng(seed)
    presented=rng.permutation(ordered).tolist()
    refs=np.roll(presented,1).tolist()if v=='placebo'else presented
    examples=[]
    for j,k in zip(presented,refs,strict=True):
        if v=='blind':examples.append(combined(labels(t)[j]))
        else:
            record=results(t,a,k,v)
            header=combined(labels(t)[k])
            examples.append(combined(labels(t)[j])+record[len(header):])
    return examples


def prompt(t,a,case,v):
    first=issued()[t][tag(a,case)][ADVICE]
    prior=direct()[t][tag(a,case)][ADVICE]
    suggestions=feedback(t,a,v)
    text=[describe(t,a),'Your earlier search was "'+w.clean(prior)+'".']
    if v!='blind':
        text.extend([advice(t,a,HISTORY),
              'A first positive sign means a large value supported A. We then tested on a later, separate '
              'historical block. "saved" is cumulative squared probability loss avoided; log is total log gain. '
              'Positive means better. The two counts are prior mistakes corrected and new mistakes introduced.'])
    if first['results']:
        j=first['results'][0]
        outcome=results(t,a,j,v)
        if v=='placebo' and pick_replies(t,a):
            # Keep the same original wording and prior hit, shift only the retrospective feedback.
            k=pick_replies(t,a)[-1]
            outcome=combined(labels(t)[j])+results(t,a,k,v)[len(combined(labels(t)[k])):]
        text.append('The archive actually returned: '+outcome)
    if suggestions:
        text.extend(['Other measurements found during training. These are examples, not a menu.']+suggestions)
    note=('Prioritize a real mechanism with stable probability improvement.'if case=='mechanism'else
          'Focus on correcting outright mistakes while retaining credible probability evidence.')
    text.extend([note+' Avoid incidental words, stale observations and false matches. You may replace both topic '
        'and wording. Name only ONE instrument, bulletin or kind of article. Give a precise measurement, period '
        'and valid location where applicable. Spell numbers in digits and include units. Do not mix stations.',
        FORMAT])
    return '\n'.join(text)


@lru_cache(1)
def tasks():
    return {t:{tag(a,c):{v:prompt(t,a,c,v)for v in OPTIONS}for a in range(len(keys(t)))
                  for c in SUBJECTS}for t in TASKS}


def spec():
    return dict(history=sha(INFO),inputs=sha(RESOLUTION),screen=sha(STAMP),settings=search_cache(),
          code=sha(Path(__file__)),policy=sha(Path(value_inspection.__file__)),cap=LIMITED,
          seed=SEED,seeds=list(SEEDS),cut=HISTORY,variants=list(OPTIONS),system=digest(SYSTEM),
          temperature=0.,top_p=1.,tokens=LIMIT,model=REVISION)


@lru_cache(1)
def proposals():
    raw=verify(WRITTEN,tasks(),spec())
    return {t:{k:{v:parse(a)for v,a in obj.items()}for k,obj in rows.items()}for t,rows in raw.items()}


def embed_cfg():
    return dict(training=spec(),saved=sha(WRITTEN),proposals=digest(proposals()),embedding=vi.EMB.name)


def cfg():
    p=embed_cfg()
    assert read(SEAL)['spec']['training']==p
    return dict(model=p,output=sha(SEAL),script=sha(Path(value_earmarks.__file__)))


@lru_cache(1)
def responses():
    assert FINAL.exists()
    return publish_(FINAL,cfg(),proposals())


if __name__=='__main__':
    parser=ArgumentParser();parser.add_argument('op',choices=('preflight','write','embed','resolve'))
    parser.add_argument('--physical',type=int,choices=(0,1))
    a=parser.parse_args()
    if a.op=='preflight':
        questions,_=request(tasks())
        print(utc(),len(questions),max(len(x[0])for x in questions.values()),digest(spec()))
    elif a.op=='resolve':
        publish_(FINAL,cfg(),proposals())
    else:
        # 3090 physical 0 or 1 map to logical 2 or 3. Both loaders check prior to initialization.
        assert a.physical is not None
        if a.op=='write':
            write(WRITTEN,spec(),tasks(),a.physical)
            print(utc(),Counter(p[0]for rows_ in proposals().values()for row in rows_.values()for p in row.values()))
        else:
            with storage():vi.ingest(MODEL,texts(proposals(),False),a.physical,embed_cfg())
