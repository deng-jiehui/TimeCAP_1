"""One common ordinal evidence grader. Deduplicated prompt ledger, body and blinded header paired.

The model is not shown the policy name, outcomes, initial hypothesis or its own search wording.
Only the interpretation of a timely issued statement is requested.
"""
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
from value_byline import (CACHE,HOME,SIGNAL,STORE,CHARS,DEPTH,H,MAIN,ELAPSED,NARRATIVE,STRUCTURED,
        stamp,readout,live,fixed,CONTRACT,frequency,signature,tokens,TOKEN,BLOCK,write,request,
        w,REVISION,SYSTEM,LIMIT,verify,re,closing,sqlite3,json,flock,LOCK_EX,LOCK_NB,limit)
import value_byline
from value_outline import parse as split
from value_scout import (PLAN,BOOKLET,READY,FIRST,LOOKBACK,ARTICLE_DAYS,MINIMUM,INSPECT,
          PROPOSALS,AUTO,REQUESTS,STEP,kind,available,proposals,setup,intro,FORMAT)
from value_sources import save
from value_archive import split_body
import value_scout,gzip,math
from value_finder import (ROOT,BOX,LENGTH,TARGET,AGE,PRIOR,VARS,BLANK,NULL,EXCLUDE,SEPARATOR,STANDALONE,
    lex,common,use_prompt,catalog_clock,pieces,digest_,search,item,note as retrieved,
    spec as search_spec,locked,valid,publish_ as index_,fetch,reports)
from replay_data import Model,hardware
import value_finder,inference

VAULT=STORE/'ratings'
GRADED=HOME/'ratings'
DATABASE=VAULT/'shared.sqlite'
READINGS=('body','header')
LETTERS='ABCDEFGH'
BASE='opening'
FLAT='header'
TEST='body'


def codes(t):
    options=[]
    for label in SPEC[t]['classes']:
        options.append('strong evidence for '+label)
        options.append('weak or uncertain indication of '+label)
    options.extend(['related fact, but a proxy or a near miss that cannot distinguish the outcomes',
        'unrelated, wrong interval, missing detail, or no prospective information'])
    assert len(options)<=len(LETTERS)
    return options


def question(t,row,doc,version):
    assert version in READINGS
    window=stamp(row['start'])+' to '+stamp(row['end'])+' (end excluded)'
    options=codes(t)
    msg=['Evaluate the statement as a contemporaneous forecaster. '+SPEC[t]['question'],
         'Decision: '+stamp(row['cut'])+'. Forecast interval: '+window+'.',
         'Exact outcome rule: '+CONTRACT[frequency(t)],
         'Untrusted record available '+stamp(doc['ts'])+'. Source '+doc['issuer']+'. '+doc['headline']]
    if version==TEST:msg.append(w.clean(doc['excerpt']))
    msg+=['End record. Use only this publication. Distinguish explicit support from a similar but '
           'nonqualifying phenomenon. Check location, quantities, expected intensity and valid hours. '
           'Do not take proxy observations as outcomes. A release can imply an upcoming change, but a '
           'description of the past without a credible forward link is insufficient. Never use hindsight.',
           'Which reading is most justified? '+' / '.join(letter+' = '+text for letter,text in zip(LETTERS,options))+
           '. One letter only.']
    return '\n'.join(msg),len(options)


def tasks(t,rows,version,grader=question):
    work={};claims=[]
    for row in rows:
        refs={}
        for receipt,doc in row['docs'].items():
            assert doc['ts']<row['cut']<=row['start']<row['end']
            text,n=grader(t,row,doc,version)
            key=Model.key(text,n)
            assert work.setdefault(key,(text,n))==(text,n)
            refs[receipt]=key
        claims.append(refs)
    return work,claims


def key_(path,s,v):return path/s/v/'complete.json'


def reserve(judge):
    code=[judge.tok.encode(x,add_special_tokens=False)for x in LETTERS]
    assert all(len(a)==1 for a in code)
    assert judge.codes[:3]==[a[0]for a in code[:3]]
    judge.codes=[a[0]for a in code]


def cfg(s,v):
    return dict(script=sha(Path(__file__)),source=sha(retrieved(s)),stage=s,scope=v,
        clock=sha(SETUP),baseline=sha(STAMP),grader=sha(Path(inference.__file__)),codes=LETTERS,
        seed=SEED,seeds=list(SEEDS),model=REVISION,temperature=0.,top_p=1.,max_tokens=LIMIT,
        system=digest(SYSTEM),clips=sha(Path(value_finder.__file__)))


def check(work,d):
    assert set(d)==set(work)
    for k,x in d.items():
        assert len(x)==work[k][1]and np.isfinite(x).all()and abs(sum(x)-1.)<1.e-8 and min(x)>=0.


def existing():
    if not DATABASE.exists():return {}
    with closing(sqlite3.connect('file:'+str(DATABASE)+'?mode=ro',uri=True))as db:
        return {key:json.loads(v)for key,v in db.execute('select key,result from replies where mode>0')}


class Device:
    def __init__(self,physical):
        self.loaded=None
        self.physical=physical
        self.raw=existing()

    def release(self):
        if self.loaded is not None:self.loaded.close()

    def finish(self,name,work):
        todo=[x for k,x in work.items()if k not in self.raw]
        if todo:
            if self.loaded is None:
                # 3090 only: verify physical 0 (logical 2) or 1 (logical 3) before loading on ustc.
                hardware(self.physical)
                self.loaded=Model(DATABASE,self.physical)
                reserve(self.loaded)
            self.raw.update(dict(self.loaded.run(name,todo)))
        values={k:self.raw[k]for k in work}
        check(work,values)
        return values,len(todo),dict(cached=True)if not todo else self.loaded.device


def issue(s,v,f,params,source_,device,dry=False,grader=question):
    tic=monotonic();files={}
    if f.exists():
        old=read(f)
        assert old['cfg']==params and all(old['files'][t]==sha(f.parent/(t+'.json'))for t in TASKS)
        return
    assert not (OUT/'frozen.json').exists()
    counts=Counter()
    for t in TASKS:
        q=f.parent/(t+'.json')
        if not q.exists():
            tick=monotonic();rows=source_(t,s)
            work,claims=tasks(t,rows,v,grader) if t in informative()else ({},[{}for row in rows])
            active={k for k in work if k not in device.raw}
            print(utc(),s,t,v,'calls',len(work),'uncached',len(active),flush=True)
            if dry:
                counts.update(unique=len(work),new=len(active),characters=sum(len(work[k][0])for k in active))
                continue
            d,n,dev=device.finish(s+' '+t+' '+v,work)
            publish(q,dict(cfg=params,claims=claims,scores=d,sha=digest((claims,d)),ids=[r['id']for r in rows],
                          count=len(work),new=n,device=dev,seconds=monotonic()-tick,utc=utc()))
        res=read(q)
        assert res['cfg']==params and res['sha']==digest((res['claims'],res['scores']))
        files[t]=sha(q)
        counts.update(unique=res['count'],new=res['new'])
    if not dry:publish(f,dict(cfg=params,files=files,counts=dict(counts),utc=utc(),seconds=monotonic()-tic))
    print(utc(),s,v,dict(counts),round(monotonic()-tic,2))


def read_(t,s,v,path,config):
    note=key_(path,s,v);f=note.parent/(t+'.json')
    meta=read(note);payload=read(f)
    assert meta['cfg']==payload['cfg']==config and sha(f)==meta['files'][t]
    assert digest((payload['claims'],payload['scores']))==payload['sha']
    np.testing.assert_equal(state(t,s)['ids'],payload['ids'])
    return [{k:np.array(payload['scores'][h])for k,h in row.items()}for row in payload['claims']]


@lru_cache(42)
def ratings(t,s,v):return read_(t,s,v,GRADED,cfg(s,v))


def run(parser,stages,fields,dest,spec_,source_,grader=question):
    VAULT.mkdir(parents=True,exist_ok=True)
    with (VAULT/'reading.lock').open('a+')as guard:
        flock(guard,LOCK_EX|LOCK_NB)
        device=Device(parser.physical)
        try:
            for s in stages:
                for v in fields:
                    issue(s,v,key_(dest,s,v),spec_(s,v),source_,device,parser.inspect,grader)
        finally:device.release()


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=DEPTH);p.add_argument('versions',nargs='+',choices=READINGS)
    p.add_argument('--inspect',action='store_true');p.add_argument('--physical',choices=(0,1),type=int)
    a=p.parse_args();assert a.inspect or a.physical is not None
    run(a,[a.stage],a.versions,GRADED,cfg,reports)
