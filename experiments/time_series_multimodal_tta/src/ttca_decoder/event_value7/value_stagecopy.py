"""Isolate the second phase of the common reader on an idle 3090. No shared SQLite writer.

The early, feedback and calibration manifests have disjoint exact prompts. Check this before
allowing separate ledgers. Stages depend on the same precommitted acquisition and grading rules.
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
from value_bench import (VAULT,GRADED,DATABASE,READINGS,LETTERS,BASE,FLAT,TEST,codes,question,
          tasks,key_,reserve,cfg as readcfg,check,existing,Device,issue,read_ as raw,ratings)
import value_bench
from unittest.mock import patch

DISTINCT=('early','fit','cal')
AUDIT=GRADED/'disjoint.json'
ALLOCATION=VAULT/'by_stage'


def params():
    return dict(script=sha(Path(__file__)),stage=list(DISTINCT),modes=list(READINGS),seed=SEED,
              prediction=[readcfg(s,v)for s in DISTINCT for v in READINGS])


def scan():
    tic=monotonic();spec=params();all_={};record=[]
    if AUDIT.exists():
        assert read(AUDIT)['spec']==spec
        return
    assert not (OUT/'frozen.json').exists()
    for s in DISTINCT:
        for v in READINGS:
            unique=set();chars=0
            for t in TASKS:
                if t not in informative():continue
                jobs,_=tasks(t,reports(t,s),v)
                assert not unique.intersection(jobs)
                unique.update(jobs)
                chars+=sum(len(txt)for txt,n in jobs.values())
            assert not set(all_).intersection(unique)
            all_.update(dict.fromkeys(unique,(s,v)))
            entry=dict(stage=s,scope=v,n=len(unique),chars=chars,hash=digest(sorted(unique)))
            record.append(entry)
            print(utc(),s,v,len(unique),chars)
    publish(AUDIT,dict(spec=spec,rows=record,seconds=monotonic()-tic,utc=utc()))


def run(s,versions,physical):
    assert s in DISTINCT[1:] and read(AUDIT)['spec']==params()
    repo=ALLOCATION/s
    repo.mkdir(parents=True,exist_ok=True)
    # Prevent races with the original or any repeated stage. The common early job holds a different
    # SQLite file. Fulfil exactly the same versioned outputs for this nonoverlapping set of keys.
    with (repo/'stage.lock').open('a+')as guard:
        flock(guard,LOCK_EX|LOCK_NB)
        with patch.object(value_bench,'DATABASE',repo/'answers.sqlite'):
            device=Device(physical)
            try:
                for v in versions:
                    note=key_(GRADED,s,v)
                    if not note.exists():
                        old=set()
                        with closing(sqlite3.connect('file:'+str(DATABASE)+'?mode=ro',uri=True))as db:
                            for key,mode in db.execute('SELECT key,mode FROM replies'):
                                if mode>0:old.add(key)
                        for t in informative():
                            work,_=tasks(t,reports(t,s),v)
                            assert not set(work).intersection(old)
                    # On ustc physical 3090 0 and 1 map to CUDA 2 and 3. Device.finish verifies before loading.
                    issue(s,v,note,readcfg(s,v),reports,device)
            finally:device.release()


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=('scan','fit','cal'));p.add_argument('versions',nargs='*')
    p.add_argument('--physical',choices=(0,1),type=int)
    a=p.parse_args()
    if a.stage=='scan':scan()
    else:
        assert a.physical is not None and a.versions and all(v in READINGS for v in a.versions)
        run(a.stage,a.versions,a.physical)
