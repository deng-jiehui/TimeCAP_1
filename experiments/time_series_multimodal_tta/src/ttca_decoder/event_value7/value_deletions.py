"""Independent cache only for omissions. Verify disjoint prompts before using a second RTX 3090."""
from value_data import (OUT,CACHE,SEED,SEEDS,TASKS,SPEC,SETUP,np,sha,Path,read,publish,table,
    monotonic,utc,ArgumentParser,digest,lru_cache,Counter,defaultdict,save_npz,training,vote,DAY,
    input_path,limits,prefix,data,stats)
from value_entrant import informative,STAMP
from value_assimilate import state,posterior
from value_firmness import origin,PRIMARY,PRIOR
from value_livebid import TRIAL as PREMIUM,GRANDFATHER,RESEARCH
from value_measurement import (base as incumbent,CLOUD,MODE)
from value_liveissue import versions,SERIAL
from value_trials import freeze,mark as snapshot,pick,result,review_calibration,strict
from value_actionloss import (UNIT,MAXIMUM,infer,evaluate,EPSILON,START,TRAIN_WIDTH)
from value_wager import joined,frames
from value_pricedesk import EARLY,TRAIN,CLOSE,PHASES
from value_backcast import delivery,absent,moved
from value_speechbank import (source as articles,articles as recover,ids as visible,signature,BLOCK,SIGN)
from value_topicviews import stemming
from value_seek import write,request,w,REVISION,SYSTEM,LIMIT
from value_recipe import verify
from replay_data import Model,hardware,stamp,flock,LOCK_EX,LOCK_NB
from replay_read import add_neutral
import value_seek,value_speechbank,value_liveissue,value_assimilate
import gzip,re,json,os,sqlite3
from datetime import datetime,timezone
from contextlib import ExitStack,closing
from itertools import product,chain
from hashlib import sha256
from scipy.special import softmax
from scipy.sparse import csr_matrix
from value_passagebank import (ROOT,SECRET,INVENTORY,ARCHIVE,INDEX,CEILING,READER,STARTS,MAX_AGE,
       tokens,key,terms,records,book,docrows,segment,retrieve)
import value_passagebank
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from value_phraseplanseq import (FIRST,LESSONS,WRITER,SIGNED,ASK,MISTAKE,SHAM,COLD,ACTOR,MECHANICAL,RAW,STANDARD,
       OPTIONS,USE,DISPLAY,EXAMPLE,NEEDS,focus,lessons,phrases,early,residual,targets,resolve)
import value_phraseplanseq
from value_directquote import (FILES,CLAIM,CATEGORIES,PARTS,K1,B,WINDOW,WORK,scope,assigned,query_matrix,
          issues,validate,mark as found,load as loaded)
import value_directquote
from replay_data import clean
from value_witnessline import (FOLDER,MODEL_CACHE,LOCK,BODY,SENTENCE,COVER,LENGTH,TITLE,ALL,REMOVED,
       deletion,describe,prompt,prepare as prompts,jobs,stamp_for,validate_values,inference,run,final,unpack)
from unittest.mock import patch
import value_witnessline

OMISSION=SECRET/'omissions.sqlite'
MUTEX=SECRET/'omissions.lock'


def check(work):
    for message,_ in work.values():
        if REMOVED.strip() not in message:raise AssertionError('Expected a marked omission')
    if not MODEL_CACHE.exists():return
    with closing(sqlite3.connect('file:'+str(MODEL_CACHE)+'?mode=ro',uri=True))as db:
        for h, in db.execute('select key from replies'):assert h not in work


def work(s,mode,physical):
    assert mode in (COVER,LENGTH)
    f=stamp_for(s,mode)
    if f.exists():final(s,mode);return
    body,_=jobs(s,BODY)
    deletions,_=jobs(s,mode)
    assert not set(body)&set(deletions)
    check(deletions)
    # Cache address is the only difference from value_witnessline.py. The same model, batch order,
    # immutable prediction contract and physical-to-logical GPU checks apply (USTC 0=>2 or 1=>3).
    with patch.multiple(value_witnessline,MODEL_CACHE=OMISSION,LOCK=MUTEX):
        run(s,mode,physical)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PARTS)
    p.add_argument('mode',choices=(COVER,LENGTH));p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args();work(a.stage,a.mode,a.physical)
