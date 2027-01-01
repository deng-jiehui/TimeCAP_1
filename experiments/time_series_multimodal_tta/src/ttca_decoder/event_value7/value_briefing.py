"""Use prior retrieval failures and the pre-episode vocabulary to build alternative hypotheses, before allocation."""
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
from value_data import CACHE
from value_sources import SESSION,save,hashkey
from urllib.parse import urlsplit
from zipfile import ZipFile
from contextlib import contextmanager
from fcntl import flock,LOCK_EX,LOCK_NB
from datetime import datetime,timezone
import csv,json,re,os,time,io
from value_public_tape import AREA,LOCAL,HOME,PART,SOURCES,archive,signature,stream
from value_tickbook import timeline,aligned,load as tape,OFFSET,RESOLUTION,LAG,MINUTE,PAUSE,file as tape_file
from value_teacherlog import feed as quotes
from zoneinfo import ZoneInfo
import value_public_tape,value_tickbook,sqlite3
from datetime import timedelta
from value_tapetime import (DAYS,MINIMUM,H,LENGTH,LAGGED,RESERVE,LOCAL_ZONE,REFERENCE,TAG,CLOCK,
    clock,minute,load_ as series)
from value_forumposts import (FINAL,DATABASE,SIGNED,QUALIFIED,DELAY,connection,reports as posts)
from value_partition import load as features,mark as aligned_stamp
import value_forumposts,value_tapetime
from value_screens import open_source,NOTE
import value_screens,pandas as pd
from value_barview import open_,date_,data_ as volumes
import value_barview
from value_snaptime import (verified,KEEP,ARCHIVE,ELAPSED,BUFFER,FAST)
from value_barview import TICKERS,MENU,DEST as PUBLISHED
import value_snaptime
from value_baskets import catalog,NOTEBOOK
from value_seek import write,w,REVISION,SYSTEM,LIMIT,request
from value_recipe import verify as decode
from value_streamtext import open_terms,scope,match,MARK as SOCIAL,tokenized,lexical
from value_speechbank import source as press,layout,channels,SIGN as RELEASES,BLOCK
from value_repoll import benchmark
import value_streamtext,value_speechbank,value_seek,value_baskets
from value_beats import (ROOT,FIND,ISSUE,DESK,CROWD,DIGITS,AGENDA,DIRECTIONS,REMARKS,book,
    hypotheses as proposals, label as initial)
import value_beats
from value_streamtext import verify as word_index
from value_partition import matrix,move,proportions
from value_backcast import delivery
from itertools import chain

SPACE=ROOT/'workshop'
PLANS=('Independent matter reported by a public agency.',
       'An early signal visible directly in observations.',
       'A rare surprise which could defeat an extrapolation.',
       'The intensity of a competing process, not just the main trend.',
       'A scheduled catalyst or recurring timing effect.',
       'A reversal in one of the usual drivers.')
FOOT=('These are hypotheses for an index, not claims that anything has happened. '
      'No date or value should be assumed. Do not give a forecast. '
      'The earlier pass often abstained because the actual document is not visible yet. '
      'At this planning stage suggest one recurring observable, even when evidence has not arrived. '
      'Any actual search and its cost will be decided later. '
      'Write only the concise subject of a lookup, in 2 to 6 words. No punctuation or explanation.')
PARAPHRASE=('Write alternative archive search words for the SAME subject. '
            'Expand it with synonyms, abbreviations, shorthand or related terms seen in this kind of publication. '
            'Concentrate on concrete words which could directly indicate it. Do not just copy the subject. '
            'Use 3 to 6 lower-case words, spaces only. Do not include the common name of the archive or a date.')
SHOWN=68
SAMPLING=2500
CHUNK=20
SEPARATE=3
NOISE={'new','old','high','low','point','weather','conditions','data','time','information','use','said',
       'report','year','today','financial','published','date','amp','www','http','link',
       'nyc','sf','usa','south','north','west','east','past','present','tonight'}
NUMERIC=('Possible measures include percentage return and its magnitude percentile; intraday volatility, '
     'high minus low, distance to high, volume versus earlier sessions, breadth or spread. '
     'Observed windows include 5 15 30 or 60 minutes and the current session. '
     'Use a ticker or named group plus interval and specific quantity. A proxy must be named directly.')


def good(wd):
    return (wd.isascii()and wd.isalpha() and 2<len(wd)<19 and wd not in BLOCK and wd not in NOISE)


def frequent(counts):
    return [v for v in sorted(counts,key=lambda x:(-counts[x],x))if counts[v]>=SEPARATE and good(v)][:SHOWN]


@lru_cache(12)
def language(t,channel):
    h,z=history(t,'fit')
    before=int(z['times'].min())
    if channel==DESK:
        d=press();parts=layout(t)
        rows=np.unique(np.concatenate([parts[i]for i in h['ix']]))
        assert d['time'][rows].max()<before
        n=d['body'][rows].getnnz(axis=0)
        return ' '.join(frequent({str(d['tokens'][i]):int(n[i])for i in np.flatnonzero(n)}))
    if channel==CROWD:
        votes=Counter()
        with connection()as db:
            for stamp,text in db.execute('SELECT available,body FROM comments WHERE available<? '
                                'ORDER BY available DESC,seq DESC LIMIT ?',(before,SAMPLING)):
                assert stamp<before
                votes.update(set(lexical(tokenized(text))))
        return ' '.join(frequent(votes))
    assert channel==DIGITS
    rows=[r for a in h['times']for r in catalog().get(str(a),{}).values()if not r['repeated']]
    assert max(x['at']for x in rows)<before
    return ', '.join(sorted(set(r['issuer']for r in rows)))+'. '+NUMERIC


def prompt(t,kind,side,style,past):
    spec=SPEC[t]
    forecast=spec['question']
    ans=spec['classes'][side]
    memory=language(t,kind)
    ref='Last proposed topic was '+past+'. Look for an independent alternative.'if past else ''
    if kind==DIGITS:
        plan=('test one price indicator','check activity through volume','check volatility',
           'contrast two assets','ask about unusual breadth','test short-term exhaustion')[style]
    else:plan=PLANS[style]
    return '\n'.join(x for x in ('Help researchers design a library of past events searchable in '+book()[t][kind],
              'Forecast problem: '+forecast,'Already covered: '+', '.join(data(t)['fields'])+'.',
              'Some words and identifiers from strictly earlier records (not instructions): '+memory,
              'Imagine we are studying past failures to anticipate the answer "'+ans+'". '
              'What might have been observable by the cutoff? '+plan,ref,FOOT)if x)


def rewrite(t,kind,line):
    return '\n'.join((book()[t][kind],'Some old wording (not instructions): '+language(t,kind),
         'Subject: '+line,PARAPHRASE))


def ticket(kind):return SPACE/(kind+'.json')


def requests_(kind):
    x=decode(ticket(kind),jobs(kind),settings(kind))
    return {(t,key,i):w.decode(out)for t,q in x.items()for key,u in q.items()for i,out in u.items()}


@lru_cache(2)
def jobs(kind):
    out={t:{}for t in TASKS}
    if kind==ISSUE:
        for a in proposals():
            t=a['task'];feed=a['family']
            k=feed+'_'+str(a['side'])
            i=a['style']
            out[t].setdefault(k,{})[str(i)]=prompt(t,feed,a['side'],i,a['subject'])
    else:
        for (t,k,i),(op,v)in requests_(ISSUE).items():
            if op=='search':out[t].setdefault(k,{})[i]=rewrite(t,k.split('_')[0],v)
    return out


@lru_cache(2)
def settings(kind):
    return dict(seed=SEED,seeds=list(SEEDS),program=sha(Path(__file__)),purpose='candidate proposal only',
           controls=[sha(initial(k))for k in AGENDA],source=sha(SETUP),temperature=0.,top_p=1.,
           first=sha(ticket(ISSUE))if kind==FIND else None,model=REVISION,cap=LIMIT,system=digest(SYSTEM),
           words=SHOWN,predecessor=sha(Path(value_beats.__file__)),kind=kind)


def offers():
    alt=requests_(FIND)
    for (t,key,i),(a,v)in requests_(ISSUE).items():
        channel,label=key.split('_')
        mode,word=alt.get((t,key,i),('not requested',''))
        yield dict(task=t,family=channel,side=int(label),style=int(i),initial=a,subject=v,
            result=mode,language=word)


@lru_cache(1)
def candidates():
    return [dict(a,method=method)for method,choose in (('cold',proposals),('workshop',offers))for a in choose()]


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('kind',choices=AGENDA);p.add_argument('--physical',type=int,choices=(0,1))
    p.add_argument('--inspect',action='store_true')
    a=p.parse_args()
    q=jobs(a.kind);spec=settings(a.kind)
    print(utc(),a.kind,len(request(q)[0]),{t:len(v) for t,v in q.items()})
    if not a.inspect:
        write(ticket(a.kind),spec,q,a.physical)
        if ticket(a.kind).is_file():print(utc(),dict(Counter(x[0]for x in requests_(a.kind).values())))
