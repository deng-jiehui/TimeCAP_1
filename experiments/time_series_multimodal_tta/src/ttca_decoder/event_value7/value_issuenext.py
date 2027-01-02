"""Retain different targets sharing a cutoff. A second target has an empty arrival interval."""
from value_appendices import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,digest,lru_cache,DAY,Counter,defaultdict,READY,ready,document,latest,BUCKET,ALT,
    AREA,RELEASE,hashkey,datetime,date,timezone)
from value_appendices import split,terms,records,INVENTORY
from value_appendices import (EARLY,TRAIN,CLOSE,STARTS,MAX_AGE,added,boundaries,provenance,text,
       storage,vi,signature,clean,META,LEDGER)
from value_appendices import (normalize,query,labels,load,calendar,state,DIM,matching,heading)
from value_appendices import (write_file,eligible,combine,prior,SPEC,fixed,plan,jobs_path,done_path,
        prepare,write,request,REVISION,SYSTEM,LIMIT,TOPIC,TEXT,FIRST,PAID,HIDDEN,MOVED,MOTIVE)
import value_minutespages,value_passagebank,value_fragmentindex,value_meaningbank,value_pairedask
from value_appendices import (ROOT,BANK,TRACK,ASSET,TYPE,DESCRIPTOR,FIRST_ID,sections,passage,spans,ref,
    title,end,visible,index)
import value_appendices
from value_pairedask import TOPICS as OLD,saved
from value_crossproposal import TOPICS as FIRST_TOPIC,interpreted
import value_crossproposal
from value_issuequery import (LOG,BOARD,BEFORE,ADDED,DELAYED,VERSION,split_by_issue,view,
    head_scores,choose,open_sections,take,issue_lookup)
from value_data import data,SETUP
import value_issuequery
from value_issuefiles import (FRESH,OLD_NEWS,WAIT,MODES,words,match,tag,loc,INBOX,PRIVATE,re)
import value_issuefiles
from unittest.mock import patch
BASE=value_issuefiles.config


def eligible_days(t,s):
    d=data(t);u=state(t,s);i=u['ix']
    assert (i>0).all()
    np.testing.assert_equal(d['times'][i],u['times'])
    left=d['times'][i-1]
    assert np.all(u['times']>=left)
    return left,u


def detect(t,s,mode,d):
    left,z=eligible_days(t,s)
    equal=left==z['times']
    np.testing.assert_equal(left,d['left'])
    assert not np.diff(d['starts'])[equal].any()
    assert np.all(d['times']>=left[d['date']])and np.all(d['times']<d['cut'][d['date']])
    return int(sum(equal))


def cfg(s,mode):return BASE(s,mode)|dict(ties=sha(Path(__file__)),rule='empty on shared cutoff')


@lru_cache(12)
def assemble(s,mode=FRESH):
    if s in (EARLY,TRAIN):return value_issuefiles.assemble(s,mode)
    with patch.object(value_issuefiles,'config',cfg),patch.object(value_issuefiles,'eligible_days',eligible_days):
        return value_issuefiles.assemble(s,mode)


@lru_cache(14)
def inbox(t,s,mode=FRESH):
    assemble(s,mode)
    d=value_issuefiles.inbox(t,s,mode)
    detect(t,s,mode,d)
    return d


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=(EARLY,TRAIN,CLOSE,'review'),nargs='+')
    p.add_argument('--mode',choices=MODES,default=FRESH)
    a=p.parse_args()
    for s in a.stage:
        assemble(s,a.mode)
        for t in TASKS:
            if t in eligible():
                d=inbox(t,s,a.mode)
                print(utc(),s,t,'tied cutoffs',detect(t,s,a.mode,d),flush=True)
