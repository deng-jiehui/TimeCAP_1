"""Shared finite as-of index for unconstrained queries. No corpus-wide frequencies."""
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

ROOT=HOME/'retrieval'
BOX=STORE/'purchases'
LENGTH=1500
TARGET=24*H
AGE=.3
PRIOR=.15
VARS=('known','summary','free','direct','objection','precursor')
BLANK=('stop','','')
NULL=-1
EXCLUDE=set('published publication conditions answer future increase decrease condition past time day days '
             'hour hours forecast today next hours city near previous news evidence report latest high historical '
             'forecast current normal prior forecasts recent outlook article history report'.split())
SEPARATOR=re.compile('[a-z][a-z0-9]+|[0-9]+')
STANDALONE=BLOCK|EXCLUDE


def lex(text):
    a=SEPARATOR.findall(text.lower())
    return frozenset([w[:-1]if len(w)>4 and w.endswith('s')else w for w in a
           if len(w)>1 and w not in STANDALONE])


def common(q,x):
    if not q or not x:return 0.
    return len(q&x)/(len(q)**.6*len(x)**.25)


def use_prompt(t,j,m):
    d=data(t)
    cut=int(d['times'][j])
    if m in AUTO:
        return 'search',SPEC[t]['question'],(' '.join(SPEC[t]['classes'])if m==AUTO[0]else str(d['summary'][j]))
    # The first few acquisition decisions have no catalogue yet. Use the catalogue-free query.
    if cut<catalog_clock(t):m='free'
    return proposals()[t][m]


@lru_cache(7)
def catalog_clock(t):return int(read(BOOKLET)['tasks'][t]['cutoff'])


def pieces(body):
    if len(body)<=LENGTH:return ((0,len(body),lex(body)),)
    spans=list(split_body(body))
    assert max(b-a for a,b in spans)<=LENGTH
    return [(a,b,lex(body[a:b]))for a,b in spans]


def digest_(document):
    headline=w.clean(document['title'])[:180]
    return dict(issuer=lex(document['issuer']+' '+document['group']),title=lex(headline),
                 parts=pieces(document['body']),name=headline)


def search(pool,request_,cut):
    flag,s,q=request_
    if flag!='search':return None
    body=lex(q);topic=lex(s);together=topic|body
    if not together:return None
    winner=None;merit=None
    for idx,doc,z in pool:
        lag=cut-int(doc['ts'])
        assert lag>0
        provider=max(common(topic,z['issuer']),common(topic,z['title']))
        anchor=common(together,z['title']|z['issuer'])
        content,a,b=max((common(body,x)+PRIOR*common(topic,x),-a,-b)for a,b,x in z['parts'])
        # Ties go to the more recent publication, then the earliest passage. No database order.
        rank=provider+anchor+content
        if rank<=0:continue
        key=(rank/(1.+AGE*math.log1p(lag/TARGET)),-lag,a,b,idx)
        if merit is None or key>merit:winner=(idx,-a,-b,doc,z);merit=key
    if winner is None:return None
    idx,a,b,doc,z=winner
    text=doc['body'][a:b]
    assert text.strip() and len(text)<=LENGTH and signature(doc['body'])==doc['sha']
    return dict(key=idx,start=a,end=b,issuer=doc['issuer'],headline=z['name'],family=kind(doc),
         excerpt=text,ts=doc['ts'],stamp=doc['sha'],cost=int(doc['cost']),origin=doc['id'])


def item(t,i,commands):
    z=data(t);cut=int(z['times'][i]);uid=str(z['ids'][i])
    pool=((idx,d,digest_(d))for idx,d in available(t,i))
    pool=list(pool)
    memo={};articles={};rows={}
    for group,q in commands.items():
        address=tuple(q)
        if address not in memo:memo[address]=search(pool,q,cut)
        doc=memo[address]
        if doc:
            receipt=digest([doc[k]for k in ('key','start','end','stamp')])
            assert doc['ts']<cut
            assert articles.setdefault(receipt,doc)==doc
        else:receipt=''
        rows[group]=dict(lookup=list(q),receipt=receipt)
    return dict(i=int(i),id=uid,cut=cut,start=int(z['start'][i]),end=int(z['end'][i]),requests=rows,docs=articles)


def generate(t,s):
    return [item(t,j,{k:use_prompt(t,j,k)for k in VARS})for j in state(t,s)['ix']]


def note(s):return ROOT/s/'entries.json'


def spec(s):
    return dict(code=sha(Path(__file__)),stage=s,clock=sha(SETUP),proposal=sha(FIRST),ledger=sha(SIGNAL),
          baseline=sha(STAMP),versions=list(VARS),age=AGE,offset=PRIOR,window=TARGET,
          max_chars=LENGTH,seed=SEED,seeds=list(SEEDS),source=sha(Path(value_scout.__file__)))


def locked(path,r):
    payload=json.dumps(r,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        save(path,gzip.compress(payload,compresslevel=2,mtime=0))
    else:assert gzip.decompress(path.read_bytes())==payload
    return sha(path)


def valid(path,hash_,t,s):
    assert sha(path)==hash_
    d=json.loads(gzip.decompress(path.read_bytes()));z=state(t,s)
    np.testing.assert_equal(z['ids'],[row['id']for row in d])
    np.testing.assert_equal(z['ix'],[row['i']for row in d])
    np.testing.assert_equal(z['times'],[row['cut']for row in d])
    for row in d:
        assert all(0<r['ts']<row['cut']for r in row['docs'].values())
    return d


def publish_(dest,root,config,s,fn):
    tic=monotonic()
    if dest.exists():
        assert read(dest)['cfg']==config
        return
    assert not (OUT/'frozen.json').exists()
    files={}
    for t in TASKS:
        p=root/s/(t+'.gz');f=dest.parent/(t+'.json')
        if not f.exists():
            last=monotonic()
            rows=fn(t,s)
            count=Counter(x['family']for row in rows for x in row['docs'].values())
            publish(f,dict(cfg=config,hash=locked(p,rows),counts=dict(count),n=len(rows),
                 unique=sum(count.values()),utc=utc(),seconds=monotonic()-last))
        r=read(f);assert r['cfg']==config
        valid(p,r['hash'],t,s)
        files[t]=sha(f)
        print(utc(),s,t,r['n'],r['unique'],round(monotonic()-tic,1))
    publish(dest,dict(cfg=config,files=files,utc=utc(),seconds=monotonic()-tic))


def fetch(t,s,root,dest,config):
    rec=read(dest);f=dest.parent/(t+'.json');r=read(f)
    assert r['cfg']==rec['cfg']==config and rec['files'][t]==sha(f)
    return valid(root/s/(t+'.gz'),r['hash'],t,s)


@lru_cache(20)
def reports(t,s):return fetch(t,s,BOX,note(s),spec(s))


if __name__=='__main__':
    parser=ArgumentParser();parser.add_argument('stage',choices=DEPTH,nargs='+')
    for s in parser.parse_args().stage:publish_(note(s),BOX,spec(s),s,generate)
