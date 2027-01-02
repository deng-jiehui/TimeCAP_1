"""Posting counts by source and forecast time. The vocabulary is storage, never ranking evidence."""
from value_broadcastfile import (np,OUT,CACHE,TASKS,SEED,SEEDS,SETUP,Path,sha,read,publish,save_npz,digest,
    monotonic,utc,data,table,lru_cache,Counter,defaultdict,ArgumentParser,DAY,SPEC,SOURCE,SPECIFICATION,
    CHANNELS,HOME,LABEL,HALF,WAIT,LATE,DELAY,UTC,view,calendar,date,archive,mark as received,
    portions,verify,catalog,datetime,gzip,re)
from value_speechbank import (BLOCK,TOKEN,source as store,layout,SIGN)
from value_streamtext import (verify as verified_posts,tokenized,lexical,connection,MARK)
from value_incrementbook import write_file
from scipy.sparse import csr_matrix
from array import array
import value_broadcastfile,value_streamtext,value_speechbank,value_incrementbook

PUBLISHED='editions'
TALK='discussion_posts'
INVENTORY=(PUBLISHED,TALK)
RULES=('indexed','aired','slow')
COST=LABEL/'shelves'
TABLE=HOME/'shelves'
LENGTH=DAY


def side(k):return COST/(k+'.json')
def path(k):return TABLE/(k+'.npz')


@lru_cache(1)
def cuts():
    z=[data(t)for t in TASKS]
    times=np.unique(np.concatenate([a['times'][a['source']!='support']for a in z]))
    assert times[0]>0
    return times


def setup(k):
    old={PUBLISHED:SIGN,TALK:MARK}
    dependencies=old[k]if k in INVENTORY else received(k)
    return dict(procedure=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),tasks=sha(SETUP),
       name=k,parent=sha(dependencies),rules=list(RULES),lag=WAIT,length=LENGTH,
       modules=[sha(Path(v.__file__))for v in (
            value_broadcastfile,value_streamtext,value_speechbank,value_incrementbook)])


def build_bodies():
    d=store()
    # Never extend admission by copying an article from another task or a later archive.
    fields=[];beg=[];sizes=[];stamp=[];loc=[];ptr=[0];uid=[];streams=[]
    for t in TASKS:
        z=data(t)
        for i,rows in enumerate(layout(t)):
            if z['source'][i]=='support':continue
            b=int(z['times'][i]);span=max(LENGTH,int(z['end'][i]-z['start'][i]))
            members=rows[(d['time'][rows]>=b-span)&(d['time'][rows]<b)]
            for stream in sorted(set(d['channel'][members])):
                part=np.unique(members[d['channel'][members]==stream])
                assert len(part)>0 and int(d['time'][part].max())<b
                fields.append(b);beg.append(b-span);sizes.append(len(part))
                stamp.append(int(d['time'][part].max()));streams.append(str(stream))
                loc.extend(part.tolist());ptr.append(len(loc));uid.append(str(z['ids'][i]))
    q=csr_matrix((np.ones(len(loc),dtype='i4'),loc,ptr),shape=(len(fields),len(d['refs'])))
    caption=q@d['title']
    text=q@d['body']
    return dict(tokens=d['tokens'],uid=uid,provider=streams,clock=fields,begin=beg,count=sizes,
                latest=stamp,ref=np.asarray(loc,int),ptr=np.asarray(ptr,int)),dict(body=text,title=caption)


def pack_rows(counts):
    dictionary={};ind=array('i');values=array('i');p=[0]
    for row in counts:
        for w,n in row.items():
            if n<=0 or not TOKEN.fullmatch(w):continue
            j=dictionary.setdefault(w,len(dictionary))
            ind.append(j);values.append(n)
        p.append(len(values))
    matrix=csr_matrix((np.array(values),np.array(ind),p),shape=(len(p)-1,len(dictionary)))
    return np.asarray(list(dictionary),str),matrix


def build_posts():
    a=verified_posts();starts=[];targets=[];q=[];dates=[]
    for b in cuts():
        j,k=np.searchsorted(a['at'],[b-LENGTH,b])
        if j<k:
            starts.append(j);targets.append(k);q.append(int(b));dates.append(int(a['at'][k-1]))
    # Read each message once, even when a scheduled early close gives overlapping observation intervals.
    members=np.zeros(len(a['at'])+1,int)
    for j,k in zip(starts,targets):members[j]+=1;members[k]-=1
    flags=members.cumsum()[:-1]>0
    def generate():
        indices=a['seq'];n=0;t=monotonic();total=Counter();rows=defaultdict(Counter)
        with connection()as c:
            records=c.execute('SELECT seq,available,body FROM comments WHERE available>=? AND available<? '
              'ORDER BY available,seq',(int(a['at'][0]),int(a['at'][-1])+1))
            position=0
            for seq,at,body in records:
                if n==len(flags):break
                if indices[n]!=seq:continue
                assert int(a['at'][n])==at
                if flags[n]:
                    while position<len(q)and n>=targets[position]:
                        yield rows.pop(position);position+=1
                    words=Counter(lexical(tokenized(body)))
                    target=position
                    while target<len(q)and starts[target]<=n:
                        assert starts[target]<=n<targets[target]
                        rows[target].update(words);target+=1
                    assert target>position
                n+=1
                if n%400000==0:print(utc(),'verified',n,round(monotonic()-t,1),flush=True)
        assert n==len(flags)
        while position<len(q):yield rows.pop(position);position+=1
        assert not rows
    tokens,x=pack_rows(generate())
    assert len(q)==x.shape[0]
    return dict(tokens=tokens,clock=q,begin=np.array(q)-LENGTH,count=np.array(targets)-starts,
        first=starts,stop=targets,latest=dates),dict(body=x)


def flatten(d,m):
    for k,v in m.items():
        v.sum_duplicates();v.sort_indices()
        assert v.shape==(len(d['clock']),len(d['tokens']))and np.all(v.data>0)
        for a,b in zip(('n','i','p'),(v.data,v.indices,v.indptr)):d[k+a]=b
    return d


def write(k,d,m,cfg,t,other=None):
    p=path(k);d=flatten(d,m)
    assert (np.array(d['latest'])<np.array(d['clock'])).all()
    write_file(p,d)
    summary=dict(rows=len(d['clock']),vocab=len(d['tokens']),postings=m['body'].nnz,
              aggregate=int(m['body'].sum()),documents=int(np.sum(d['count'])))
    publish(side(k),dict(cfg=cfg,checksum=sha(p),fields=list(m),summary=summary,
         details=other,seconds=monotonic()-t,utc=utc()))
    print(utc(),k,summary,flush=True)


def confirm(k):
    a=read(side(k))
    assert a['cfg']==setup(k)and a['checksum']==sha(path(k))
    return a


@lru_cache(4)
def readback(k):
    m=confirm(k)
    with np.load(path(k),allow_pickle=False)as a:d=dict(a)
    for key in m['fields']:
        dims=(len(d['clock']),len(d['tokens']))
        d[key]=csr_matrix(tuple(d.pop(key+x)for x in ('n','i','p')),shape=dims)
    d['col']={str(w):i for i,w in enumerate(d['tokens'])}
    return d


def run(k):
    t=monotonic();cfg=setup(k)
    if side(k).exists():confirm(k);return
    d,m=build_posts()if k==TALK else build_bodies()
    write(k,d,m,cfg,t)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('stream',choices=INVENTORY)
    run(p.parse_args().stream)
