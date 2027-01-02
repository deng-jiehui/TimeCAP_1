"""Deduplicate queries by cutoff and model different availability clocks from the exact same files."""
from value_wordwire import (np,OUT,CACHE,TASKS,SEED,SEEDS,SETUP,Path,sha,read,publish,save_npz,digest,
    monotonic,utc,data,table,lru_cache,Counter,defaultdict,ArgumentParser,DAY,SPEC,SOURCE,SPECIFICATION,
    CHANNELS,HOME,LABEL,HALF,WAIT,LATE,DELAY,UTC,view,calendar,date,archive,received,
    portions,verify,catalog,datetime,gzip,re,BLOCK,TOKEN,write_file,csr_matrix,PUBLISHED,TALK,
    INVENTORY,RULES,COST,TABLE,LENGTH,side,path,cuts,setup,pack_rows,write,confirm,readback)
import value_wordwire,value_broadcastfile

from functools import lru_cache

BINS=DAY//HALF
HOURS={('%02d%02d'%(j//2,j%2*30)).encode():j for j in range(BINS)}
CANON=re.compile(b'[a-z][a-z0-9]{1,32}')


def decode(payload,k,day,problems):
    rows=[Counter()for _ in range(BINS)];bad=set()
    d=date(day).encode();channel=k.encode()
    for line in payload.split(b'\n'):
        if not line:continue
        part=line.split(b'\t')
        if len(part)!=5:
            problems['fields']+=1
            continue
        moment,station,period,term,amount=part
        if (moment,station)!=(d,channel)or period not in HOURS:
            problems['stamp']+=1
            continue
        if not CANON.fullmatch(term):continue
        j=HOURS[period];w=term.decode()
        if not amount.isdigit()or not 0<int(amount)<100000:
            problems['count']+=1;bad.add(j);continue
        if w in rows[j]:
            problems['repeated']+=1;bad.add(j);continue
        rows[j][w]=int(amount)
    for j in bad:rows[j].clear()
    problems['dropped_blocks']+=len(bad)
    return rows


def delivery(ts,rule,slots):
    lo,hi=view(ts,rule)
    assert all(lo<=j<hi and (j-lo)%HALF==0 for j in slots)
    coverage=sum(1<<((j-lo)//HALF)for j in slots)
    n=len(slots)
    assert n==int(coverage).bit_count() and n<=BINS
    latest=0
    if n:
        if rule=='indexed':latest=hi+LATE
        else:latest=max(slots)+HALF+(WAIT if rule=='aired'else DELAY)
        assert 0<latest<ts
    return dict(clock=ts,rule=rule,count=n,coverage=coverage,begin=lo,latest=latest)


def span(wanted):
    blocks=defaultdict(list);last=defaultdict(list)
    for clock in wanted:
        cut=int(clock)
        for rule in RULES:
            lo,hi=view(cut,rule)
            for j in range(lo//DAY,(hi-1)//DAY+1):
                start=j*DAY
                left=(max(start,lo)-start)//HALF;right=(min(start+DAY,hi)-start)//HALF
                assert 0<=left<right<=BINS
                blocks[start].append((cut,rule,left,right))
            last[(hi-1)//DAY*DAY].append((cut,rule))
    return blocks,last


def join(wanted,supplier,records):
    plan,final=span(wanted)
    counts=defaultdict(Counter);seen=defaultdict(set)
    for day in sorted(plan):
        rows=supplier(day);assert len(rows)==BINS
        if day in plan:
            for cut,rule,a,b in plan[day]:
                key=(cut,rule);it=counts[key];got=seen[key]
                for j in range(a,b):
                    if rows[j]:
                        it.update(rows[j]);got.add(day+j*HALF)
        for key in final[day]:
            r=delivery(*key,seen.pop(key))
            for name,v in r.items():records[name].append(v)
            yield counts.pop(key)
    assert not counts and not seen


def prepare(k):
    start=monotonic();cfg=setup(k);summary=catalog(k)
    if side(k).exists():checked(k);return
    bad=Counter();records=defaultdict(list);visited=[]
    def supplier(day):
        visited.append(day);file=archive(k,day)
        if len(visited)%150==0:
            print(utc(),k,len(visited),'days',date(day),round(monotonic()-start,1),bad,flush=True)
        if file.name in summary['missing']:
            bad['missing_day']+=1
            return [None]*BINS
        b=file.read_bytes()
        assert verify(b,file,k)==summary['files'][file.name]
        return decode(portions(b),k,day,bad)
    tokens,x=pack_rows(join(cuts(),supplier,records))
    assert visited==calendar()
    assert len(records['clock'])==len(cuts())*len(RULES)
    assert np.all((x.getnnz(axis=1)>0)==(np.asarray(records['count'])>0))
    records['tokens']=tokens
    write(k,dict(records),dict(body=x),cfg,start,
          dict(consumer=sha(Path(__file__)),problems=dict(bad),bins=BINS))


@lru_cache(2)
def checked(k):
    assert read(side(k))['details']['consumer']==sha(Path(__file__))
    return readback(k)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('station',choices=CHANNELS)
    prepare(p.parse_args().station)
