"""Publisher adapters only. Convert raw local announcements to a common timestamped document schema."""
from value_data import (ROOT,CACHE,OUT,SETUP,TASKS,PARTS,data,targets,old,DAY,read,sha,publish,
                        monotonic,utc,Counter,defaultdict,digest,Path)
from replay_archive import signature,locations
from value_sources import save
from wire_editions import ZONES,expire,stamp_local
from public_air import AIR
from origin7_reports import station,parse
from origin7_zones import PILS
from datetime import datetime,timezone
import re,zipfile,json,gzip,csv
from bisect import bisect_left,bisect_right

REGIONAL=ROOT/'timecap_origin7_zfp_emb06_d64_lr-1e4_bs16_s2022-26'
FILES=(REGIONAL/'zones',REGIONAL/'validation_881/zones')
AVIATION=ROOT/'timecap_asof7_delta_k32_h64_c0.1_reg16_s2022-26/inputs/air'
BUNDLE=CACHE/'editions/local.json.gz'
MARK=OUT/'archive/local.json'
SAFETY=1800
DATE='%Y%m%d%H%M'


def timestamp(t):
    assert t.tzinfo is None
    return int(t.replace(tzinfo=timezone.utc).timestamp())


def district(t,earliest,latest,log,inputs):
    pil,zone=PILS[t]
    _,name,_,tz=ZONES[pil]
    for folder in FILES:
        for path in sorted(folder.glob(pil+'_*.zip')):
            _,l,r=path.stem.split('_')
            if timestamp(datetime.fromisoformat(l))>latest or timestamp(datetime.fromisoformat(r))<earliest:
                continue
            info=read(path.with_suffix('.json'))
            assert sha(path)==info['sha256']
            inputs[path.name]=info['sha256']
            with zipfile.ZipFile(path) as z:
                for m in z.infolist():
                    issued=datetime.strptime(m.filename[len(pil)+1:][:12],DATE)
                    if not earliest<=timestamp(issued)<latest:continue
                    raw=z.read(m).decode('latin1').replace('\r','')
                    header=re.search(r'(?m)^FPUS\d\d K'+pil[-3:]+r' (\d{6})',raw)
                    text=station(raw,zone).strip()
                    if not header or header[1]!=issued.strftime('%d%H%M') or not text:
                        log['header or zone']+=1
                        continue
                    printed=stamp_local(text.split('...')[0] if '...' in text else text,tz)
                    if not printed:
                        printed=stamp_local(text[:1700],tz)
                    if not printed or abs(int(printed.timestamp())-timestamp(issued))>5400:
                        log['unmatched print time']+=1
                        continue
                    ts=max(int(printed.timestamp()),timestamp(issued))+SAFETY
                    code=re.search(r'(\d{6})-\s*$',text[:380],re.M)
                    if not code:continue
                    until=expire(code[1],issued.replace(tzinfo=timezone.utc))
                    if not until or until<=ts:continue
                    clauses=parse(raw,issued,t)
                    if not clauses:continue
                    spans=[dict(start=timestamp(q['lo']),end=timestamp(q['hi']),text=q['period']+' '+q['clause'])
                           for q in clauses]
                    if ts>latest:continue
                    yield dict(stream='zone',issuer=pil,title='NWS '+name+' '+zone+' zone forecast',
                         ts=ts,url=info['url']+'#'+m.filename,source_digest=signature(raw),body=text,
                         issued=timestamp(issued),printed=int(printed.timestamp()),expires=until,spans=spans,
                         region=next(iter(locations(t))))


def aviation(t,earliest,latest,log,inputs):
    for port in AIR[t]:
        path=AVIATION/(port+'_text.csv.gz')
        if not path.exists():continue
        info=read(AVIATION/(port+'_text.json'))
        assert info['sha256']==sha(path)
        inputs[path.name]=info['sha256']
        records=defaultdict(list)
        times={}
        with gzip.open(path,'rt') as f:
            for row in csv.DictReader(f):
                assert row['station']==port
                k=row['product_id']
                try:
                    a=timestamp(datetime.strptime(k[:12],DATE))
                    b=timestamp(datetime.fromisoformat(row['valid']))
                except ValueError:continue
                if not earliest-DAY<=a<=latest:continue
                times[k]=max(times.get(k,0),a,b)
                records[k].append(row)
        counts=Counter(times.values())
        for k,sent in times.items():
            if counts[sent]!=1 or not earliest<=sent<latest-SAFETY:continue
            spans=[]
            for row in records[k]:
                if row['ftype'] not in ('Temporary','Forecast','Probability 30','Probability 40'):continue
                try:
                    start=timestamp(datetime.fromisoformat(row['fx_valid']))
                    end=timestamp(datetime.fromisoformat(row['fx_valid_end'])) if row['fx_valid_end'] else None
                except ValueError:continue
                spans.append(dict(start=start,end=end,text=row['raw'],kind=row['ftype']))
            if not spans:continue
            spans=sorted(spans,key=lambda x:(x['start'],x['text']))
            label=' amendment' if any(r['is_amendment']=='True' for r in records[k]) else ''
            body='\n'.join(old.stamp(s['start'])+' '+s['kind']+' '+s['text'] for s in spans)
            yield dict(stream='taf',issuer=port,title='NWS '+ZONES[PILS[t][0]][1]+' area '+port+
                 ' terminal aerodrome forecast'+label,ts=sent+SAFETY,issued=sent,body=body,
                 url=info['url']+'#'+k,spans=spans,source_digest=digest(records[k]),
                 region=next(iter(locations(t))))


def make():
    if MARK.exists():
        assert read(MARK)['hash']==sha(BUNDLE)
        print(read(MARK)['coverage'])
        return
    start=monotonic()
    docs={};inputs={};counts=Counter();coverage={}
    for t in TASKS:
        if not locations(t):continue
        z=data(t)
        clocks=sorted(set(map(int,z['times'][z['source']!='support'])))
        for parser in (district,aviation):
            pool=defaultdict(list)
            for d in parser(t,min(clocks)-DAY,max(clocks),counts,inputs):
                ts=d['ts']
                j=bisect_right(clocks,ts)
                if j==len(clocks) or clocks[j]-ts>12*3600:continue
                d['content']=signature(d['body'])
                pool[d['issuer']].append(d)
            used=0
            for rows in pool.values():
                rows.sort(key=lambda d:(d['ts'],d['content']))
                for j,d in enumerate(rows):
                    if j+1<len(rows):d['next']=rows[j+1]['ts']
                    key=digest([d['url'],d['ts'],d['content']])
                    assert key not in docs
                    docs[key]=dict(d,uid=key)
                    used+=1
            coverage[t+'_'+parser.__name__]=used
            print(utc(),t,parser.__name__,used)
    assert all(coverage.values())
    save(BUNDLE,gzip.compress(json.dumps(docs,sort_keys=True).encode(),mtime=0))
    publish(MARK,dict(base=sha(SETUP),hash=sha(BUNDLE),inputs=inputs,coverage=coverage,skips=dict(counts),
        buffer=SAFETY,code=sha(Path(__file__)),utc=utc(),seconds=monotonic()-start))


if __name__=='__main__':make()
