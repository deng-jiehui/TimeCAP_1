"""Convert historical NWS point bulletins into dated searchable station reports. No forecast labels."""
from value_data import (OUT,ROOT,CACHE,SETUP,sha,publish,read,Path,utc,monotonic,ArgumentParser,
                       data,positions,Counter,np,DAY,digest,HERE,sys)
from value_archive import signature,locations
from value_sources import SESSION,save
from replay_data import stamp
from origin7_zones import members,download
from datetime import datetime,timezone,date,timedelta
import json,gzip,time,zipfile,re
from fcntl import flock,LOCK_NB,LOCK_EX

sys.path.insert(1,str(HERE.parent/'revision7'))
from rv_matrix_collect import PIL,ranges,END,DAYS
import rv_matrix as table

PREVIOUS=ROOT/'timecap_revision7_bert_d64_lr-1e4_bs16_k5_s2022-26/matrices/public'
NEW=CACHE/'raw/pfm'
MANIFEST=OUT/'archive/point/download.json'
VERSION=OUT/'archive/point/verified.json'
CLEAN=CACHE/'editions/point.json.gz'


def parts():
    limit=max(int(data(t)['times'].max())for t in PIL)
    stop=datetime.fromtimestamp(limit,timezone.utc).date()
    assert stop>=END
    for a,b in ranges():yield PREVIOUS,a,b
    start=END
    while start<stop:
        end=min(start+timedelta(days=DAYS),stop)
        yield NEW,start,end
        start=end


def collect(offline):
    NEW.mkdir(parents=True,exist_ok=True)
    started=monotonic()
    files={};c=Counter()
    for folder,a,b in parts():
        for product in PIL.values():
            label=f'{product}_{a}_{b}'
            path=folder/(label+'.zip')
            if not path.exists():
                assert folder==NEW and not offline and not MANIFEST.exists()
                time.sleep(.6)
                download(SESSION,folder,product,a,b,False)
            meta=read(path.with_suffix('.json'))
            assert meta['sha256']==sha(path)
            files[label]=sha(path.with_suffix('.json'))
            c[product]+=meta['count']
    if MANIFEST.exists():
        assert read(MANIFEST)['files']==files
        return
    publish(MANIFEST,dict(files=files,inputs=sha(SETUP),records=dict(c),utc=utc(),seconds=monotonic()-started))
    print(utc(),len(files),'archives',dict(c))


def timestamp(d):
    return int(d.replace(tzinfo=timezone.utc).timestamp())


def issue(task,product,t,raw,url,log):
    sent,lines=table.header(raw,t,task)
    clock,fields=table.axes(lines,sent)
    spans=[]
    for key,row in fields.items():
        for m in re.finditer(r'\S+',row):
            if m.end()%3:continue
            i=m.end()//3-1
            if not 0<=i<len(clock):continue
            end=timestamp(clock[i])
            start=end-(12 if key.endswith('12HR') else 3)*3600
            token=m[0]
            spans.append(dict(field=key,token=token,start=start,end=end,text=key+' '+token))
    text=[]
    for line in lines:
        if line.startswith('$$'):break
        if text and len(text)>4 and line.startswith('DATE'):break
        text.append(line.rstrip())
    body='\n'.join(text)
    assert 'UTC 3HRLY' in body and table.SITE[task] in body
    digest_=digest([url,signature(body),timestamp(sent)])
    return dict(uid=digest_,issuer=product,title='NWS point forecast matrix '+table.SITE[task],
                ts=timestamp(sent)+1800,issued=timestamp(sent),stream='point',url=url,
                content=signature(body),body=body,source_digest=table.sha256(raw).hexdigest(),
                region=next(iter(locations(task))),spans=spans)


def parse():
    if VERSION.exists():
        raw=read(VERSION)
        assert raw['file']==sha(CLEAN) and raw['parser']==sha(Path(__file__))
        return
    start=monotonic()
    summary={};documents={}
    book=read(MANIFEST)['files']
    for task,product in PIL.items():
        eligible=data(task)
        cuts=np.unique(eligible['times'][eligible['source']!='support'])
        log=Counter();by_issue={}
        for folder,a,b in parts():
            key=f'{product}_{a}_{b}'
            path=folder/(key+'.zip')
            meta=path.with_suffix('.json')
            assert book[key]==sha(meta)
            info=read(meta)
            assert info['sha256']==sha(path)
            for i,(t,raw) in enumerate(members(path.read_bytes(),product,a,b)):
                try:doc=issue(task,product,t,raw,info['url']+'#'+str(i),log)
                except (ValueError,IndexError,KeyError)as exc:
                    log[str(exc)]+=1
                    continue
                ts=doc['ts']
                if ts>=cuts[-1] or ts+DAY<cuts[0]:continue
                by_issue.setdefault(ts,{})[doc['content']]=doc
        hits=0
        for cut in cuts:
            valid=[ts for ts in by_issue if 0<cut-ts<=DAY]
            if not valid:continue
            v=by_issue[max(valid)]
            if len(v)!=1:log['ambiguous']+=1;continue
            doc=next(iter(v.values()))
            documents[doc['uid']]=doc
            hits+=1
        summary[product]=dict(origins=len(cuts),matched=hits,rejected=dict(log))
        print(utc(),product,len(cuts),hits,log.most_common(4))
    assert documents
    save(CLEAN,gzip.compress(json.dumps(documents,sort_keys=True).encode(),mtime=0))
    publish(VERSION,dict(file=sha(CLEAN),archive=sha(MANIFEST),parser=sha(Path(__file__)),
            decoding=sha(Path(table.__file__)),summary=summary,count=len(documents),utc=utc(),seconds=monotonic()-start))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('action',choices=['collect','offline','parse'])
    stage=p.parse_args().action
    NEW.mkdir(parents=True,exist_ok=True)
    with (NEW/'collect.lock').open('a+')as f:
        flock(f,LOCK_EX|LOCK_NB)
        if stage=='parse':parse()
        else:collect(stage=='offline')
