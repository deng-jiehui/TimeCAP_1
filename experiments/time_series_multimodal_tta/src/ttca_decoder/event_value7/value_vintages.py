"""An explicit key on a revision is (issuer, station, field, valid time). No cross-window differences."""
from value_data import (OUT,CACHE,TASKS,np,SEED,SEEDS,data,Path,publish,digest,sha,read,ArgumentParser,
                         utc,monotonic,lru_cache,Counter,defaultdict,SETUP,DAY)
from value_matrix import MANIFEST,VERSION,CLEAN,issue,PIL,members,parts,table
from value_mosaic import REGIONS
from value_sources import save
from value_brief import UNITS,LABELS
from value_archive import locations
from datetime import datetime,timezone
from bisect import bisect_right
import gzip,json
import value_matrix

ROOT=OUT/'archive/paired'
SPEC='https://www.weather.gov/media/notification/dir/PFM_Specifications.pdf'
CACHE_FILE=CACHE/'editions/two_issues.json.gz'
MARK=ROOT/'issues.json'
LEAD=12*3600


def config():
    return dict(original=sha(VERSION),bundle=sha(MANIFEST),code=sha(Path(__file__)),station=sha(Path(table.__file__)),
            clocks=sha(SETUP),rules=SPEC,lag=LEAD,parser=sha(Path(value_matrix.__file__)))


def collect():
    begin=monotonic()
    spec=config()
    if MARK.exists():
        assert read(MARK)['spec']==spec and read(MARK)['body']==sha(CACHE_FILE)
        return
    assert not (OUT/'frozen.json').exists() and sha(CLEAN)==read(VERSION)['file']
    present=json.loads(gzip.decompress(CLEAN.read_bytes()))
    all_docs={}
    ledger=read(MANIFEST)['files']
    clock_to_pair={}
    checks={}
    for t,product in PIL.items():
        z=data(t)
        clocks=np.unique(z['times'][z['source']!='support'])
        envelopes=defaultdict(dict);errors=Counter()
        for folder,a,b in parts():
            key=f'{product}_{a}_{b}'
            path=folder/(key+'.zip')
            meta=path.with_suffix('.json')
            assert ledger[key]==sha(meta)
            info=read(meta)
            assert info['sha256']==sha(path)
            for i,(stamp,raw) in enumerate(members(path.read_bytes(),product,a,b)):
                try:v=issue(t,product,stamp,raw,info['url']+'#'+str(i),errors)
                except (ValueError,IndexError,KeyError)as err:
                    errors[str(err)]+=1
                    continue
                ts=v['ts']
                if ts>=clocks[-1]or ts+DAY+LEAD<clocks[0]:continue
                envelopes[ts][v['content']]=v
        when=sorted(envelopes)
        def find(until):
            i=bisect_right(when,until-1)-1
            if i<0 or until-when[i]>DAY:return None
            options=envelopes[when[i]]
            if len(options)!=1:return None
            return next(iter(options.values()))
        pairs={};count=0
        for w in clocks:
            w=int(w)
            new,old=find(w),find(w-LEAD)
            if new:
                assert new['uid'] in present and new==present[new['uid']]
                all_docs[new['uid']]=new
            if not new or old and old['ts']>=new['ts']:old=None
            if old:
                assert old['ts']<w-LEAD and old['ts']<new['ts']<w and old['region']==new['region']
                all_docs[old['uid']]=old
                count+=1
            pairs[str(w)]=[v['uid']if v else None for v in (old,new)]
        region=next(iter(locations(t)))
        clock_to_pair[region]=pairs
        checks[region]=dict(events=count,n=len(pairs),unpaired=len(pairs)-count)
        print(utc(),region,checks[region],round(monotonic()-begin,1))
    payload=dict(documents=all_docs,lookup=clock_to_pair)
    save(CACHE_FILE,gzip.compress(json.dumps(payload,sort_keys=True).encode(),mtime=0))
    publish(MARK,dict(spec=spec,body=sha(CACHE_FILE),summary=checks,unique=len(all_docs),
               seconds=monotonic()-begin,utc=utc()))


@lru_cache(None)
def archive():
    rec=read(MARK)
    assert rec['spec']==config() and rec['body']==sha(CACHE_FILE)
    return json.loads(gzip.decompress(CACHE_FILE.read_bytes()))


def scalar(row):
    f=row['field']
    token=row['token']
    if f=='CLOUDS':return table.CLOUD.get(token,np.nan)
    if f in table.LIQUID+table.FROZEN:return table.RAIN.get(token,np.nan)
    return table.number(token)


def report(d,at):
    assert d['ts']<at and d['ts']>=d['issued']+1800
    printed={}
    # PoP/QPF refer to a period ENDING at the reported hour. Other values are keyed on their
    # printed hour rather than assumed to be true across the previous three hours.
    for s in d['spans']:
        t=int(s['end'])
        if s['field'].endswith('12HR'):
            if t-43200<at or t>at+DAY:continue
            slot=(t-at)//3600
        else:
            if not at<=t<at+DAY:continue
            slot=(t-at)//3600
        k=s['field'],slot
        val=scalar(s)
        if np.isfinite(val):
            assert k not in printed
            printed[k]=float(val)
    return printed


def shift(d,earlier,at):
    latest=report(d,at)
    if earlier:
        assert d['region']==earlier['region'] and earlier['issuer']==d['issuer']
        assert earlier['ts']<d['ts'] and earlier['ts']<at-LEAD
        old=report(earlier,at)
    else:old={}
    return latest,old,{k:cur-old[k]for k,cur in latest.items()if k in old}


def snapshots(region,cut):
    db=archive()
    keys=db['lookup'].get(region,{}).get(str(cut))
    if keys is None or not keys[1]:return None
    older,d=[db['documents'].get(i)for i in keys]
    prior=older['uid'] if older else ''
    p,b,dx=shift(d,older,cut)
    return (prior,d['uid']),p,b,dx


if __name__=='__main__':collect()
