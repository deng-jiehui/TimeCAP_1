"""Fetch official sovereign releases locally. No model input, forecast target, or label goes to the network."""
from value_sources import (RAW,SESSION,save,hashkey,stamp,time,requests,read,os,Path,re,json,
                           argparse,urlsplit)
from fcntl import flock,LOCK_EX,LOCK_NB

FIRST='2018-01-01'
LAST='2022-01-06'
MOF='https://www.mof.go.jp/english/policy/jgbs/'
REPORT='https://www.treasurydirect.gov/instit/annceresult/press/preanre/'
API='https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/od/auctions_query'
STORE=RAW/'bonds'
SOURCES={'us.csv':'https://home.treasury.gov/system/files/276/yield-curve-rates-1990-2024.csv',
         'jp.csv':MOF+'reference/interest_rate/historical/jgbcme_all.csv',
         'jp.xls':MOF+'auction/past_auction_results/Auction_Results_for_JGBs.xls',
         'us.json':requests.Request('GET',API,params={
             'filter':f'auction_date:gte:{FIRST},auction_date:lte:{LAST}','page[size]':3000}).prepare().url}
MAGIC={'csv':(b'Date,',b'Interest Rate,'),'xls':(b'\xd0\xcf\x11\xe0',),'pdf':(b'%PDF-',),'json':(b'{',)}


def fetch(key,link,offline=True):
    name=STORE/key
    note=name.with_name(name.name+'.receipt')
    if note.exists():
        receipt=read(note)
        assert receipt['url']==link
        if receipt['status']==404:return None
        raw=name.read_bytes()
        assert hashkey(raw)==receipt['sha256']
        return raw
    assert not offline and link.startswith('https://')
    for delay in (1,5,15):
        time.sleep(delay)
        try:
            response=SESSION.get(link,timeout=(8,30),allow_redirects=False)
            if response.status_code==404 and key.endswith('.pdf'):
                save(note,dict(url=link,status=404,utc=stamp()))
                return None
            if response.status_code in (403,429):raise RuntimeError(f'provider unavailable {response.status_code}')
            response.raise_for_status()
            raw=response.content
            assert response.status_code==200 and len(raw)<16_000_000 and raw.startswith(MAGIC[key.split('.')[-1]])
            save(name,raw)
            save(note,dict(url=link,status=200,sha256=hashkey(raw),utc=stamp()))
            return raw
        except requests.RequestException:
            if delay==15:raise


def listing(body):
    obj=json.loads(body)
    assert len(obj['data'])==int(obj['meta']['total-count'])
    selected={}
    for rec in obj['data']:
        if rec['security_type'] not in ('Note','Bond'):continue
        if rec['inflation_index_security']!='No'or rec['floating_rate']!='No':continue
        day=rec['auction_date']
        key=rec['pdf_filenm_comp_results']
        assert FIRST<=day<=LAST and key not in selected
        assert re.fullmatch('R_'+day.replace('-','')+r'_[0-9]+\.pdf',key)
        selected[key]=rec
    return selected


def pdf(key,offline=True):
    assert re.fullmatch(r'R_20[0-9]{6}_[0-9]+\.pdf',key)
    return fetch(key,REPORT+key[2:6]+'/'+key,offline)


def update(offline,section):
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    STORE.mkdir(exist_ok=True,parents=True)
    with (STORE/'fetch.lock').open('a+')as lock:
        flock(lock,LOCK_EX|LOCK_NB)
        listing_={}
        for key,url in SOURCES.items():
            if section=='us' and key!='us.json':continue
            if section=='table' and key=='us.json':continue
            body=fetch(key,url,offline)
            print(key,len(body))
            if key=='us.json':listing_=listing(body)
        n=0
        for j,key in enumerate(sorted(listing_),1):
            if pdf(key,offline) is not None:n+=1
            if j==1 or j%20==0 or j==len(listing_):print(stamp(),j,len(listing_),n,key)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--offline',action='store_true')
    p.add_argument('--section',choices=('all','table','us'),default='all')
    args=p.parse_args()
    update(args.offline,args.section)
