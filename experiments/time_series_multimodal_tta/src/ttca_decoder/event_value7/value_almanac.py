"""An as-announced annual archive. The same date filter and search interface are exposed on every task."""
from value_dates import (TASKS,SEED,OUT,CACHE,DAY,read,sha,publish,np,Counter,defaultdict,lru_cache,
    monotonic,utc,table,digest,Path,ArgumentParser,MANIFEST,DIRECTORY,TOPICS,ZONE,PUBLISHER,bank,
    get,hashkey,ALLOWED,date,datetime,timezone,timedelta,re,ZoneInfo)
from value_sources import BeautifulSoup
from value_data import data,positions,PARTS
from value_shelf import storage,vi,META,query,signature
import value_dates

DATES={
  2019:('2019-04-01','624049bd685885d91b0236d5299c07d59f44612556a677545404bccfbc8cf648'),
  2020:('2019-04-01','8f7b547c32711058fd39ab634606b9b05dfc09188e8bdc7c443787e82563a110'),
  2021:('2020-12-04','97d56fe1984179314db70077347578b6b5f16f013255169bdbaee9eba323f328'),
  2022:('2021-02-01','5810219a6cf7c1da82ff40addb38657559505f688b88d70423921ce1f24052c8')}
TOKYO=ZoneInfo('Asia/Tokyo')
NAO='National Astronomical Observatory of Japan'
JAPAN='Japan national holiday or officially observed substitute day'
ANNOUNCED='US federal statistical announcement'
SERVICE=(JAPAN,*TOPICS)
STAMP=DIRECTORY/'calendar.json'
SOURCE=CACHE/'schedules/events.json'
TAG='public_date_lookup'
VECTORS=META/(TAG+'.json')


def parse(y):
    version,check=DATES[y]
    ALLOWED.add('eco.mtk.nao.ac.jp')
    url=f'https://eco.mtk.nao.ac.jp/koyomi/yoko/{y}/rekiyou{y%100}1.html'
    local=CACHE/'scratch'/f'naoj{y}.htm'
    raw=local.read_bytes()if local.is_file()else get(url,f'naoj_{y}.htm')
    assert hashkey(raw)==check
    text=' '.join(BeautifulSoup(raw,'html.parser').stripped_strings)
    assert '国立天文台発表'in text and '日曜表'in text
    # Isolate the table and the footnotes listing substitute and exceptional dates. Law dates are not holidays.
    section=text.split('元日 ',1)[1].split('日曜表',1)[0]
    section=re.sub(r'(平成|令和)\s*\d+年\s*\d+月\s*\d+日\s*法律第\d+号','',section)
    section=re.sub(r'(\d+)月(\d+)日は\s*日曜日にあたるため、翌(\d+)日は休日',r'\1月\2日 \1月\3日',section)
    days=sorted({date(y,int(m),int(d)).isoformat()for m,d in re.findall(r'(\d+)月\s*(\d+)日',section)})
    assert len(days)=={2019:22,2020:18,2021:17,2022:16}[y],(y,days)
    available=datetime.fromisoformat(version).replace(tzinfo=TOKYO)+timedelta(days=3)
    return dict(year=y,source=NAO,sha=check,url=url,edition=version,posted=int(available.timestamp()),
                dates=days,text=text)


def issues():
    events=[]
    for y in DATES:
        a=parse(y)
        events.append(dict(topic=JAPAN,issuer=NAO,first=a['posted'],year=y,url=a['url'],dates=a['dates'],
              text=a['text'],sha=a['sha']))
        us=bank()[y]
        for k in TOPICS:
            original=us['plans'][k]
            events.append(dict(topic=k,issuer=PUBLISHER,first=us['posted'],year=y,url=us['url'],
                     dates=original['dates'],text=original['line'],sha=us['sha'],page=original['page']))
    return events


def description(row):
    if row['topic']==JAPAN:
        return 'Japan national holidays and substitute days, Tokyo calendar. '+NAO+'.'
    return ANNOUNCED+'. '+row['topic']+'. '+PUBLISHER+'.'


def indexed(row):
    # Scoring sees the topic and publisher before lookup, not the answer or occurrence date.
    return 'Published calendar. '+description(row)


def schedule(row):
    text=indexed(row)+' Planned dates '+', '.join(row['dates'])+'. This does not establish an actual event.'
    assert 0<len(text)<=1500
    return text


def stamp():
    return dict(parser=sha(Path(__file__)),base=sha(MANIFEST),seed=SEED,topics=list(SERVICE),
           years={str(y):v[1]for y,v in DATES.items()},buffer='72h after printed or revised date',
           window='last civil UTC day intersected by the specified prediction window')


def build():
    if STAMP.exists():
        assert read(STAMP)['spec']==stamp()and read(STAMP)['values']==sha(SOURCE)
        return
    assert not (OUT/'frozen.json').exists()
    start=monotonic()
    rows=issues()
    unique=set()
    info=[]
    for r in rows:
        key=r['year'],r['topic']
        assert key not in unique;unique.add(key)
        assert len(set(r['dates']))==len(r['dates'])
        assert all(date.fromisoformat(d).year==r['year']for d in r['dates'])
        info.append(dict(year=r['year'],topic=r['topic'],dates=len(r['dates']),issuer=r['issuer'],
           available=r['first'],url=r['url'],sha=r['sha'],body=signature(schedule(r))))
    assert len(unique)==len(DATES)*len(SERVICE)
    publish(SOURCE,dict(spec=stamp(),rows=rows))
    publish(STAMP,dict(spec=stamp(),values=sha(SOURCE),inventory=table(STAMP.with_suffix('.csv'),info),
            dates=sum(r['dates']for r in info),items=len(rows),utc=utc(),seconds=monotonic()-start))
    print(utc(),len(rows),'tables',read(STAMP)['dates'],'dated entries')


@lru_cache(1)
def index():
    spec=read(STAMP)
    assert spec['spec']==stamp()and sha(SOURCE)==spec['values']
    rows=read(SOURCE)
    assert rows['spec']==stamp()
    return {(r['year'],r['topic']):r for r in rows['rows']}


def last(z,i):
    # The grid is the supplied forecast horizon, not a subsequent observed quotation.
    end=int(z['end'][i]);origin=int(z['times'][i])
    assert origin<=z['start'][i]<end
    target=datetime.fromtimestamp(end-1,timezone.utc).date()
    return origin,target


def shelf(z,i):
    origin,target=last(z,i)
    return {k:v for (y,k),v in index().items()if y==target.year and v['first']<origin}


def response(z,i,row):
    origin,target=last(z,i)
    assert row['first']<origin and row['year']==target.year
    body=schedule(row)
    dates=re.findall(r'\d{4}-\d{2}-\d{2}',body)
    assert dates==row['dates']
    return int(target.isoformat()in dates)


if __name__=='__main__':
    p=ArgumentParser()
    p.parse_args();build()
