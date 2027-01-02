"""Keep national CPI from the monthly sections of the Statistics Bureau's original PDF newsletter."""
from value_monthlymail import (PILOT,BASE,STORE,MARK,MEMBER,START,END,manifest,obtain,save,read,stamp,
    Path,ArgumentParser,hashkey,datetime,date,timezone,re,time)
from value_sources import clean,PdfReader
from value_data import OUT,SEED,SEEDS,sha,digest,publish,table
from datetime import timedelta
from io import BytesIO
from zoneinfo import ZoneInfo
from functools import lru_cache
import value_monthlymail

ZONE=ZoneInfo('Asia/Tokyo')
SUMMARY=OUT/'price_notices'/'national.json'
PREPARED=STORE/'readers'
BOUNDARY=1
SECTION=re.compile(r'消費者物価指数\(全国[:、,](平成)?(\d{2,4})年(\d{1,2})月分\)')
EDITION=re.compile(r'統計メールニュースNo\.(\d{4})\((\d{4})\.(\d{1,2})\.(\d{1,2})\)')
GROUPS=('総合指数','生鮮食品を除く総合指数','生鮮食品及びエネルギーを除く総合指数')
KEYS=('all','ex_fresh','ex_fresh_energy')


def extract(text):
    s=clean(text).replace(' ','')
    parts=list(SECTION.finditer(s))
    if not parts:return None
    first,=parts
    year=int(first[2])+(1988 if first[1]else 0)
    period=date(year,int(first[3]),1)
    excerpt=s[first.start():].split('■',1)[0].split('https:',1)[0]
    fields={}
    for label,key in zip(GROUPS,KEYS):
        code=r'○'+label+r'は(\d+\.\d+)(?:と[、,]?)?1年前(と同水準|に比べ(\d+\.\d+)%の(上昇|下落))'
        found=re.search(code,excerpt)
        if not found:continue
        val=0. if found[3]is None else float(found[3])*(1 if found[4]=='上昇'else -1)
        fields[key]=val
    return dict(period=period.isoformat(),numbers=fields,excerpt=excerpt)


def posted(d):return datetime(d.year,d.month,d.day,tzinfo=ZONE)+timedelta(days=1,hours=BOUNDARY)


def validate(s,body,origin,created,modified):
    name=MEMBER.fullmatch(s)
    edition=EDITION.search(clean(body).replace(' ',''))
    issue=datetime.strptime(name[1],'%Y%m%d').date()
    if not edition:return 'no date',{}
    day=date(*map(int,edition.group(2,3,4)))
    if day!=issue or edition[1]!=name[2]:return 'different issue',{}
    end=posted(issue)
    if not(created and modified and created.tzinfo and modified.tzinfo and created<=modified<end):
        return 'metadata',{}
    value=extract(body)
    if not value:return 'not national monthly',{}
    if date.fromisoformat(value['period'])!=(day.replace(day=1)-timedelta(days=1)).replace(day=1):
        return 'wrong period',{}
    if len(value['numbers'])!=3:return 'needs review',value
    return 'verified',dict(**value,issue=str(day),number=int(name[2]),available=int(end.timestamp()),
               source=BASE+s,digest=origin,created=created.isoformat(),modified=modified.isoformat())


def parse(file):
    raw=obtain(file,False)
    if raw is None:return 'unavailable',{}
    doc=PdfReader(BytesIO(raw));meta=doc.metadata
    body='\n'.join(q.extract_text()for q in doc.pages)
    identity=hashkey(raw)
    save(PREPARED/(file.split('/')[-1]+'.json'),dict(source=BASE+file,digest=identity,body=body))
    return validate(file,body,identity,meta.creation_date,meta.modification_date)


def cfg():
    return dict(seed=SEED,seeds=list(SEEDS),index=sha(MARK),reader=sha(Path(__file__)),
          since=str(START),before=str(END),zone=ZONE.key,hours=BOUNDARY,terms=list(GROUPS),
          sources=sha(Path(value_monthlymail.__file__)))


@lru_cache(1)
def records():
    if not SUMMARY.exists():
        assert not (OUT/'frozen.json').exists()
        before=time.monotonic()
        files=manifest()
        rows=[];tape=[]
        for file in files:
            state,v=parse(file)
            tape.append(dict(file=file,status=state))
            if state=='verified':rows.append(v)
            elif state not in ('not national monthly',):print(file,state,str(v)[:185],flush=True)
        assert len(set(v['period']for v in rows))==len(rows)
        assert len(rows)==36 and len({v['issue'][:7]for v in rows})==36
        assert [v['available']for v in rows]==sorted(v['available']for v in rows)
        publish(SUMMARY,dict(spec=cfg(),table=table(SUMMARY.with_suffix('.csv'),tape),values=rows,
           digest=digest(rows),utc=stamp(),seconds=time.monotonic()-before))
    a=read(SUMMARY)
    assert a['spec']==cfg()and a['table']==sha(SUMMARY.with_suffix('.csv'))and a['digest']==digest(a['values'])
    for row in a['values']:
        file=row['source'].removeprefix(BASE)
        assert sha(STORE/file)==row['digest']
    return a['values']


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--check-available',action='store_true')
    if p.parse_args().check_available:
        from collections import Counter
        checks=Counter()
        for path in sorted((STORE/'pdf').glob('*.pdf.receipt')):
            file='pdf/'+path.name[:-8]
            state,d=parse(file)
            checks[state]+=1
            if state not in ('verified','not national monthly'):print(file,state,str(d)[:218])
        print(stamp(),checks)
    else:print(stamp(),len(records()))
