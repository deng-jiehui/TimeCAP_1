"""Parse calendar and validity of archived map editions. No weather encoder and no target outcomes."""
from value_areal import (ROOT,STORE,ENDPOINT,INFO,DAY,sha,SEED,MODES,path,address,utc,monotonic,flag,read,
         publish,Image,ArgumentParser,target,OUT,Counter,hashkey,datetime,timezone)
from value_mapfit import np,REPORT
from collections import defaultdict

from pathlib import Path

HOUR=3600
WAIT=3*HOUR
HEAD={1:'9c5551898111',2:'38e22c09948a'}
PREFIX=((471,128,'f142ddb4399c'),(481,125,'1741f6cbdfa1'),(491,115,'05cbca56c018'))
DOC=ROOT/'letters.json'
TRAIN=366
DIGITS=('1c363636363636361c','0c1c0c0c0c0c0c0c1e','1c3e26060408123e3e','1c3e26060c0606363c','06060e1616363f0606','1f1c303c1e0626363c','061c18303c3636361c','3e3e2204040c0c1818','1c36323a1c2e26361c','1c3636361e060c1c30')
ENCODE={bytes.fromhex(v):str(i)for i,v in enumerate(DIGITS)}
def digits(b,x,n):
 v=b[:,x:x+6*n]
 return ''.join(ENCODE.get((np.packbits(v[:,j:j+6],axis=1)[:,0]>>2).tobytes(),'?')for j in range(0,6*n,6))


def runs(b):
    p=np.r_[0,b,0].astype(int)
    return list(zip(np.flatnonzero(np.diff(p)==1),np.flatnonzero(np.diff(p)==-1)))


def code(x):
    return hashkey(np.packbits(x).tobytes())


def header(b,horizon):
    if code(b[461:470,63:167])[:12]!=HEAD[horizon]:return False
    return all(code(b[y:y+9,63:x])[:12]==v for y,x,v in PREFIX)


def dayline(part,left):
    """Identify month, weekday and the numeric date separately. Refuse an ambiguous print."""
    # Only test feasible positions for DD YYYY. Most candidates fail the first two digits.
    possible=[x for x in range(172,229)if digits(part,x+15,2)=='20' and
          '?'not in digits(part,x+27,2)and '?'not in digits(part,x,2)]
    if len(possible)!=1:return
    x=possible[0]
    breaks=[(a+left,b+left)for a,b in runs(~part[:,left:x].max(0)) if b-a>=3]
    if len(breaks)!=2:return
    dow=part[:,left:breaks[0][0]]
    month=part[:,breaks[0][1]:breaks[1][0]]
    token=lambda z:code(z[:,z.any(0)])
    return digits(part,x,2),digits(part,x+15,4),token(dow),token(month)


def stamps(ink,start,horizon):
    if not header(ink,horizon):return None
    issue=digits(ink[491:500],115,4)
    if '?'in issue or int(issue[2:])>=60 or int(issue[:2])>=24:return None
    parts=[dayline(ink[j:j+9],x)for j,x in ((471,129),(481,126),(491,150))]
    days=[start,start+DAY,start-horizon*DAY]
    symbols=[]
    for info,ts in zip(parts,days):
        if info is None:return None
        dd,year,dow,month=info
        date=datetime.fromtimestamp(ts,timezone.utc)
        if (dd,year)!=(date.strftime('%d'),date.strftime('%Y')):return None
        symbols.extend([(dow,date.strftime('%a')),(month,date.strftime('%b'))])
    posted=days[-1]+int(issue[:2])*HOUR+int(issue[2:])*60
    if not abs(posted-(days[-1]+18*HOUR))<=3*HOUR:return None
    if posted+WAIT>=days[-1]+DAY:return None
    return posted,symbols


def available(path_):
    assert sha(path_)==read(path_.with_suffix('.json'))['sha']
    with Image.open(path_)as frame:
        rgb=np.asarray(frame.convert('RGB'))
    assert rgb.shape==(562,750,3)
    return rgb


def ink(a):return ~np.any(a!=0,axis=-1)


def learn(frames):
    # Infer printed month and weekday tokens using the early issuer calendar only. A conflict is not resolved by voting.
    book=defaultdict(lambda:defaultdict(set))
    for p,start,horizon in frames:
        decoded=stamps(ink(available(p)),start,horizon)
        if not decoded:continue
        for icon,key in decoded[1]:book[icon][key].add(p.name)
    return {k:next(iter(z))for k,z in book.items()if len(z)==1 and len(next(iter(z.values())))>=3}


def decode(image,start,horizon,book):
    rows=stamps(ink(image),start,horizon)
    if rows is None:return None
    if not all(book.get(token)==text for token,text in rows[1]):return None
    return rows[0]


def early(limit=TRAIN):
    out=[]
    for start,h in target('daily')[:limit]:
        file=path(start,h)
        note=file.with_suffix('.json')
        if not note.exists():break
        if read(note)['status']!='archived':continue
        out.append((file,start,h))
    return out


def configure():
    frames=early(TRAIN)
    assert len(frames)>=TRAIN-30
    stamp=dict(code=sha(Path(__file__)),calendar={p.name:sha(p)for p,_,_ in frames},seed=SEED,wait=WAIT)
    if DOC.exists():
        record=read(DOC)
        assert record['spec']==stamp
        return record['book']
    assert not (OUT/'frozen.json').exists()
    tick=monotonic()
    book=learn(frames)
    assert len(set(book.values()))==19
    publish(DOC,dict(spec=stamp,book=book,utc=utc(),seconds=monotonic()-tick))
    return book


def test(n):
    frames=early(n)
    assert len(frames)>=8
    book=learn(frames)
    good=bad=0
    for file,start,h in frames:
        a=available(file)
        ok=decode(a,start,h,book)
        if not ok:continue
        good+=1
        assert not decode(a,start+DAY,h,book)
        assert not decode(a,start+30*DAY,h,book)
        assert not decode(a,start,3-h,book)
        assert ok+WAIT<start
    print('investigation',len(frames),'readable',good,'wrong_date_or_period_accepted',bad,'names',len(set(book.values())))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--test',type=int)
    a=p.parse_args()
    if a.test:test(a.test)
    else:configure()
