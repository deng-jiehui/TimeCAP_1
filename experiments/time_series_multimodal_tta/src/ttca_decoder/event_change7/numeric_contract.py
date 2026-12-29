"""Timestamp-safe controlled views of one record. Real and artificial variants never share a corpus row."""
from change_library import *
from claim_text import LIMIT_DISPLAY
from records import valid
from meters import METER

NUM=r"[-+]?\d+(?:\.\d+)?%?"
BOTH=re.compile(r"(?:^|[.,;]\s+)(?P<field>[-A-Za-z0-9>=＜＞_%/ ()]{1,62}?) "
                r"(?P<old>"+NUM+r") to (?P<new>"+NUM+r")(?=$|[,.; ]|$)")
ORDERS=("original","same","opposite")


def extract(d):
    # Only typed, explicitly paired updates. A printed interval with two endpoints is not an update.
    if not d["change"] or d["kind"]=="chart_estimate":return ()
    excerpt=clean(d["display"])[:LIMIT_DISPLAY]
    pairs=[]
    for m in BOTH.finditer(excerpt):
        field=m["field"].strip()
        a,b=m["old"],m["new"]
        if not re.search("[A-Za-z]",field) or a.endswith("%")!=b.endswith("%"):continue
        clause=field+" "+a+" to "+b
        if excerpt.count(clause)!=1:continue
        # Restrict duplication by exact label, not by incidental suffixes of longer fields.
        pairs.append((field,a,b))
    counts=Counter(name for name,_,_ in pairs)
    return tuple(row for row in pairs if counts[row[0]]==1)


def number(v):
    return float(v.removesuffix("%"))


def moved(pairs):
    return sum(number(a)!=number(b) for _,a,b in pairs)


def ordered(d,version):
    entries=extract(d)
    if not entries:return ""
    if version not in ORDERS:raise ValueError(version)
    location=d["scope"]
    time="Available "+stamp(d["ts"])+"."
    if d["begin"] is not None and d["until"] is not None:
        time+=f' Applies from {stamp(d["begin"])} to {stamp(d["until"])}.'
    if d["source"]==METER:
        time+=f' Two preceding windows of {int(d["level"][0])} hourly reports on the same sites.'
    # Omit directional headlines from all three numeric views. Preserve source, place, times and field names.
    result=[time+" "+location+" "+d["source"]+". Published measurements in earlier to later order."]
    for name,a,b in entries:
        if number(a)==number(b):b=a
        if version=="same":b=a
        if version=="opposite":a,b=b,a
        result.append(f"{name} {a} to {b}")
    text="\n".join(result)
    assert len(text)<=LIMIT_DISPLAY+260
    return text


def test():
    base=dict(change=[.3],kind="revision",display="Updated. Observed change -1.5% to +3.0%, stable 12 to 12.",
             scope="example",source="Two measurements",ts=123456789,begin=None,until=None)
    assert extract(base)==(("Observed change","-1.5%","+3.0%"),("stable","12","12"))
    assert moved(extract(base))==1
    assert "-1.5% to -1.5%" in ordered(base,"same")
    assert "+3.0% to -1.5%" in ordered(base,"opposite")
    assert not extract(dict(base,change=[]))
    assert not extract(dict(base,kind="chart_estimate"))
    assert not extract(dict(base,display="Series 1% to 3."))
    assert not extract(dict(base,display="Change from 2018-04-20 to 2018-04-28."))
    assert not extract(dict(base,display="Temp 1 to 2, Temp 2 to 3"))
    assert not extract(dict(base,display="Temp 1 to unknown"))
    other=dict(base,display="Amount 1.01 to 1.01")
    assert len(set(ordered(other,a)for a in ORDERS))==1
    tally=Counter()
    for t in TASKS:
        for phase in PERIODS:
            for i in index(t,phase):
                for key in choices(t,i):
                    d=finding(key)
                    pairs=extract(d)
                    if not pairs:continue
                    actual,still,reversed_=map(lambda v:ordered(d,v),ORDERS)
                    assert bool(actual!=still)==bool(moved(pairs))==bool(actual!=reversed_)
                    for name,a,b in pairs:
                        assert name+" "+a+" to "+b in clean(d["display"])[:LIMIT_DISPLAY]
                    tally[phase,"all"]+=1
                    tally[phase,"moving"]+=int(bool(moved(pairs)))
                    tally[phase,d["source"]]+=1
    return {str(k):v for k,v in tally.items()}


if __name__=="__main__":print(test())
