"""As-of adapters. Keep an explicit clock, station identity, trace convention and provenance."""
from window_base import *
from measurements import AIR,reports,STATIONS
from releases import sources
from release_config import weekly_reports
from records import valid
from statements import speeches

METER="Airport precipitation windows"
# Explicit prior duration only. The presence of "next 24 hours" cannot select a lookback.
DURATION=re.compile(r"\b(?:last|past|previous|preceding|prior|trailing)\s+([1-9]\d*)\s*[- ]?(hours?|hrs?|h|days?|d)\b",re.I)
MEASURE_NEEDED=re.compile(r"\b(accumulat(?:ed|ion|ions)|amounts?|totals?|how much)\b",re.I)


def hours(q,default):
    periods={int(x)*(24 if unit.lower().startswith("d") else 1) for x,unit in DURATION.findall(q)}
    return periods.pop() if len(periods)==1 else default


def default(t,i):
    z=view(t)
    return int((z["end"][i]-z["times"][i])//CLOCK)


@lru_cache(maxsize=None)
def stations(t):
    result={}
    for port in AIR[t]:
        seq,url=reports(port,int(max(view(t)["times"])))
        # Keep the last valid report per complete UTC hour. No partial-hour or future report.
        result[port]=({ts//CLOCK:(ts,amt,s) for ts,(_,amt),s,_ in seq},url)
    return result


def span(bins,last,n):
    if n<=0 or n>len(bins):return
    rows=[bins.get(i) for i in range(last+1-n,last+1)]
    if not all(rows):return
    if any(abs(b[0]-a[0]-CLOCK)>600 for a,b in zip(rows,rows[1:])):return
    # Trace is precipitation below measurement resolution. Preserve it as a separate count.
    assert all((x is None)==(r=="T") for _,x,r in rows)
    amount=round(sum(x or 0 for _,x,_ in rows),4)
    traces=sum(r=="T" for _,_,r in rows)
    return rows[0][0]-CLOCK,rows[-1][0],amount,traces,rows


def measure(t,i,n):
    if t not in AIR:return
    cut=int(view(t)["times"][i])
    last=(cut-1800)//CLOCK-1
    observed=[]
    for port,(bins,link) in stations(t).items():
        fresh=span(bins,last,n)
        if fresh is None:continue
        assert fresh[1]+1800<=cut
        prev=span(bins,last-n,n)
        if prev is not None and abs(fresh[0]-prev[1])>600:prev=None
        observed.append((port,prev,fresh,link))
    if not observed:return
    newest=max(row[2][1] for row in observed)
    title=f"{PLACES[t]} airport observed precipitation accumulation totals for {n} reported hours"
    details=[]
    for port,prev,current,_ in observed:
        a,b,total,traces,_=current
        note=f"{port} {stamp(a)} through {stamp(b)} measurable total {total:.2f} inches, traces {traces}"
        if prev:note+=f", preceding {n} reports {prev[2]:.2f} inches, traces {prev[3]}"
        details.append(note+".")
    current=[x for _,_,x,_ in observed]
    same=[(a,b) for _,a,b,_ in observed if a is not None]
    value=np.mean([x[2] for x in current])
    title2=f"{title}. Latest complete hourly report bins, not up to the decision instant. "
    short=title2+f"{len(observed)} reporting stations, mean precipitation {value:.3f} inches. "
    shift=[]
    if same:
        before,after=[float(np.mean([x[2] for x in g])) for g in zip(*same)]
        short+=f"Matched stations {len(same)}, mean inches {before:.3f} to {after:.3f}. "
        shift=[after-before]
    short+=" ".join(details)+" Trace is below measurement resolution. These are local observations only."
    raw="\n".join(port+" "+str(rows[-1]) for port,prev,fresh,_ in observed for rows in (prev,fresh) if rows)
    return card(METER,"observed_interval",newest+1800,observed[0][-1],title,short+"\n"+raw,short,
                [n,len(observed),value,sum(x[3] for x in current)],shift,scope=PLACES[t],
                evidence=[x[-1] for x in observed])


@lru_cache(maxsize=1)
def compiled():
    weekly={d["uid"]:d for d in weekly_reports().values()}
    releases=defaultdict(list)
    for item in sources():
        site=item["series"]
        v=item["value"]
        d=weekly[item["source"]]
        if len(v)==3:
            line=f"Clinical laboratory specimens tested {v[0]:.0f}, influenza positive {v[1]:.0f}, percent positive {v[2]}%."
        else:
            assert site=="Reported mortality share" and len(v)==1
            line=f"Deaths attributed to pneumonia and influenza {v[0]}% of deaths. No absolute count supplied."
        title="US CDC "+site+" for week ending "+item["date"]
        text=title+". "+line
        # Never attach a weekly narrative that was not yet released at the table timestamp.
        detail=item["extra"] if item["method"]=="linked" else d["body"]
        if item["method"]!="linked":assert d["ts"]<=item["available"]
        assert detail
        releases[site].append(card(site,"reported_level",item["available"],item["url"],title,
                      text+"\n"+detail,text,v,evidence=[item["source"],item["method"]]))
    return releases,speeches()


def releases_at(t,i):
    feeds,speeches_=compiled()
    previous=[doc(x) for x in listing(t,i)]
    series={v["source"] for v in previous if v["level"]}
    cutoff=int(view(t)["times"][i])
    groups=feeds if t.startswith("health") else {}
    if t.startswith("finance"):
        groups=defaultdict(list)
        for d in speeches_:groups[d["source"]].append(d)
    for name,records in groups.items():
        allowed=[d for d in records if 0<=cutoff-d["ts"]<14*DAY]
        if not allowed:continue
        if not allowed[0]["level"]:yield from allowed
        elif name not in series:yield max(allowed,key=lambda d:(d["ts"],d["uid"]))


def test():
    assert hours("accumulation during the last 5 hours",24)==5
    assert hours("previous 2 days",24)==48 and hours("over the past 17h",24)==17
    assert hours("rain next 2 hours",24)==24 and hours("next 2 days",24)==24
    assert hours("past 18 h vs past 2 days",24)==24
    seq={i:(i*CLOCK+3200,.2,"0.20") for i in range(8)}
    assert span(seq,7,5)[2]==1.
    seq[7]=(7*CLOCK+3050,None,"T")
    assert span(seq,7,5)[2:4]==(.8,1)
    del seq[4]
    assert span(seq,7,5) is None
    assert span(seq,7,10000000) is None
    assert span(seq,7,2)[2]==.2
    for t in AIR:
        i=points(t,"practice")[0]
        sample=measure(t,i,24)
        if sample:
            cut=int(view(t)["times"][i])
            assert valid(sample,PLACES[t],cut,cut+DAY)
            assert not valid(sample,"another area",cut,cut+DAY)
            assert not valid(sample,PLACES[t],sample["ts"]-1,cut+DAY)
            assert not sample["begin"] and not sample["until"]


if __name__=="__main__":
    test()
    for t in TASKS:
        print(t,Counter(x["source"] for i in points(t,"cal") for x in releases_at(t,i)))
