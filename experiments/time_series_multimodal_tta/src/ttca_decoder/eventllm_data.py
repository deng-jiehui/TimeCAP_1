"""Prepare outcome-blind paired queries from earlier development periods only."""
import argparse
import time
from pathlib import Path
from unittest.mock import patch
import numpy as np
import ground_data as gd
from ground_reader import task_spec, metadata
from eventllm_api import Reader, SEED, SUMMARY, PRED, MODEL, OPTIONS, digest

N = 400
ARMS = ("history","direct","rewrite")
AIR = ("weather_ny","weather_sf","weather_hs")
SIZES = dict(healthcare_positive=158,healthcare_mortality=134)
HISTORY = ("Write a concise English weather summary of these previous 24h measurements in "
           "at most 38 words. Retain recent levels and trends, especially humidity and pressure. "
           "Report only supplied observations. Do not predict rain or give advice.\n")
EDIT = ("Write a concise standalone English weather brief in at most 70 words from the inputs. "
        "Separate observations from airport forecasts. Retain the recent humidity and pressure "
        "trend and forecast rain intensity and times. Mention missing coverage, if any. "
        "Do not turn a forecast into an observation or add a conclusion or any new facts.\n")
QUESTION = ("Will the airport record moderate or heavier rain at least once in the next 24 hours? "
            "Light rain alone and rain in the vicinity do not count. Forecasts, if present, are "
            "uncertain. Uncovered hours are unknown.")
MORTALITY = ("Summarize this 20-week history in English in at most 75 words. Retain recent levels "
             "and changes in the percentage. No predictions or advice. Weekly rows oldest first: "
             "influenza deaths, pneumonia deaths, total deaths, combined percentage.\n")


def prompt(question,names,summary):
    options = " / ".join(f"{a} = {b}" for a,b in zip("ABC",names))
    return f"{question}\n{options}\n\n{summary.strip()}\n\nReply with exactly one letter only."


def observations(x):
    a = x.astype(float).copy()
    a[:,2] -= 273.15
    means = np.vstack([a.reshape(4,6,5).mean(1),a[-1]])
    means[:4,4] = np.angle(np.exp(1j*np.deg2rad(a[:,4])).reshape(4,6).mean(1),deg=True)%360
    return ("Four successive six-hour means, then last hour. Columns: humidity %, pressure hPa, "
            "temperature C, wind m/s, wind direction degrees.\n" +
            "\n".join(", ".join(f"{v:.1f}" for v in line) for line in means))


def forecast(a,age):
    parts=[]
    for i,(rain,mod,ts,loss,w,g,cloud,covered) in enumerate(a):
        rain_text = "moderate or heavier rain" if mod else "light rain" if rain else "no rain indicated"
        extras = [rain_text]
        if ts:
            extras.append("thunder")
        if cloud:
            extras.append("broken/overcast")
        if loss:
            extras.append(f"visibility {6-loss:g} mi")
        extras.append(f"wind {w*30:.0f} kt")
        if g:
            extras.append(f"gust {g*40:.0f} kt")
        parts.append(f"{6*i:02d}-{6*i+6:02d} UTC: "+(", ".join(extras) if covered else "no coverage"))
    return f"Airport forecast for next 24h, issued {age:.1f}h ago. Possible conditions by interval: "+"; ".join(parts)


def stations(api):
    import taf_cond_data as t
    rows=[]
    a,b=N*3//5,N*4//5
    for ds in AIR:
        d=t.weather(ds,t.END)
        assert N<t.MID-2
        for i in [*range(a,b-2),*range(b,N)]:
            event=d["event"][i]
            bins=event[:32].reshape(4,8)
            available=bool(d["valid"][i])
            assert available==bool(bins[:,-1].sum())
            rows.append(dict(ds=ds,id=str(d["ids"][i]),date=str(d["days"][i]),i=i,k=2,
                split="cal" if i<b else "hold",obs=observations(d["x"][i]),
                taf=forecast(bins,event[-2]*24) if available else "",
                issue=str(d["issue"][i]) if available else None,
                product=str(d["products"][i]) if available else None,
                rain=int(bins[:,1].any()),rain_bins=bins[:,1].astype(int).tolist()))
    hist=api.many("history",[HISTORY+r["obs"] for r in rows],SUMMARY)
    queries=[EDIT+"Observations: "+h["text"]+"\n"+r["taf"] for r,h in zip(rows,hist) if r["taf"]]
    merged=iter(api.many("rewrite",queries,SUMMARY))
    for r,h in zip(rows,hist):
        e=next(merged) if r["taf"] else h
        r["keys"]=[h["key"],e["key"]]
        r["summaries"]=dict(history=h["text"],direct=(h["text"]+"\n"+r["taf"]).strip(),rewrite=e["text"])
        r["prompts"]={key:prompt(QUESTION,["no","yes"],s) for key,s in r["summaries"].items()}
    return rows


def seven(api):
    rows=[]
    for ds in gd.DS:
        with patch.object(gd,"prefix_label",lambda ds,n:np.full(n,-1,int)):
            d=gd.load(ds)
        n=SIZES.get(ds,N)
        a,b=n*3//5,n*4//5
        assert d.ready[n-1]<d.start[int(.8*int(.8*d.n))]
        question,names=task_spec(ds)
        for i in range(a,n):
            if i<b and d.ready[i]>=d.start[b]:
                continue
            row=dict(ds=ds,id=str(d.ids[i]),date=str(d.dates[i]),i=i,k=d.k,
                     split="cal" if i<b else "hold",source=int(d.source_index[i]))
            if d.valid[i]:
                row["summary"]=d.texts[i]
            else:
                assert ds==gd.MORT and d.x[i].shape==(20,4)
                row["repair"]=MORTALITY+"\n".join(f"{f:g}, {p:g}, {t:g}, {v:.3f}"
                                                  for f,p,t,v in d.x[i])
            rows.append(row)
    missing=[r for r in rows if "repair" in r]
    for r,h in zip(missing,api.many("calendar",[r["repair"] for r in missing],SUMMARY)):
        r.update(summary=h["text"],keys=[h["key"]])
    for r in rows:
        r["prompts"]={"history":prompt(*task_spec(r["ds"]),r["summary"])}
    return rows


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--env",type=Path,default=gd.ROOT/".env")
    ap.add_argument("--workers",type=int,default=4,choices=range(1,9))
    ap.add_argument("--group",choices=["stations","seven"],required=True)
    args=ap.parse_args()
    np.random.seed(SEED)
    start=time.monotonic()
    out=args.out
    api=Reader(out,args.workers,args.env)
    path=out/(args.group+".json")
    if not path.exists():
        rows=stations(api) if args.group=="stations" else seven(api)
        metadata(path,dict(rows=rows,seconds=time.monotonic()-start,model=MODEL,options=OPTIONS,
            workers=args.workers,limits=[SUMMARY,PRED],prefix=N,sizes=SIZES,ratio=[.6,.2,.2],
            scope=args.group,code={p.name:gd.sha(p) for p in gd.HERE.glob("eventllm_*.py")
                                  if p.stem in ("eventllm_api","eventllm_data")}))
    rows=gd.read(path)["rows"]
    start=time.monotonic()
    predictions=api.many(args.group,[s for r in rows for s in r["prompts"].values()],PRED)
    metadata(out/(args.group+"_deepseek.json"),dict(inputs=gd.sha(path),seconds=time.monotonic()-start,
        predictions=[dict(hash=digest(p["prompt"]),text=p["text"],key=p["key"]) for p in predictions]))


if __name__=="__main__":
    main()

