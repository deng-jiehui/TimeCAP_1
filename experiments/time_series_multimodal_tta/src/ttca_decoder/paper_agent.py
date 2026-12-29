"""Let DeepSeek search a tool catalog, inspect training coverage and commit its plan."""
import argparse
import json
from pathlib import Path
from time import monotonic
import numpy as np
import requests
from ground_reader import metadata, publish, task_spec, sha
from paper_tools import fetch, TOOLS, ROOT
from paper_tools_cache import read

OUT=ROOT.parent
MODEL="deepseek-flash"
ENDPOINT="https://api.deepseek.com/chat/completions"
TOOLS_BY_NAME={t["function"]["name"]:t["function"] for t in TOOLS}
DOMAINS=dict(weather=("mos","taf"),finance=("market",),healthcare=("ili",))
SPEC=dict(type="object",properties=dict(
    tool=dict(type="string",enum=list(TOOLS_BY_NAME)),
    code=dict(type="string"),cycle=dict(type="integer",enum=[0,6,12,18]),
    role=dict(type="string",enum=["forecast","relative","hedged","unhedged","currency","surveillance"])),
    required=["tool","code","cycle","role"],additionalProperties=False)
SCHEMA=dict(type="object",properties=dict(
    requests=dict(type="array",items=SPEC,maxItems=6),
    keep=dict(type="array",items=dict(type="integer"),maxItems=6),reason=dict(type="string")),
    required=["reason","requests","keep"],additionalProperties=False)
BASE="""You are a research agent, NOT a forecaster. Choose external public signals to retrieve for this task.
Use the best geographic and temporal match. Select tool names, identifiers and issue cycles yourself.
Use only the provided catalog. Never invent observations. Search by issuing requests. No predictions or labels.
Code = four letter ICAO airport for mos or taf, exact US ETF ticker for market, or Delphi region for ili (nat for national).
Cycle is previous UTC day for mos. Use 12 as ignored placeholder otherwise.
Role = forecast for weather, relative for broad/style/credit market proxies, surveillance for public health.
For Japan, use hedged for currency-hedged Japan exposure, unhedged for USD Japan equity returns, currency
for USD per yen exposure. Do not confuse hedged and unhedged. No short, leveraged or inverse products.
System supplies dates. First search: keep=[], requests with your proposed calls.
After observation: keep is a list of successful 0-based call IDs to retain. If coverage is adequate, commit with
requests=[] and keep all complementary relevant calls. If a call fails, recover by requesting alternatives.
Keep the reason short. No extra keys."""
GUIDANCE=dict(
    weather="Find a representative airport for the city. Seek numerical precipitation guidance for the latest "
    "allowed cycle (18 UTC) and a backup (12 UTC), plus the latest independent airport bulletin. "
    "Use one airport for comparability. A target spans the following 00-24 UTC day.",
    healthcare="This is a US national series. Retrieve the nationwide first published outpatient illness signal "
    "as an imperfect proxy. Only reports strictly before the target week can be used.",
    finance="Origin is the last input day's New York close. Only New York listed ETFs, available throughout "
    "2019-2023. The system will compute returns automatically. Avoid copying the index. ")
def prompt(ds):
    domain=ds.split("_")[0]
    hint=GUIDANCE[domain]
    if ds=="finance_nikkei":
        hint+="Seek complementary Japanese equity ETFs trading after Tokyo closes, both currency hedged and unhedged, plus a yen proxy to remove currency exposure."
    if ds=="finance_sp500":
        hint+="Seek market breadth, technology and high yield credit proxies."
    catalog=[f"{name} {spec['description']}" for name,spec in TOOLS_BY_NAME.items()]
    return "\n".join([BASE,*catalog,task_spec(ds)[0],hint])

def resolve(ds,item):
    name,code,role=item["tool"],item["code"].strip().upper(),item["role"]
    if name not in DOMAINS[ds.split("_")[0]]:
        raise ValueError("Wrong modality for target")
    if name=="market":
        if role not in ("relative","hedged","unhedged","currency"):
            raise ValueError("Provide a market role")
        return dict(ticker=code)
    if name=="ili":
        return dict(region=code.lower(),lag=1)
    return dict(station=code,**(dict(cycle=item["cycle"]) if name=="mos" else {}))

def span(ds,dates):
    dt=dates.astype("datetime64[D]")
    days=90 if ds.startswith("healthcare") else 10 if ds.startswith("finance") else 0
    return dict(start=str(dt.min()-np.timedelta64(days,"D")),end=str(dt.max()))

def execute(out,ds,item,days,offline):
    params=resolve(ds,item)
    df,r=fetch(item["tool"],dict(**params,**span(ds,days)),root=out/"raw",offline=offline)
    if item["tool"]=="market" and (r["instrument"]!="ETF" or r["clock"]!="America/New_York"):
        raise ValueError("Expected NY-session ETF")
    if not df.valid.any():
        raise ValueError("No valid rows")
    return df,r

def plan(out,ds,dates,train,api,folder):
    messages=[dict(role="system",content=prompt(ds)),dict(role="user",
        content="Search step. Return only requests, an array of proposed tool calls. Nothing has been queried yet. "
        "Provide tool, code, cycle and role for each call. Choose the exact identifiers yourself.")]
    calls=[]
    for round_no in range(4):
        path=folder/f"round{round_no}.json"
        if path.exists():
            trace=read(path)
            assert trace["messages"]==messages
            calls=trace["calls"]
            choice=trace["choice"]
        else:
            schema=SCHEMA if any(o["ok"] for o in calls) else dict(
                type="object",properties=dict(requests=dict(type="array",items=SPEC,minItems=1,maxItems=6)),
                required=["requests"],additionalProperties=False)
            request=dict(model=MODEL,messages=[*messages,dict(role="user",
                         content="Return a JSON object satisfying this schema. "+json.dumps(schema))],
                         response_format={"type":"json_object"},thinking={"type":"disabled"},
                         seed=2026,temperature=0,top_p=1,max_tokens=900)
            r=api.post(ENDPOINT,json=request,timeout=90,allow_redirects=False)
            r.raise_for_status()
            response=r.json()
            assert response["model"]==MODEL
            choice=json.loads(response["choices"][0]["message"]["content"])
            choice.setdefault("keep",[])
            print(ds,round_no,choice,flush=True)
            for item in choice["requests"][:max(0,10-len(calls))]:
                obs=dict(id=len(calls),request=item,ok=False)
                try:
                    df,rec=execute(out,ds,item,dates[train],False)
                    obs.update(ok=True,rows=len(df),available=int(df.valid.sum()),
                               coverage=round(float(df.valid.mean()),3),clock=rec["clock"],
                               first=str(df[df.valid].issued.iloc[0]),last=str(df[df.valid].issued.iloc[-1]))
                    metadata(folder/f"explore_{len(calls)}.json",rec)
                except (ValueError,TypeError,KeyError,requests.RequestException,FileNotFoundError) as exc:
                    obs["error"]=str(exc)[:160]
                calls.append(obs)
            metadata(path,dict(messages=messages,choice=choice,calls=calls,request=request,raw=response))
        valid=list(dict.fromkeys(i for i in choice["keep"] if 0<=i<len(calls) and calls[i]["ok"]))
        if not choice["requests"] and valid:
            keep=[]
            seen=set()
            for i in valid:
                item=calls[i]["request"]
                key=(item["tool"],str(resolve(ds,item)))
                if key not in seen:
                    keep.append(i)
                    seen.add(key)
            return dict(dataset=ds,calls=calls,keep=keep,reason=choice["reason"],model=MODEL,
                        messages_sha=[sha(folder/f"round{j}.json") for j in range(round_no+1)])
        messages.extend([dict(role="assistant",content=json.dumps(choice)),dict(role="user",
            content="Observed on training dates only. Keep successful call IDs, not codes. "+
            json.dumps(calls)+(" Commit now without new requests." if round_no>=2 else ""))])
    raise RuntimeError("No chosen tool. Inspect the agent trace for "+ds)

def run(out,ds,api,offline):
    start=monotonic()
    folder=out/"agent"/ds
    folder.mkdir(parents=True,exist_ok=True)
    with np.load(out/"encoder"/(ds+".npz")) as a:
        dates,train=a["dates"],a["tr"]
    p=folder/"plan.json"
    if not p.exists():
        if offline:
            raise FileNotFoundError(p)
        record=plan(out,ds,dates,train,api,folder)
        record.update(code=sha(Path(__file__)),seconds=monotonic()-start,
                      endpoint=ENDPOINT)
        metadata(p,record)
    cfg=read(p)
    for i in cfg["keep"]:
        path=folder/f"series_{i}.csv"
        if path.exists() and path.with_suffix(".json").exists():
            assert sha(path)==read(path.with_suffix(".json"))["sha256"]
            continue
        item=cfg["calls"][i]["request"]
        df,info=execute(out,ds,item,dates,offline)
        publish(path,lambda f:f.write(df.to_csv(index=False).encode()))
        metadata(path.with_suffix(".json"),dict(info,sha256=sha(path),request=item,plan=sha(p)))
        print(ds,i,item,info["valid"],"of",info["rows"],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--datasets",nargs="+",default=["healthcare_positive","healthcare_mortality",
        "finance_nikkei","finance_sp500","weather_sf","weather_hs","weather_ny"])
    p.add_argument("--offline",action="store_true")
    a=p.parse_args()
    api=requests.Session()
    api.trust_env=False
    if not a.offline:
        import sys
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
        from llm_evidence_client import load_env_file
        cfg={}
        load_env_file(Path(__file__).resolve().parents[4]/".env",target=cfg)
        api.headers["Authorization"]="Bearer "+cfg["DEEPSEEK_API_KEY"]
    failed=[]
    for ds in a.datasets:
        try:
            run(a.out,ds,api,a.offline)
        except Exception as exc:
            failed.append(ds)
            print("FAILED",ds,repr(exc),flush=True)
    if failed or any(not (a.out/"agent"/ds/"plan.json").exists() for ds in a.datasets):
        raise RuntimeError("Uncommitted source plan")

