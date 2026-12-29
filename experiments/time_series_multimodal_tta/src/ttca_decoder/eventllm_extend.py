"""Compare direct appended releases vs DeepSeek rewriting on exactly the seven history rows."""
import argparse
from pathlib import Path
from time import monotonic
from eventllm_api import Reader, SEED, MODEL, OPTIONS, SUMMARY, PRED, digest
from eventllm_data import prompt
from ground_reader import task_spec, metadata
import ground_data as gd

INTRO=("Rewrite the following history and separately sourced evidence as a standalone, concise English "
       "brief for a forecaster. Use at most 80 words. Keep recent historical levels and changes. "
       "Clearly separate history from external evidence. Retain numbers, order and uncertainty. "
       "Do not invent observations, give advice, or make a prediction. "
       "Output only the brief.\n")
DETAIL={"weather":"Keep all four precipitation probabilities in time order and amount categories.",
        "finance":"Keep both volatility levels and their short-term change. Avoid directional claims.",
        "healthcare":"Keep all four surveillance rates in order and distinguish the proxy from the target."}


def extend(out,api):
    src=gd.read(out/"sources.json")
    assert src["source"]==gd.sha(out/"seven.json")
    rows=gd.read(out/"seven.json")["rows"]
    jobs={}
    for r in rows:
        evidence=src["events"][r["id"]]["evidence"]
        if evidence:
            jobs[r["id"]]=(INTRO+DETAIL[r["ds"].split("_")[0]]+"\nHistory: "+r["summary"].strip()+
                            "\nExternal evidence: "+evidence["text"])
    replies=dict(zip(jobs,api.many("external",list(jobs.values()),SUMMARY)))
    for r in rows:
        raw=r["summary"].strip()
        evidence=src["events"][r["id"]]["evidence"]
        response=replies.get(r["id"])
        r["summaries"]=dict(direct=raw+"\n"+evidence["text"] if evidence else raw,
                            rewrite=response["text"] if response else raw)
        r["key"]=response["key"] if response else None
        r["prompts"]={arm:prompt(*task_spec(r["ds"]),s) for arm,s in r["summaries"].items()}
    return rows


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--workers",type=int,choices=range(1,9),default=6)
    ap.add_argument("--env",type=Path,default=gd.ROOT/".env")
    args=ap.parse_args()
    out=args.out
    start=monotonic()
    api=Reader(out,args.workers,args.env)
    path=out/"extended.json"
    if not path.exists():
        rows=extend(out,api)
        metadata(path,dict(rows=rows,sources=gd.sha(out/"sources.json"),model=MODEL,options=OPTIONS,
            limits=[SUMMARY,PRED],scope="extended",code=gd.sha(Path(__file__)),workers=args.workers,
            seconds=monotonic()-start))
    start=monotonic()
    rows=gd.read(path)["rows"]
    predictions=api.many("extended",[s for r in rows for s in r["prompts"].values()],PRED)
    metadata(out/"extended_deepseek.json",dict(inputs=gd.sha(path),seconds=monotonic()-start,
        predictions=[dict(hash=digest(p["prompt"]),text=p["text"],key=p["key"]) for p in predictions]))


if __name__=="__main__":
    main()

