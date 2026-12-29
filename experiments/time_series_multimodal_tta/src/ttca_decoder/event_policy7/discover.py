"""The 9B first specifies needs without a directory, then searches a joint catalog."""
from pathlib import Path
from argparse import ArgumentParser
from time import monotonic
import re
import numpy as np
from study_config import RUN, SOURCE, SPEC, load_config, read, publish, sha, utc, digest
from inference import Model
from registry import library


def numeric():
    return [e.name for e in library(False)[0]]


def catalog():
    events=read(SOURCE/"public/pages/index.json")["streams"]
    regular=numeric()
    book="\n".join(f"{i+1}. {s}" for i,s in enumerate(regular))
    docs="\n".join(f"{code}. {desc}" for code,desc in sorted(events.items()))
    return regular,events,book,docs


def propose(model):
    start=monotonic()
    names,docs,books,press=catalog()
    tasks=list(SPEC)
    goals=("a direct observation or near-term physical or economic forecast",
           "an independently measured leading indicator rather than a duplicate",
           "an unexpected localized event or an official update that alters the outlook",
           "a correction, cancellation, exception, or evidence that could reverse the first signal")
    queries=[]
    for t in tasks:
        for need in goals:
            queries.append((f"Prediction task: {SPEC[t]['question']}\nYou are researching public archives. "
                f"Suggest a precise search query for {need}. Use location and measurable variables. "
                "No predictions, dates, URLs or explanations. Only 4 to 12 keywords in English.",0))
    look=model.run("propose independent search queries",queries)
    paths={}
    prompts=[]
    for i,t in enumerate(tasks):
        paths[t]={"needs":[e[1] for e in look[i*4:i*4+4]]}
        for j in range(4):
            first=j<2
            form=("Return the top 5 distinct integer catalog numbers, best match first. Output numbers "
                  "only, separated by spaces." if first else
                  "Return up to 5 matching codes from the list, best first. Only codes separated by spaces.")
            s=(f"Forecast: {SPEC[t]['question']}\nSearch intent: {paths[t]['needs'][j]}\n"
               f"Catalog:\n{books if first else press}\n"
               "Use only records explicitly relevant to the target, local scope and horizon. "+form)
            prompts.append((s,0))
    result=model.run("identify and prioritize publishing products",prompts)
    for i,t in enumerate(tasks):
        raw=[z[1] for z in result[i*4:i*4+4]]
        ranks=[]
        for s in raw[:2]:
            ranks.append(list(dict.fromkeys(names[int(a)-1] for a in re.findall(r"\b[0-9]+\b",s)
                                            if 1<=int(a)<=len(names)))[:5])
        sources=[list(dict.fromkeys(v for v in re.findall(r"[A-Z]+",s.upper()) if v in docs))[:5]
                 for s in raw[2:]]
        paths[t].update(raw=raw,ranks=ranks,sources=sources)
        print(t, raw, flush=True)
    return dict(start_utc=utc(),agent=paths,records=names,publishers=docs,
                code=sha(Path(__file__)),
                prompts=digest([queries,prompts]),seconds=monotonic()-start,device=model.device)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--physical",type=int,choices=(0,1),required=True)
    a=p.parse_args()
    load_config()
    target=RUN/"discovery.json"
    if target.exists():
        print("using prior receipt",sha(target))
    else:
        m=Model(RUN/"proposals.sqlite",a.physical)
        try:
            publish(target,propose(m))
        finally:
            m.close()
