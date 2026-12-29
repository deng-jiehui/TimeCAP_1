"""Read-only diagnostics for completed training queries, without modifying or re-parsing execution status."""
from pathlib import Path
from time import monotonic
from collections import Counter
from argparse import ArgumentParser
from shared_fit import (clocked,written_,SENT,MADE,SEEDS,B,NEUTRAL,ARMS_NEW,HERE,clean,
    TASKS,phases,decode,table,sha,read,publish,utc,locked_task)
import numpy as np

AUDIT=NEUTRAL/"format"
NOTE=AUDIT/"manifest.json"
WRITERS=clocked.ALGOS+ARMS_NEW


def repeated_words(text):
    words=text.lower().split()
    pieces=list(zip(*(words[j:]for j in range(4))))
    return len(pieces)>len(set(pieces))


def duplicate_tail(raw):
    # Inspect the originally requested 2-6 and 6-14 word limits only. Never send the shorter string.
    parts=[x.strip()for x in clean(raw).split("|")]
    if len(parts)<3:return False,False
    topic,words,*tail=parts
    if decode(topic+" | "+words)[0]!="search":return False,False
    repeat=all(x in (topic,words)for x in tail[:-1])and (topic.startswith(tail[-1])or words.startswith(tail[-1]))
    length=2<=len(topic.split())<=6 and 6<=len(words.split())<=14
    return bool(repeat),bool(repeat and length)


def events():
    records=[]
    for group in (clocked.calendar_questions(),written_()):
        for x in group:
            author,seed=x["tag"].rsplit("_",1)
            status,topic,terms=decode(x["raw"])
            assert x["stage"]==B and author in WRITERS and int(seed)in SEEDS
            assert (status,topic,terms)==(x["status"],x["topic"],x["q"])
            invalid=status=="invalid"
            count=x["raw"].count("|")
            repeat,short=duplicate_tail(x["raw"])if invalid else (False,False)
            records.append(dict(task=x["task"],id=x["id"],i=x["i"],author=author,seed=int(seed),status=status,
                invalid=invalid,unseparated=invalid and count==0,many=invalid and count>1,
                other_error=invalid and count==1,failed_fourgram=invalid and repeated_words(x["raw"]),
                valid_fourgram=status=="search"and (repeated_words(topic)or repeated_words(terms)),
                repeated_tail=repeat,within_instructions=short))
    keys={(x["id"],x["seed"],x["author"])for x in records}
    assert len(records)==len(keys)==107*len(WRITERS)*len(SEEDS)
    return records


def counts(rows):
    fields=("invalid","unseparated","many","other_error","failed_fourgram",
            "valid_fourgram","repeated_tail","within_instructions")
    result=[]
    for g in WRITERS:
        pool=[r for r in rows if r["author"]==g]
        for name in (*TASKS,"pooled"):
            group=pool if name=="pooled"else[r for r in pool if r["task"]==name]
            for k in (*SEEDS,"all"):
                sub=group if k=="all"else [r for r in group if r["seed"]==k]
                a={key:sum(r[key]for r in sub)for key in fields}
                n=len(sub)
                assert n==(107 if name=="pooled"else len(phases(name,B)))*(len(SEEDS)if k=="all"else 1)
                assert a["invalid"]==a["unseparated"]+a["many"]+a["other_error"]
                assert a["within_instructions"]<=a["repeated_tail"]<=a["many"]
                result.append(dict(author=g,task=name,seed=k,n=n,rate=a["invalid"]/n,**a))
    return result


def summary(rows):
    output=[]
    for g in WRITERS:
        items=[x for x in rows if x["author"]==g and x["seed"]=="all" and x["task"]in TASKS]
        assert len(items)==len(TASKS)
        output.append(dict(author=g,n=sum(x["n"]for x in items),invalid=sum(x["invalid"]for x in items),
             max_abs_effect_on_verification=float(np.mean([x["rate"]for x in items])),
             max_from_strict_echoes=float(np.mean([x["within_instructions"]/x["n"]for x in items]))))
    return output


def verify_format(verify=False):
    spec=dict(source=sha(Path(__file__)),queries=sha(SENT),earlier=sha(MADE),parser=sha(HERE/"news_writer.py"),
        criteria="Four consecutive whitespace-separated tokens after lowercasing, repeated within a failed "
           "output or in either parsed field. A repeated tail has only exact repeats of original fields "
           "and at most one unfinished matching prefix. These descriptive flags cannot repair predictions "
           "or reveal which queries are good. The rate of affected positions bounds a change to binary "
           "verification if all unaffected readings stay fixed, not a bound on F1.")
    if verify:assert NOTE.exists()
    if not NOTE.exists():
        t0=monotonic()
        assert repeated_words("AB cd ef gh ab cd ef gh")
        assert not repeated_words("AB cd ef gh ab cd ef ij")
        assert duplicate_tail("local report | first second third fourth fifth sixth | local report | fir")== (True,True)
        assert duplicate_tail("local report | first second third fourth fifth sixth | unrelated")== (False,False)
        rows=events()
        by=counts(rows)
        data_={"markers":rows,"counts":by,"summary":summary(by)}
        AUDIT.mkdir(parents=True,exist_ok=True)
        files={k:table(AUDIT/(k+".csv"),v)for k,v in data_.items()}
        publish(NOTE,dict(spec=spec,files=files,totals=dict(Counter(x["status"]for x in rows)),utc=utc(),
              seconds=monotonic()-t0,labels=False))
    v=read(NOTE)
    assert v["spec"]==spec
    for k,h in v["files"].items():assert sha(AUDIT/(k+".csv"))==h
    return v["totals"]


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("mode",choices=("audit","verify"))
    with locked_task("format"):
        print(verify_format(cli.parse_args().mode=="verify"))
