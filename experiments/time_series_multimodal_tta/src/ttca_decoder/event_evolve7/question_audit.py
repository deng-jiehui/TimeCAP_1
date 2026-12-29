"""Check literal duplication and location of missing terms. No thresholds, target labels or inference."""
from news_reader import *
from archive_search import words
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

AUDITS=RUN/"source_coverage"


def tokens(x):
    return frozenset(w for w in words(str(x)) if w.isalpha()and w not in ENGLISH_STOP_WORDS)


def normalized(x):return " "+" ".join(words(x))+" "


@lru_cache(maxsize=8192)
def article_terms(key):
    article_=full(key)
    return tokens(article_["headline"]+" "+(article_["body"]if readable(article_)else article_["display"]))


def shown_words(t,key,slot):
    d=full(key)
    source=d["body"] if readable(d)else d["display"]
    a,b,piece=spans(key)[slot]
    assert source[a:b]==piece
    visible=passage(t,key,slot)[0]
    full_piece=clean(piece)
    assert full_piece.startswith(visible)
    # A window may end midway through 'federal', which would create a spurious match for 'fed'.
    after=(full_piece[len(visible):] or (source[b:] if piece and not piece[-1].isspace()else " "))[:1]
    if after.isalnum():visible=re.sub(r"[a-zA-Z0-9]+$","",visible)
    if a and source[a-1].isalnum()and piece and piece[0].isalnum():
        visible=re.sub(r"^[a-zA-Z0-9]+","",visible)
    return tokens(d["headline"]+" "+visible)


@lru_cache(maxsize=1280)
def eligible(t,s,i):
    keys=all_keys(t,s,i)
    assert all(full(k)["ts"]<=data(t,s)["times"][i]for k in keys)
    vocabulary=frozenset().union(*(article_terms(k)for k in keys))
    return vocabulary,set(keys),tokens(state(t,s,i)),[normalized(q) for q in data(t,s)["fields"]]


def assign(r):
    t,s,i=r["task"],r["stage"],r["i"]
    vocab,ids,prior,fields=eligible(t,s,i)
    key=r["uid"]
    topic=r["topic"]
    extension=tokens(topic)-prior
    # The prior is the text provided to the agent; the archived table of contents is not part of it.
    subject=normalized(topic)
    match=bool(topic and subject.strip() and any(subject in name for name in fields))
    present=extension&vocab
    selected=extension&article_terms(key) if key else set()
    visible=set()
    if key:
        assert key in ids
        visible=extension&shown_words(t,key,r["slot"])
    assert visible<=selected<=present<=extension
    if not key:category="not_retrieved"
    elif not extension:category="no_new_term"
    elif not present:category="archive_not_found"
    elif not selected:category="present_not_selected"
    elif not visible:category="outside_window"
    else:category="at_least_one_visible"
    return dict(task=t,id=r["id"],stage=s,i=i,policy=r["route"],status=r["status"],title=topic,
                source=r["source"],category=category,field_copy=int(match),evidence_count=len(ids),
                extension=len(extension),found=len(present),in_selected=len(selected),seen=len(visible),
                absent_terms=" ".join(sorted(extension-vocab)),missed_terms=" ".join(sorted(present-selected)),
                truncated_terms=" ".join(sorted(selected-visible)))


def analyse(s):
    destination=AUDITS/s
    index=destination/"complete.json"
    spec=dict(algorithm=sha(Path(__file__)),requests=sha(rawfile(s)),base=sha(MARK),library=sha(LIB),
              extra=sha(EXTRA_NOTE),stop_words=digest(sorted(ENGLISH_STOP_WORDS)))
    if not index.exists():
        t0=monotonic()
        stages=(COLD if s in EPOCHS else (BASIC,))
        rows=confirm(s)["rows"]
        selected=[r for r in rows if r["route"]in stages or
          (r["route"].startswith("impact_")and r["route"].rsplit("_",1)[1].isdigit())]
        results=[assign(r)for r in selected]
        out=[]
        for k in sorted({x["policy"]for x in results}):
            group=[x for x in results if x["policy"]==k]
            assert len(group)==len({x["id"]for x in group})==sum(len(phases(t,s))for t in TASKS)
            count=Counter(v["category"]for v in group)
            summary={c:count[c] for c in ("not_retrieved","no_new_term","archive_not_found",
                                          "present_not_selected","outside_window","at_least_one_visible")}
            assert sum(summary.values())==len(group)
            out.append(dict(phase=s,policy=k,total=len(group),exact_field_fragment=sum(x["field_copy"]for x in group),
              **summary,extra_words=sum(x["extension"]for x in group),available=sum(x["found"]for x in group),
              selected=sum(x["in_selected"]for x in group),displayed=sum(x["seen"]for x in group)))
        publish(index,dict(spec=spec,cases=table(destination/"questions.csv",results),
             report=table(destination/"summary.csv",out),utc=utc(),seconds=monotonic()-t0,
             note="Literal overlap of subject terms outside the prior. Synonyms, inflections, ambiguity and "
               "unverified statements prevent any semantic interpretation or utility claim."))
    m=read(index)
    assert m["spec"]==spec and sha(destination/"questions.csv")==m["cases"]
    assert sha(destination/"summary.csv")==m["report"]
    print((destination/"summary.csv").read_text())


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("phase",choices=PERIODS)
    analyse(cli.parse_args().phase)
