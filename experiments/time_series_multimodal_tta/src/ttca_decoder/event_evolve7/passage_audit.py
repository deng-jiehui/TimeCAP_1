"""Label-free audit on all prior 129 experience slots. A forecast revision is an independent textual witness."""
from news_rank import *
from early_base import index as old_ids
from clock_query import phrase_at,MARK as EARLIER_QUERIES
from newsroom import DISCUSSION,highlight
from change_vectors import intervals,INDEXED as OLD_VECTORS
from body_evidence import passages
from scores import correct_test

FOLDER=RUN/"passages"
AUDIT=FOLDER/"complete.json"


def show_old(d,query,ranges):
    key=d["uid"]
    if key in ranges:
        locations=ranges[key]
        vectors=np.stack([vec(d["body"][a:b])for a,b in locations])
    else:
        chunks=passages()[d["content"]]
        vectors=np.stack([vector_table()[h]for _,_,h in chunks])
        locations=[(a,b)for a,b,h in chunks]
    s=int(np.argmax(vectors@query))
    a,b=locations[s]
    return clean(d["body"][a:b])[:LIMIT_DISPLAY],s


def eligible(t,i):
    keys=[k for k in choices(t,i)if readable(finding(k))]
    return sorted(keys,key=lambda k:(-finding(k)["ts"],k))


def diagnostics():
    start=monotonic()
    if AUDIT.exists():
        v=read(AUDIT)
        assert sha(Path(__file__))==v["script"]
        for k,h in v["files"].items():assert sha(FOLDER/k)==h
        return v["summary"]
    checked("archive")
    ranges=intervals()
    rows=[]
    changes=[]
    for t in TASKS:
        z=clock(t)
        ref=vec(state_query(t))
        for i in old_ids(t,"learn"):
            q=phrase_at(t,"practice",i)
            keys=eligible(t,i)
            state_=dict(task=t,id=str(z["ids"][i]),available=len(keys),has_news=int(bool(keys)),agent_asked=int(bool(q)),
                   query=q,cut=int(z["times"][i]),records=0,long=0,changed=0,revision=0)
            explicit=vec(formatted(q)) if q else None
            automatic=vec(formatted(auto(t,z,i)))
            for k in keys:
                d=finding(k)
                assert valid(d,PLACES[t],z["times"][i],z["end"][i])
                fixed,f=show_old(d,ref,ranges)
                alternative,a=show_old(d,automatic,ranges)
                learned,l=show_old(d,explicit,ranges) if explicit is not None else ("",-1)
                state_["records"]+=1
                state_["long"]+=int(len(d["body"])>LIMIT_DISPLAY)
                state_["changed"]+=int(bool(q and l!=f))
                if d["source"]!=DISCUSSION:continue
                state_["revision"]+=1
                # The original newsfeed was published with a literal edit phrase before this study.
                # Do not use the hidden span to construct or rank a question.
                witness=highlight(d["body"])
                assert witness and witness[1] in d["headline"]
                words_=clean(witness[1]).casefold()
                row=dict(task=t,id=str(z["ids"][i]),uid=k,asked=int(bool(q)),published=d["ts"],cut=state_["cut"],
                     phrase=words_,static=f,automatic=a,agent=l,
                     static_visible=int(words_ in fixed.casefold()),auto_visible=int(words_ in alternative.casefold()),
                     agent_visible=int(words_ in learned.casefold()))
                changes.append(row)
            rows.append(state_)
    assert len(rows)==129 and len(set(o["id"]for o in rows))==129 and len(changes)==22
    assert len(set(x["uid"]for x in changes))==len(changes)
    counts={k:sum(m[k]for m in rows)for k in ("has_news","agent_asked","long","records","changed","revision")}
    counts["origins_changed"]=sum(bool(m["changed"])for m in rows)
    counts["news_no_query"]=sum(m["has_news"]and not m["agent_asked"] for m in rows)
    visibility={k:np.array([bool(x[k+"_visible"])for x in changes])for k in ("static","auto","agent")}
    summary=dict(positions=len(rows),**counts,visible={k:int(a.sum())for k,a in visibility.items()},
              agent_vs_static=correct_test(visibility["agent"],visibility["static"]))
    FOLDER.mkdir(exist_ok=True,parents=True)
    files={k:table(FOLDER/k,v)for k,v in [("queries.csv",rows),("phrases.csv",changes)]}
    publish(AUDIT,dict(summary=summary,script=sha(Path(__file__)),files=files,
              sources=[sha(OLD_VECTORS),sha(EARLIER_QUERIES)],utc=utc(),seconds=monotonic()-start,
              scope="Literal coverage of a previously marked edit span among 22 bulletins. Not a forecast metric."))
    return summary


if __name__=="__main__":print(diagnostics())
