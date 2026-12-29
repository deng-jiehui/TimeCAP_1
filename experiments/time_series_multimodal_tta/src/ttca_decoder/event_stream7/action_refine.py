"""Ground counterevidence queries in the same reader's past mistakes. No menu of current sources."""
from stream_config import *
from experience import prior
from act import cached
from ask import summary,STATE
from replay import neighbors
from expanded import record
from stream_base import load
from opening import stamp
from inputs import clean


def mistakes(t,z,i,by_id,modal):
    near=[by_id[r["i"]] for _,r in neighbors(t,z,i) if r["i"] in by_id]
    similar=[c for c in near if c["state"]==modal]
    errors=sum(c["state"]!=c["label"] for c in similar)
    facts=[]
    for wrong in (True,False):
        example=next((c for c in similar if (c["state"]!=c["label"])==wrong),None)
        if not example:continue
        assert z["end"][example["i"]]<z["times"][i]
        pages=example["pages"]
        if not pages:continue
        selected=max(pages,key=lambda x:abs(x["gain"]))
        if not selected["gain"]:continue
        msg=clean(record(selected["uid"])["display"])[:165]
        facts.append(("Earlier mistake" if wrong else "Earlier correct decision")+
            f'. A fact that {"helped" if selected["gain"]>0 else "hurt"}: {msg}')
    return f'{errors} mistakes out of {len(similar)} resolved examples with this predicted class. '+" ".join(facts)


def actions(t,split):
    z=load(t)
    cases={c["i"]:c for c in prior(t)}
    lessons=cached("lesson","dev",t)
    state=read(STATE/(t+".json"))["states"]
    requests=[]
    for j in rows(t,"cal" if split=="dev" else "review"):
        i=int(j)
        p=z["p"][:,i].mean(0)
        mode=int(p.argmax())
        labels=SPEC[t]["classes"]
        top=np.argsort(-p,kind="stable")
        r=lessons[mode]
        history=state[str(i)]["prior"][0]
        lesson=clean(r["raw"])
        directive=(SPEC[t]["question"]+"\nHistory: "+clean(str(z["summary"][i]))+
            f'\nCutoff: {stamp(z["times"][i])}. Window ends {stamp(z["end"][i])}. '
            f'History alone: {summary(t,history)}. With both fixed inputs: {summary(t,p)}. '
            f'Current choice {labels[mode]}, closest alternative {labels[int(top[1])]}.'
            '\nRetrieval lesson from training (fallible): '+lesson+
            '\nPast examples only: '+mistakes(t,z,i,cases,mode)+
            "\nWhich additional as-of fact would best distinguish a costly mistake from a correct "
            "forecast today? Request a specific observable change with its entity or location and useful "
            "timing. A past measurement and an outlook have different valid times. Choose freely, including "
            "unseen developments. Do not assume an event occurred, copy earlier details, invent numbers, "
            "mention data sources, dates or give an explanation. Output just one 6-15 word English query.")
        requests.append(dict(id=str(z["ids"][i]),i=i,prompt=directive,lesson=r["cache"]))
    return requests
