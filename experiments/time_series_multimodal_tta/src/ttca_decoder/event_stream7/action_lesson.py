"""A generative agent summarizes recurring retrieval failures from released training cases."""
from stream_config import *
from experience import prior
from expanded import record,ranked
from inputs import clean
from stream_base import load
from collections import defaultdict
from ask import summary


def actions(t,split):
    assert split=="dev"
    z=load(t)
    cases=prior(t)
    first=rows(t,"cal")[0]
    labels=SPEC[t]["classes"]
    output=[]
    for j,label in enumerate(labels):
        same=[c for c in cases if c["state"]==j]
        train=same or cases
        grouped=defaultdict(list)
        for c in train:
            i=c["i"]
            assert z["end"][i]<z["times"][first]
            chosen=ranked(t,i,c["query"])[:1]
            for page in c["pages"]:
                d=record(page["uid"])
                grouped[d["source"]].append((page["gain"],page["uid"] in chosen,c,d))
        facts=[]
        for key,group in sorted(grouped.items(),key=lambda a:-len(a[1])):
            gain=[x[0] for x in group]
            g,hit,c,d=max(group,key=lambda a:abs(a[0]))
            if g==0:continue
            facts.append((f'{key}, {len(gain)} trials, improved {sum(v>0 for v in gain)}, '
               f'mean reduction in probability loss {np.mean(gain):+.4f}. Example '
               f'{"found" if hit else "missed"} on a past search: {clean(d["headline"])[:96]}. '
               f'Outcome {labels[c["label"]]}, loss change {g:+.3f} (positive is useful).'))
        prompt=(SPEC[t]["question"]+f'\nEstimate now favors {label}. Earlier training cases '
            f'({len(train)} {"similar" if same else "pooled"}). Extra facts were replayed against '
            'the unchanged estimate. Small samples may be noisy.\n'+"\n".join(facts[:6])+
            "\nWrite one practical retrieval lesson. What observable change might distinguish a mistake "
            "from the usual outcome? Under what condition could that fact be misleading? Use concepts, not "
            "publisher or product names, dates, performance numbers or past outcomes. No claim about today's "
            "actual events. One short general sentence.")
        output.append(dict(id=t+"-lesson-"+str(j),i=j,prompt=prompt,n=len(train)))
    return output
