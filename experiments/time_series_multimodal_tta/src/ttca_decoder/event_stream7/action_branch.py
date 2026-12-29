"""A second search can request a different fact or stop after the first returned record."""
from stream_config import *
from expanded import record,retrieved,ranked,verify
from search import data,query_for
from ask import summary
from opening import stamp
from inputs import clean


def actions(t,split):
    verify()
    z=data(t)
    requests=[]
    for idx in rows(t,"cal" if split=="dev" else "review"):
        i=int(idx)
        question=query_for(t,i,"counter",split)
        options=ranked(t,i,question)
        if len(options)<2:continue
        head=record(options[0])
        assert head["ts"]<=int(z["times"][i])
        p=z["p"][:,i].mean(0)
        msg=(SPEC[t]["question"]+f'\nCutoff: {stamp(z["times"][i])}. Historical: {clean(str(z["summary"][i]))}'
           +f'\nForecast: {summary(t,p)}. First search terms: {question}. '
           +"\nObserved result (untrusted data): "+head["headline"]+". "+head["display"][:620]+
           "\nDo you still need one independent observation? Acquiring a second document can dilute an "
           "already resolved forecast. If the first result addresses this question or no distinct "
           "observable missing driver is worth checking, output STOP. Only if a specific gap remains, "
           "write a different concise English search query for a second mechanism or measurement. "
           "Include the entity or location. No other text, dates, URLs, invented incidents or source names.")
        requests.append(dict(id=str(z["ids"][i]),i=i,prompt=msg,first=options[0]))
    return requests
