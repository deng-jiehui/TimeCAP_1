"""Second query variant with the same two generation calls. Scope is entirely pre-review."""
from ask_facts import *
import ask_facts as ask
from contextlib import contextmanager
from unittest.mock import patch
from datetime import date

REVISED=FACTS/"clocked"
MARK=REVISED/"complete.json"

# Purely diagnostic indicators. Neither classification nor catalogue availability depends on them.
ACTUAL=re.compile(r"\b(observed|observations?|measured|recorded|occur(?:red)?|realized|actual|"
                  r"reported|closing|closed|readings?|traded|confirmed|did)\b",re.I)
FUTURE=re.compile(r"\b(next|upcoming|future|tomorrow|forecast (?:window|period|horizon)|following)\b",re.I)
PROSPECTIVE=re.compile(r"\b(?:forecasts?|forecasted|projections?|scheduled|outlook|"
                       r"expected|probabilit\w*|predict\w*|announced|plans?|guidance)\b",re.I)
DAYCODE=re.compile(r"\b(\d{4}-\d\d-\d\d)\b")


def markers(q,cut):
    dates=DAYCODE.findall(q)
    tomorrow=any(day>stamp(cut)[:10] for day in dates)
    context=FUTURE.search(q)
    prospective=PROSPECTIVE.search(re.sub(r"forecast (?:window|period|horizon)","",q,flags=re.I))
    return dict(any_future=int(bool(tomorrow or context)),specific_iso=int(bool(dates)),
         possible_future_observation=int(bool((tomorrow or context) and ACTUAL.search(q) and not prospective)))


def dated_prompt(t,i,phase):
    z=view(t)
    prior=first(t,i,phase)
    order=search(t,i,prior)
    if not order:return ""
    first_header=label(doc(order[0]))
    return (context(t,z,i)+f'\nThe prediction interval ends {stamp(z["end"][i])}. '
       f'\nInitial proposal: {prior}\nFirst archive heading: {first_header}.'
       f'\nTopics currently catalogued: {keywords(t,i)}\n'
       "Rewrite the search for ONE specific fact that could challenge the current estimate. "
       "The archive ends NOW. Think of the release time separately from the period a release describes. "
       "A known measurement must end before now. A forecast revision may apply to the future, but it "
       "must be an outlook already issued. No future observations or unreported results exist here. "
       "Use a concrete quantity, announcement or change and its entity. Name a fact, not a source. "
       "Do not assume its sign. Avoid causal questions, clock times, dates or future tense. "
       "Output a single 6-16 word search phrase beginning with 'Latest published' or 'Latest observed', "
       "or use any other precise present or past time wording. No explanation. STOP if nothing is missing.")


standard=ask.binding


def signature():
    base=standard()
    base.update(clock_prompt=sha(Path(__file__)),trial="time_of_report",parent=sha(ask.CODE_DIR/"ask_facts.py"))
    return base


@contextmanager
def environment():
    ask.plans.cache_clear()
    try:
        with patch.multiple(ask,REQUEST=REVISED,SUMMARY_QUERY=MARK,prompt=dated_prompt,binding=signature):
            yield
    finally:ask.plans.cache_clear()


@lru_cache(maxsize=None)
def queries(t,phase):
    stored=read(REVISED/phase/(t+".json"))
    assert stored["binding"]==signature()
    output={r["i"]:r for r in stored["rows"]}
    assert list(output)==points(t,phase)
    for i,row in output.items():assert row["id"]==view(t)["ids"][i]
    return output


def phrase_at(t,phase,i):return queries(t,phase)[i]["query"]


def run(physical):
    REVISED.mkdir(parents=True,exist_ok=True)
    with environment(),(REVISED/"write.lock").open("a+") as f:
        flock(f,LOCK_EX|LOCK_NB)
        ask.generate(physical)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--physical",type=int,choices=(0,1),required=True)
    run(p.parse_args().physical)
