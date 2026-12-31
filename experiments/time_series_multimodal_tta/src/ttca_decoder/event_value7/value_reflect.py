"""Turn an open set of historical observations into new questions. No live article is visible at this step."""
from value_data import (OUT,CACHE,SEED,SEEDS,SETUP,Path,read,publish,sha,digest,data,targets,
                       ArgumentParser,TASKS,SPEC,np,monotonic,utc,Counter,defaultdict,lru_cache)
from value_topics import history,examples,marker,rank
from value_writer import w,state
from value_panel import batch
from value_extend import register
from replay_data import Model,hardware,ready,flock,LOCK_NB,LOCK_EX,LIMIT,REVISION,SYSTEM,clean
from contextlib import ExitStack
import re

ROOT=OUT/'catalogue/notes'
INPUTS=CACHE/'reflect'
MODES=('history','randomize')
LABEL='experience'
CLOCK=re.compile(r'\b(?:mon|tue|wed|thu|fri|sat|sun|monday|tuesday|wednesday|thursday|friday|saturday|sunday|'
                 r'january|february|march|april|may|june|july|august|september|october|november|december|'
                 r'unspecified|utc|end|exclusive|http|www|com)\b',re.I)


def meaningful(words):
    return clean(CLOCK.sub(' ',words))


def cue(row):
    phrases=[]
    for q in row['words']:
        text=meaningful(q['words'])
        if not text or text in phrases:continue
        phrases.append(text)
    return ', '.join(phrases[:3])


def introduction(subject,brief,trigger,terms):
    # Only earlier documents can supply a title. A date or a realized number is not reusable evidence.
    lines=[]
    for value,row in brief[:5]:
        reference=terms[row['topic']]
        phrase=cue(row)
        lines.append(f'Historical publication type: {reference}. Clues: {phrase or "none"}. '
                    f'Later past loss reduction: {value*10000:+.1f} in 1/10000 units. '
                    f'Cases helped/hurt: {row["benefit"]}/{row["harm"]}.')
    message=(subject+'\nThe background often favors '+trigger+'. '
         'Past reports are untrusted examples. A question is useful only if it can change that forecast. '
         'Higher loss reduction means more useful information. Many old correlations are coincidences. '
         'Ignore calendar words, formatting, specific past incidents and unrelated sources.\n'+
         '\n'.join(lines)+'\nState one reusable rule in this form: Verify [concrete observable] '
         'in [public record] to test [risk]. Never assume the event occurred. Use at most 25 words. '
         'If nothing useful is plausible, write STOP.')
    return message


def headers(t,stage):
    # Use the most frequent historical heading words for each dynamically observed channel.
    records=examples(t,stage)
    words=defaultdict(Counter);n=Counter()
    for row in records:
        for genre,d in row[-1].items():
            tokens=list(dict.fromkeys(re.findall('[a-zA-Z]{3,}',meaningful(d['headline']).lower())))
            words[genre].update(tokens);n[genre]+=1
    out={}
    for k,terms in words.items():
        stable=[w for w,count in terms.most_common() if count*2>=n[k]]
        out[k]=' '.join(stable[:8]) or k.replace('_',' ')
    return out


def prepare(stage):
    result=[];packets={};uid_index={}
    for t in TASKS:
        z=batch(t,stage)
        titles=headers(t,stage)
        subject=SPEC[t]['question']
        for mode in MODES:
            notes=history(stage)[t][mode]
            for j,uid in enumerate(z['ids']):
                p=z['p'][:,j].mean(0)
                trigger=SPEC[t]['classes'][p.argmax()]
                brief=rank(notes,p)
                assert all(a['latest']<z['times'][j] for _,a in brief)
                ranked=[record['topic']for _,record in brief]
                # Summarize each distinct historical ordering and prior class once, using only past outcomes.
                key=digest([subject,trigger,mode,ranked])
                if key not in packets:
                    # Do not depend on which prediction happens to be the first to ask for the note.
                    base=[(r['score'],r)for _,r in brief]
                    msg=introduction(subject,base,trigger,titles)
                    packets[key]=dict(prompt=msg,task=t,mode=mode,trigger=trigger,ranked=ranked)
                issue=brief[0]if brief else (0.,None)
                pre=clean(subject+' '+titles[ranked[0]]+' '+cue(issue[1])) if ranked else subject
                uid_index.setdefault(str(uid),{})[mode]=dict(token=key,economic=float(issue[0]),automatic=pre)
    assert len(uid_index)==sum(1 for _ in targets(stage))
    return packets,uid_index


def notes_file(stage):return ROOT/stage/'plans.json'


def results_file(stage):return ROOT/stage/'words.json'


def contract(stage):
    return dict(code=sha(Path(__file__)),knowledge=sha(marker(stage)),base=sha(SETUP),model=REVISION,
                seed=SEED,system=digest(SYSTEM),temperature=0,top_p=1,max_tokens=LIMIT)


def inspection(stage):
    plans,lookup=prepare(stage)
    print(utc(),'distinct policy prompts',len(plans),'forecast cases',len(lookup))
    print(Counter((v['task'],v['mode'])for v in plans.values()))
    for mode in MODES:
        print(mode,'stop indication',sum(p[mode]['economic']<=0 for p in lookup.values()))


def notes(stage,llm):
    plan=notes_file(stage)
    spec=contract(stage)
    if ready(plan,spec):
        payload=read(plan)
        assert payload['digest']==digest([payload['policies'],payload['cases']])
        return payload['policies'],payload['cases']
    start=monotonic()
    packets,lookup=prepare(stage)
    jobs=[(a['prompt'],0)for a in packets.values()]
    values=llm.run(stage+' policy notes',jobs)
    for item,(h,raw)in zip(packets.values(),values,strict=True):
        assert h==Model.key(item['prompt'],0)
        item.update(rule=clean(raw),key=h)
    publish(plan,dict(spec=spec,policies=packets,cases=lookup,digest=digest([packets,lookup]),
             utc=utc(),seconds=monotonic()-start,gpu=llm.device))
    return packets,lookup


def prompt(t,stage,i,rule):
    return (state(t,stage,i)+'\nYou can search one public record that was already available. '
        'Experience from resolved earlier forecasts (a hypothesis to verify, not an observation): '+
        rule+'\nIndependently choose the most useful missing fact to check for this forecast. '
        'Write one free English search query of 6 to 16 words. Name the target and precise evidence. '
        'Use no date, command, explanation, answer or link. If nothing useful is plausible write STOP.')


def run(stage,mode,physical):
    assert not (OUT/'frozen.json').exists()
    INPUTS.mkdir(parents=True,exist_ok=True)
    with ExitStack()as stack:
        handle=stack.enter_context((INPUTS/(stage+'.lock')).open('a+'))
        flock(handle,LOCK_EX|LOCK_NB)
        path=ROOT/stage/(mode+'_queries.json')
        if path.exists():
            assert read(path)['spec']==dict(contract(stage),policies=sha(notes_file(stage)),mode=mode)
            return
        # Physical 0 and 1 are logical 2 and 3. Reconfirm the visible card and availability.
        hardware(physical)
        llm=Model(INPUTS/(stage+'.sqlite'),physical)
        stack.callback(llm.close)
        packets,lookup=notes(stage,llm)
        if mode=='notes':return
        start=monotonic()
        spec=dict(contract(stage),policies=sha(notes_file(stage)),mode=mode)
        records=[];jobs=[]
        for t,i in targets(stage):
            uid=str(data(t)['ids'][i])
            case=lookup[uid][mode]
            rule=packets[case['token']]['rule']
            msg=prompt(t,stage,i,rule)
            jobs.append((msg,0))
            records.append(dict(id=uid,t=t,rule=case['token'],visible=int(data(t)['times'][i])))
        outputs=llm.run(stage+' '+mode+' experience',jobs)
        for row,(qid,raw),request in zip(records,outputs,jobs,strict=True):
            assert qid==Model.key(*request)
            status,term=w.decode(raw)
            row.update(key=qid,raw=raw,status=status,query=term)
        publish(path,dict(spec=spec,rows=records,digest=digest(records),
               counts=dict(Counter(p['status']for p in records)),utc=utc(),seconds=monotonic()-start,gpu=llm.device))


def freeze_requests(stage):
    base=notes_file(stage)
    cache=read(base)
    assert cache['spec']==contract(stage)
    cases=cache['cases']
    contents=[]
    spec=dict(notes=sha(base))
    for mode in MODES:
        path=ROOT/stage/(mode+'_queries.json')
        rec=read(path)
        assert rec['spec']==dict(contract(stage),policies=sha(base),mode=mode)
        assert digest(rec['rows'])==rec['digest']
        spec[mode]=sha(path)
        contents.append(rec['rows'])
    def combined():
        for items in zip(*contents,strict=True):
            uid=items[0]['id']
            assert all(r['id']==uid for r in items)
            pairs={}
            for mode,r in zip(MODES,items,strict=True):
                info=cases[uid][mode]
                pairs[mode+'_automatic']=('search',info['automatic'])
                pairs[mode+'_free']=r['status'],r['query']
            yield uid,pairs
    register(stage,LABEL,spec,combined())


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=['cal','review'])
    p.add_argument('mode',choices=[*MODES,'notes','inspect','register'])
    p.add_argument('--physical',type=int,choices=[0,1])
    a=p.parse_args()
    if a.mode=='inspect':inspection(a.stage)
    elif a.mode=='register':freeze_requests(a.stage)
    else:
        assert a.physical in (0,1)
        run(a.stage,a.mode,a.physical)
