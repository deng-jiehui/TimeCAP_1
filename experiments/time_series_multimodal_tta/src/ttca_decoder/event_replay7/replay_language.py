"""Descriptive text audit. Normalization is never applied to an executed query or training pair."""
from replay_data import TASKS, PARTS, SEEDS, OUT, Counter, ArgumentParser, table, publish, utc, sha, Path, ready
from replay_writer import INIT, ALT, filename, rows
from replay_plan import MAIN, SHUFFLE
from replay_retrieve import choice_path
from replay_data import read
import re

DAYS=r'Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday'
MONTHS=r'January|February|March|April|May|June|July|August|September|October|November|December'
TOKEN=re.compile('[a-z0-9]+')
DIGITS=re.compile(r'\b(?:\d+|'+DAYS+'|'+MONTHS+r')\b',re.I)
CALENDAR=re.compile(r'\b(?:(?:'+MONTHS+r')(?:\s+\d{1,2}(?:st|nd|rd|th)?)?|'+DAYS+
                     r'|(?:19|20)\d{2}|\d{1,2}[-/]\d{1,2}(?:[-/]\d+)?)\b',re.I)
AUDIT=OUT/'language'


def simple(s,expression=CALENDAR):
    return ' '.join(TOKEN.findall(expression.sub(' ',s).lower()))


def audit(t,s,tag,group,seed):
    all_=[r for r in group if r['t']==t]
    a=[r for r in all_ if r['status']=='search']
    freq=Counter(simple(r['query'])for r in a)
    first,n=freq.most_common(1)[0] if freq else ('',0)
    return dict(task=t,part=s,writer=tag,seed=seed,assigned=len(all_),search=len(a),
             stop=sum(r['status']=='stop' for r in all_),invalid=sum(r['status']=='invalid' for r in all_),
             year_or_slash=sum(r['date']for r in a),calendar=sum(bool(CALENDAR.search(r['query']))for r in a),
             outside_words=sum(not 6<=r['words']<=16 for r in a),numbers=sum(bool(re.search(r'\d',r['query']))for r in a),
             distinct=len({r['query']for r in a}),without_dates=len(freq),
             without_numbers=len({simple(r['query'],DIGITS)for r in a}),most_common=first,uses=n)


def calculate(s,kind):
    tags=[INIT] if kind=='initial' else [INIT,ALT]
    records={tag:rows(s,tag)for tag in tags}
    spec={k:sha(filename(s,k)) for k in tags}
    out=[audit(t,s,k,g,'single') for t in TASKS for k,g in records.items()]
    if kind=='chosen':
        choice=read(choice_path(s))['rows']
        spec['assigned']=sha(choice_path(s))
        for k in (MAIN,SHUFFLE,'other'):
            for i,seed in enumerate(SEEDS):
                group=[records[r['choices'][k][i]][j] for j,r in enumerate(choice)]
                assert [r['id']for r in group]==[r['id']for r in choice]
                out.extend(audit(t,s,k,group,seed)for t in TASKS)
    info=dict(inputs=spec,code=sha(Path(__file__)))
    stem=AUDIT/(s+'_'+kind)
    file=stem.with_suffix('.csv')
    h=table(file,out)
    mark=stem.with_suffix('.json')
    if not ready(mark,info):
        publish(mark,dict(spec=info,sha=h,utc=utc()))
    assert read(mark)['sha']==h
    for tag in tags:
        sample=[r for r in out if r['writer']==tag]
        print(tag,{k:sum(r[k] for r in sample) for k in ('assigned','search','invalid','distinct','without_dates',
                   'without_numbers','year_or_slash','numbers','outside_words')})
    if kind!='initial':
        a,b=records[INIT],records[ALT]
        assert [r['id']for r in a]==[r['id']for r in b]
        print('two searches, different words after date normalization',sum(
               r['status']==v['status']=='search' and simple(r['query'])!=simple(v['query'])
               for r,v in zip(a,b,strict=True)))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('part',choices=PARTS)
    p.add_argument('kind',choices=('initial','both','chosen'))
    args=p.parse_args()
    calculate(args.part,args.kind)
