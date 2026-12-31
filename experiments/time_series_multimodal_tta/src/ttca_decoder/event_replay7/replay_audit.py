"""Audit the information available for each choice and separate new wording, documents and passages."""
from replay_data import (OUT,SEEDS,PARTS,TASKS,SEED,SETUP,HERE,Model,Counter,Path,sha,utc,publish,read,ready,check,
    ArgumentParser,each,data,np,table,monotonic,stamp,digest)
from replay_archive import signature,archive,attributes,file_at
from replay_plan import PLAN,INIT,ALT,MAIN,SHUFFLE,contract,AUTOMATIC,TARGET,earlier,key
from replay_writer import rows,filename,decode,prompt,spec
from replay_language import simple
from replay_retrieve import before,requests_path,choice_path,actions_path,RAW,queries,query_mark
from replay_read import evidence,ask,file,TEXT,TITLE
from replay_index import section,BOOK
from source_scope import scope,locations,allowed
from collections import defaultdict
import csv

CHECKS=OUT/'checks'


def recorded(part):
    contract()
    questions={}
    for tag in [INIT,ALT]:
        a=read(filename(part,tag))
        assert a['spec']==spec(part,tag,None,sha(filename(part,INIT)) if tag==ALT else None)
        buff=rows(part,tag)
        for j,((t,i),r) in enumerate(zip(each(part),buff,strict=True)):
            earlier_text=questions[INIT][j]['raw'] if tag==ALT else ''
            msg=prompt(t,part,i,earlier_text)
            assert r['id']==str(data(t,part)['ids'][i]) and r['cut']==int(data(t,part)['times'][i])
            assert r['key']==Model.key(msg,0) and decode(r['raw'])==(r['status'],r['query'])
        questions[tag]=buff
    return questions


def audit_archive():
    started=monotonic()
    contract()
    db=archive()
    output=[]
    seen=set()
    for u,d in db['docs'].items():
        assert d['uid']==u and signature(d['body'])==d['content']
        last=0
        for j,(a,b) in enumerate(d['ranges']):
            assert 0<=a<=last<b<=len(d['body']) and len(section(d,j))<=1500
            last=b
        assert last==len(d['body'])
    for s in PARTS:
        summary=defaultdict(Counter)
        for t,i in each(s):
            z=data(t,s)
            u=str(z['ids'][i])
            assert u not in seen
            seen.add(u)
            r=db['views'][u]
            assert (t,i,s)==(r['task'],r['i'],r['part'])
            assert (r['cut'],r['start'],r['end'])==attributes(t,s,i)
            assert r['cut']<=r['start']<r['end']
            unique=set()
            a=summary[t]
            a['origins']+=1
            a['earlier']+=int(r['cut']<r['start'])
            a['absent']+=int(not r['items'])
            for article in r['items']:
                d=db['docs'][article]
                assert 0<r['cut']-d['ts']<=file_at(d) and allowed(locations(t),scope(d))
                assert d['content'] not in unique
                unique.add(d['content'])
                a['admitted']+=1
                a['pieces']+=len(d['ranges'])
        for t,c in summary.items():
            output.append(dict(part=s,task=t,**{k:c[k]for k in
                 ('origins','absent','earlier','admitted','pieces')}))
    assert len(seen)==len(db['views'])==2341
    print('publications, windows and complete coverage checked',len(db['docs']),len(seen),flush=True)
    h=table(CHECKS/'archive.csv',output)
    return dict(records=len(seen),hash=h,summary={tag:sum(r[tag]for r in output) for tag in
            ('earlier','admitted','absent','pieces')})


def decisions(s):
    data_=read(choice_path(s))
    assert data_['spec']['requests']==before(s) and data_['spec']['plan']==sha(PLAN)
    assert data_['spec']['training']==sha(OUT/'weights/complete.json')
    for (t,i),r in zip(each(s),data_['rows'],strict=True):
        assert (r['t'],r['i'],r['cut'])==(t,i,int(data(t,s)['times'][i]))
        assert r['prefix']==key(earlier(t,s))
        for arm in (MAIN,SHUFFLE):
            assert len(r['advantage'][arm])==len(SEEDS)
            for b,m in enumerate(r['advantage'][arm]):
                expected=ALT if ((r['inputs'] and m<0) or
                        (not r['inputs'] and r['status']==['invalid','search'])) else INIT
                assert expected==r['choices'][arm][b]
    return data_['rows']


def examine(s):
    sources=recorded(s)
    groups=None if s=='fit' else decisions(s)
    lock=read(actions_path(s))
    assert lock['spec']['query']==before(s)
    assert lock['spec']['choice']==(sha(choice_path(s)) if groups is not None else None)
    rfile=read(requests_path(s))
    assert rfile['spec']['actions']==sha(actions_path(s)) and rfile['spec']['reader_index']==sha(BOOK)
    assert rfile['spec']['query_index']==sha(query_mark(s))
    answers=evidence(s)
    jobs,mapping=ask(s)
    assert answers['rows']==mapping and set(answers['raw'])==set(jobs)
    for h,pr in answers['raw'].items():
        assert len(pr)==jobs[h][1] and abs(sum(pr)-1)<1.e-10 and min(pr)>=0
    trace=[]
    stats=defaultdict(Counter)
    for j,((uid,args),entry,r,m) in enumerate(zip(queries(s),lock['rows'],rfile['rows'],mapping,strict=True)):
        assert uid==entry['id']==r['id']==m['id'] and digest(args)==digest(entry['requests'])
        if groups is not None:
            assert entry['choices']==groups[j]['choices']
        t=r['task']
        assert uid==data(t,s)['ids'][r['i']]
        first,other=(sources[tag][j] for tag in (INIT,ALT))
        assert first['cut']==other['cut']==r['cut']
        request_pair=first['status']==other['status']=='search'
        for tag,h in r['hits'].items():
            assert (h['status']=='search')==bool(h['article'])
            if h['article']:
                assert h['published']<r['cut']
                assert TEXT in m['keys'][tag]
                assert (TITLE in m['keys'][tag])==(s!='fit')
        for policy,route in {**{tag:[tag]for tag in RAW},**entry['choices']}.items():
            for b,g in enumerate(route):
                hit=r['hits'][g]
                cmp=r['hits'][AUTOMATIC]
                f=r['hits'][INIT]
                hit_id=hit['article']
                key_=m['keys'][g].get(TEXT)
                prob=None if not key_ else answers['raw'][key_]
                record=dict(task=t,id=uid,arm=policy,seed=SEEDS[b] if len(route)>1 else '',
                    request=g,valid=int(bool(hit_id)),alternate=int(g==ALT),
                    different_queries=int(request_pair and first['query']!=other['query']),
                    different_without_dates=int(request_pair and simple(first['query'])!=simple(other['query'])),
                    different_pair_document=int(bool(f['article'] and r['hits'][ALT]['article']) and
                                              f['article']!=r['hits'][ALT]['article']),
                    different_pair_passage=int(bool(f['article'] and r['hits'][ALT]['article']) and
                                              f['body']!=r['hits'][ALT]['body']),
                    changed_initial_document=int(bool(f['article'] and hit_id) and f['article']!=hit_id),
                    changed_initial_passage=int(bool(f['article'] and hit_id) and f['body']!=hit['body']),
                    changed_auto_document=int(bool(cmp['article'] and hit_id) and cmp['article']!=hit_id),
                    changed_auto_passage=int(bool(cmp['article'] and hit_id) and cmp['body']!=hit['body']),
                    weak=int(prob is not None and np.argmax(prob)==len(prob)-1),
                    evidence_mass=0.0 if prob is None else sum(prob[:-1]))
                trace.append(record)
                for cohort in (t,'all'):
                    stats[cohort,policy].update({k:v for k,v in record.items()
                                            if k not in ('task','id','seed','arm','request')})
                    stats[cohort,policy]['assignments']+=1
    rows_=[dict(task=t,arm=g,**v)for (t,g),v in stats.items()]
    for r in rows_:
        if r['task']=='all' and r['arm'] in (MAIN,INIT,ALT):
            print(s,r,flush=True)
    return {'trace':table(CHECKS/(s+'_trace.csv'),trace),'summary':table(CHECKS/(s+'_summary.csv'),rows_),
            'incoming':sha(file(s)),'unique':len(jobs)}


def audit(s):
    sig=dict(plan=sha(PLAN),stage=s,program=sha(Path(__file__)))
    mark=CHECKS/(s+'.json')
    start=monotonic()
    details=audit_archive() if s=='archive' else examine(s)
    if not ready(mark,sig):
        publish(mark,dict(spec=sig,summary=details,utc=utc(),seconds=monotonic()-start))
    assert read(mark)['summary']==details
    print(details,flush=True)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('stage',choices=('archive',*PARTS))
    a=cli.parse_args()
    audit(a.stage)
