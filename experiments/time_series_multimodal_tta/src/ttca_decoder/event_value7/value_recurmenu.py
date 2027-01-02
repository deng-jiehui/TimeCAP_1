"""Keep earlier programs at the same column offsets and append new paired proposals."""
from value_recurask import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,SETUP,
    ArgumentParser,digest,lru_cache,Counter,defaultdict,ROOT,BANK,TRACES,EARLY,TRAIN,CLOSE,MODES,FRESH,
    tag,inbox,match,title,spans,ref,FIRST_ID,eligible,combine,prior,
    batches,subset_,possible,pay,amounts,accepted,MAXIMUM,RIDGE,TOL,ENOUGH,PRIMARY,PRIOR,COMP,
    REDACT,ALWAYS,starting,strict,mark,freeze,metadata,review_calibration,evaluate,reserve,result,pick,
    BOTH,NO_TOPIC,NO_WORD,NEITHER,FAKE_TOPIC,FAKE_WORD,FACTOR,LEVELS,TOP,PREMIUM,probe,seen,
    AUTO,QUERY,TARGET,FULL,WILD,DIRECTION,LEARNED,TYPES,estimate,all_receipts,read_all,value,weights,
    bids,reserve_force,unique_int,measurement,replay,qualify,updated,WILD_NONE,index_,optimize,cue,
    SPANS,EVERY,EVERYTHING,PLAIN,FIXED,SAME_CUE,POSITIVE,WRONG,FIRST,LEVEL_A,CONTROL,ADAPTED,
    STAT,SCHEME,PAID,SPEC,plan,learn,LESSONS,AUTHORED,ROOM,DIR,outputs,headings)
from value_issuelexicon import WORD_LIMIT
from value_data import OUT
from value_issueread import write_file
import value_recurask,value_issueread,value_issuemenu,value_issuemissing,value_issuelexicon

from itertools import combinations

METHOD='recurring'
STOCK=ROOM/'allocation'
MENU=STOCK/'programs.json'
INCLUSIVE='agent_plus_auto'
SLOTS=(*SCHEME,AUTO,TARGET,FULL,EVERY,EVERYTHING,WILD,WILD_NONE,PLAIN,INCLUSIVE)


def named(r):
    assert len(r['terms'])==len(r['sign'])
    return list(zip(r['terms'],r['sign']))


def menu(t):
    old=value_issuemenu.menus()[t]
    forms={index_(-1,r['a'],r['b'],r['topic'],named(r)):i for i,r in enumerate(old['form'])}
    assert len(forms)==len(old['form'])and None not in forms
    options={k:[]for k in SLOTS};paired={k:{}for k in ADAPTED};trace=[]
    heads={(r['slot'],r['arm']):r for r in headings()if r['t']==t}
    rows={(r['slot'],r['arm']):r for r in outputs()if r['t']==t}
    groups=learn()[t]['groups'].copy()
    k=len(SPEC[t]['classes'])
    for v in heads.values():
        if v['topic']:groups[v['topic']]=v['content']
    assert len(rows)==len(plan(t))*len(SCHEME)
    for name in (WILD,WILD_NONE,FULL,EVERYTHING):options[name]=old['options'][name].copy()
    options[PLAIN]=old['options'][BOTH].copy()
    def program(slot,a,b,topic,word):
        key=index_(slot,a,b,topic,word)
        return forms.setdefault(key,len(forms))if key else -1
    def add(label,slot,a,b,topic,word):
        j=program(slot,a,b,topic,word)
        options[label].append(j)
        trace.append(dict(label=label,slot=slot,topic=topic,size=len(word),q=j))
        return j
    for key,r in plan(t).items():
        i=int(key);a,b=r['a'],r['b']
        q=heads[i,STAT]['topic'];h=heads[i,PAID]['topic']
        # The statistical writer and 9B receive the same earlier publications for any chosen title.
        for name,heading in ((AUTO,q),(TARGET,h)):
            best=optimize(groups[heading],a,b,WORD_LIMIT)if heading else []
            add(name,i,a,b,heading,best)
        for label in SCHEME:
            item=rows[i,label];words_=named(item)
            j=add(label,i,a,b,item['topic'],words_)
            if label!=BOTH or j<0:continue
            c=rows[i,NO_WORD];p=rows[i,NO_TOPIC]
            assert c['topic']==item['topic']==h
            positive=[x for x in words_ if x[1]>0]
            actions={FIXED:(h,optimize(groups[h],a,b,len(words_))),
                 SAME_CUE:(q,words_),POSITIVE:(h,positive),WRONG:(h,[(w,-s)for w,s in words_]),
                 FIRST:(h,words_[:1]),LEVEL_A:(h,named(c)),CONTROL:(p['topic'],named(p))}
            for tag,(txt,u)in actions.items():paired[tag].setdefault(str(j),program(i,a,b,txt,u))
    for a,b in combinations(range(k),2):
        for txt,row in groups.items():
            for size in SPANS:
                w=optimize(row,a,b,size)
                v=add(EVERY,-1,a,b,txt,w)
    options[INCLUSIVE]=options[BOTH]+options[FULL]
    family=[]
    for a,b,h,kw in forms:
        family.append(dict(a=a,b=b,topic=h,terms=[v for v,s in kw],sign=[s for v,s in kw]))
    for label,x in options.items():options[label]=unique_int(x)
    assert set(options[FULL])<=set(options[EVERY])
    assert set(options[EVERYTHING])<=set(options[FULL])
    for d in paired.values():assert set(map(int,d))==set(options[BOTH])
    assert family[:len(old['form'])]==old['form']
    assert options[AUTO]==old['options'][AUTO]and old['end']==learn()[t]['through']
    return dict(form=family,options=options,paired=paired,inputs=trace,
          offset=len(old['form']),end=learn()[t]['through'])


def cfg():
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),slots=list(SLOTS),adapt=list(ADAPTED),
          lengths=list(SPANS),history=sha(TRACES),topic=sha(LESSONS),words=sha(AUTHORED),
          original=sha(value_issuemenu.MENU),modules=[sha(Path(m.__file__))for m in
                (value_issuelexicon,value_recurask,value_issuemenu)])


@lru_cache(1)
def menus():
    tic=monotonic()
    if not MENU.exists():
        assert not (OUT/'frozen.json').exists()
        pack={t:menu(t)for t in TASKS if t in eligible()}
        rows=[dict(task=t,**v)for t,item in pack.items()for v in item['inputs']]
        publish(MENU,dict(cfg=cfg(),tasks=pack,key=digest(pack),utc=utc(),seconds=monotonic()-tic,
              table=table(MENU.with_suffix('.csv'),rows)))
    m=read(MENU)
    assert m['cfg']==cfg()and m['key']==digest(m['tasks'])and m['table']==sha(MENU.with_suffix('.csv'))
    return m['tasks']


if __name__=='__main__':
    ArgumentParser().parse_args()
    for t,r in menus().items():print(utc(),t,len(r['form']),{k:len(v)for k,v in r['options'].items()})
