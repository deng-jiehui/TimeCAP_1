"""Test material-preserving resolution on the existing requests and observations. No new language inference."""
from value_boundaryround import (np,ArgumentParser,Path,Counter,sha,read,digest,publish,table,utc,
    lru_cache,monotonic,SEED,SEEDS,TASKS,CLOSE,PHASES,FITSTAGES,disclosed,history_costs,opportunity,
    current,registry,FIRST,WORDS,FACTUAL,MAIN,ACCEPT,IDLE,READY,THIRD,third,amounts,receipt3,book,
    metadata,ANCHOR,ASK,MATCH,AUTO,reader,pairs,evaluate)
from value_boundaryfields import DEPENDS,tokens,POINTS,VERTICAL
from value_boundaryask import HIDDEN,BACKWARD,STEPS
from value_trials import mark,pick,result,absent,freeze,review_calibration
import value_boundaryround as prev
import value_boundaryreader,value_boundaryfields,re

TRIAL='contractcheck'
ARCHIVE=THIRD/'contracts'
BOUND='bound'
COST='same_dates'
BEFORE='same_question'
AUTOMATIC='automatic'
METADATA='header'
LOOSE='unbound'
SECOND='no_appeal'
DELAYED='late'
ALTERNATIVE='counter_late'
BACKDROP='strict'
EXTRA='event'
REGULAR='routine'
ARTICLES={'a','an','of','at','the'}
PRODUCTS={'gfs','nam','hrrr','mos','lamp'}
FIELDS={'interquartile','change','lower','upper','put','call'}
CAPTURED=(FACTUAL,HIDDEN,BACKWARD)
SPECIFIC=FIELDS|DEPENDS|{'width','range','inches','rain','showers','ice','snow','freezing','sprinkles'}
COMPARISONS=(COST,AUTOMATIC,BACKDROP,REGULAR,EXTRA,BEFORE,LOOSE,HIDDEN,BACKWARD,METADATA,SECOND)


def subjects(phrase):
    return tuple(t for t in re.findall(r'\+/-|\+|-|\d+(?:\.\d+)?%?|[a-z]+',phrase.lower().replace('±','+/-'))
            if t not in ARTICLES)


def material(query,field):
    topic=field['topic']
    if subjects(query)==subjects(topic):return 'canonical'
    q=tokens(query);f=tokens(topic)
    if field['kind']==VERTICAL:
        # Missing strike, side or statistic cannot be repaired by the closest-looking result.
        def strikes(x):return re.findall(r'(?:\+/-|[+-])?\d+(?:\.\d+)?%',x.replace('±','+/-'))
        if not strikes(topic)or strikes(query)!=strikes(topic):return 'strike'
        symbol=field['instrument'].split()[0].casefold()
        if not {symbol,'spread'}.issubset(q)or not q&FIELDS:return 'unspecified'
    if field['kind']==POINTS:
        if q&PRODUCTS:return 'product'
        if not q.intersection(SPECIFIC):return 'unspecified'
        if 'hourly'in q or re.search(r'\b1\s*h(?:our)?s?\b',query,re.I):return 'resolution'
        if 'airport'in q:
            location=tokens(field['instrument'].split('-')[0])
            if 'airport'not in location or not location.issubset(q):return 'site'
    if not (q&SPECIFIC).issubset(f):return 'field'
    return ''


def compliant(row,rules):
    if row['status']!=READY:return dict(row,binding='absent',yes=False)
    assert 0<=row['term']<len(rules)
    why=material(row['query'],rules[row['term']])
    if why=='canonical':return dict(row,binding=why,yes=True)
    return dict(row,binding=why or row['reason'],yes=row['yes']and not why)


def bind(item,typed,rules):
    topic=compliant(item,rules)
    written=compliant(typed,rules)
    if topic['yes']:
        if written['yes']and topic['term']==written['term']:return topic,written
        return topic,dict(topic,binding='kept_'+topic['binding'])
    if written['yes']and material(item['query'],rules[written['term']])in ('','canonical'):
        # Never replace a missing concept with a different yes vote for more generic wording.
        if written['term']==topic['term']:return topic,written
    return topic,topic


def groups():
    return [','.join([BOUND,*COMPARISONS]),','.join([DELAYED,ALTERNATIVE,BACKDROP]),COST+','+AUTOMATIC]


def allocate(t,s):
    z=current(t,s);h=disclosed(t,s)
    prices=history_costs(h,z['p'].mean(0))['score']if h else np.empty((len(z['ids']),0))
    plans=third(s)[t];rules=registry()[t]
    requests={k:np.full(len(z['ids']),-1,int)for k in (*CAPTURED,BEFORE)}
    earlier,scale,_=prev.orders(t,s)
    logs=[]
    for pos,v in plans.items():
        i=int(pos)
        for a in CAPTURED:
            x,y=bind(v[a],v[a+WORDS],rules)
            def pay(q):return q['term']if q['yes']and prices[i,q['term']]>0. else -1
            j=pay(y);requests[a][i]=j
            if a==FACTUAL:requests[BEFORE][i]=pay(x)
            logs.append(dict(task=t,index=i,arm=a,original=v[a]['term'],rewritten=v[a+WORDS]['term'],
               decision=y['binding'],approved=y['yes'],field=y['term'],paid=j,previous=earlier[ASK][i],
               automatic=earlier[AUTO][i],same=bool(j>=0 and j==earlier[AUTO][i])))
    requests[BOUND]=requests.pop(FACTUAL)
    requested=requests[BOUND]>=0
    requests[COST]=np.where(requested,earlier[AUTO],-1)
    np.testing.assert_array_equal(requested,requests[COST]>=0)
    return requests,scale,logs


def docket(s):return ARCHIVE/s/'queries.json'


def prop(s):
    return dict(source=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),predecessor=sha(prev.docket(s)),
         offered=sha(receipt3(s)),groups=groups(),clock=metadata(s),past=[sha(book(k))for k in FITSTAGES],
         modules=[sha(Path(m.__file__))for m in (prev,value_boundaryreader,value_boundaryfields)])


def schedule(s):
    f=docket(s);tic=monotonic();cfg=prop(s)
    if f.exists():checked(s);return
    rows=[];values={}
    for t in TASKS:
        keys,scale,history=allocate(t,s)
        values[t]=dict(indices={k:v.tolist()for k,v in keys.items()},scale=scale.tolist())
        rows+=history
        print(t,int((keys[BOUND]>=0).sum()),int((keys[BOUND]!=keys[COST]).sum()),flush=True)
    publish(f,dict(spec=cfg,plan=values,hash=digest(values),table=table(f.with_suffix('.csv'),rows),
            utc=utc(),seconds=monotonic()-tic))


@lru_cache(2)
def checked(s):
    f=docket(s);m=read(f)
    assert m['spec']==prop(s)and m['hash']==digest(m['plan'])and m['table']==sha(f.with_suffix('.csv'))
    return m['plan']


def forecast(t,s):
    v=checked(s)[t];scale=np.asarray(v['scale']).reshape(-1,2)
    choices={k:np.asarray(q,int)for k,q in v['indices'].items()}
    z=current(t,s);old=result(prev.TRIAL,t,s)
    np.testing.assert_array_equal(old['ids'],z['ids'])
    out={k:pick(old,j)for k,j in [(REGULAR,REGULAR),(BACKDROP,BACKDROP),(EXTRA,EXTRA),
        (AUTOMATIC,ANCHOR+AUTO),(LOOSE,ANCHOR+ASK),(SECOND,ANCHOR+prev.UNCHANGED)]}
    def lookup(keys,lag,view):return reader.get(t,s,keys,choices,lag,view)
    main=lookup(list(choices),0,reader.INDEPENDENT)
    for k,q in choices.items():out[k]=reader.apply(z,q,main[k],scale)
    m=lookup([BOUND],0,reader.TITLE)[BOUND]
    for x,y in zip(m[:2],main[BOUND][:2]):np.testing.assert_array_equal(x,y)
    out[METADATA]=reader.apply(z,choices[BOUND],m,scale)
    late=lookup([BOUND,COST],reader.SHIFT,reader.INDEPENDENT)
    for k,j in ((DELAYED,BOUND),(ALTERNATIVE,COST)):out[k]=reader.apply(z,choices[j],late[j],scale)
    for x,y in ((BOUND,COST),(DELAYED,ALTERNATIVE)):
        np.testing.assert_array_equal(out[x]['asked'],out[y]['asked'])
        same=out[x]['request'][0]==out[y]['request'][0]
        np.testing.assert_array_equal(out[x]['p'][:,same],out[y]['p'][:,same])
    return out


def run(s):
    schedule(s)
    freeze(TRIAL,s,dict(spec=prop(s),old=sha(mark(prev.TRIAL,s)),orders=sha(docket(s))),forecast,False)
    if s==CLOSE:
        review_calibration(TRIAL)
        evaluate(TRIAL,'mechanism',groups())


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('phase',choices=PHASES)
    run(p.parse_args().phase)
