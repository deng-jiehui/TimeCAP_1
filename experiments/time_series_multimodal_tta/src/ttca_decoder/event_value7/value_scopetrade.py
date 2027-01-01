"""Choose one test of the leading forecast, learn separately whether to buy and whether to act."""
from value_scoperead import (OUT,SEED,SEEDS,DAY,Path,TASKS,CACHE,SETUP,SPEC,read,utc,sha,digest,publish,
       table,np,lru_cache,Counter,defaultdict,monotonic,ArgumentParser,save_npz,data,stats,vote,training,
       signature,history,limit,controls,state,posterior,previous,ROOT,PRIVATE,LABEL,H,WIDTH,marker,
       normalized,open_archive,closing,re,frequency,CONTRACT,current,fixed,eligible,details,
       INDEX,PATTERN,BLIND,FRESHNESS,visible,elapsed,evidence,HOME,DEST,TREATMENTS,EVENTS,K,MAX_WORDS,
       LOOP,cases,pair,parse,write,request,w,REVISION,SYSTEM,LIMIT,verify,TYPED,ROOT_,LEX,NOTE,MIX,
       DUTY,LITERAL,menu,local,VIEWS,COUNT,BITS,COLUMNS,marker_,material,TIGHT,UNRESTRICTED,RANGE,
       encoding,select,lift,BOUND,reach,MIN,EPS,pair_delta,delivery,strict,freeze,absent,
       review_calibration,pick,result,snapshot,split_credit,outcomes,KEYS,periods,
       ROOM,ALPHA,STYLES,PRIMARY,DEPLOY,load,receipts,mark as reports)
from value_literalpolicy import bid,plan,vetoes
import value_scoperead,value_literalpolicy

PATH=ROOT_/'finances'
FORMS=('surprise','ordinary','unrestricted','concept','net','joint','unedited')
TRIAL='scope'
ACTIVE=('past',)


def settle(t,s,name,q):
    z,d=load(t,q,name)
    valid=z['end']<limit(t,s)
    assert np.any(valid)and max(z['end'][valid])<limit(t,s)
    y=training(t)[z['ix'][valid]]
    allowed=d['eligible']&d['allowed'][:,None];opens=allowed[valid].sum(0)
    a=d['first'][:,None];b=d['second'][:,None];k=z['p'].shape[-1]
    rows=[]
    for kind in FORMS:
        field=d['values'][STYLES.index(kind)]
        ids,bits,_=receipts(d,kind)
        has=(ids>0)&allowed
        delta=pair_delta(a,b,k,np.where(allowed,field,0.))
        values=outcomes(z,y,delta,has,valid)
        credit,g=split_credit(z,y,delta,valid,bits)
        np.testing.assert_allclose(values[:,KEYS.index('g')],credit.sum(1),atol=1.e-10)
        for j,(opt,x)in enumerate(zip(d['menu'],values,strict=True)):
            rows.append(dict(task=t,earlier=q,j=j,method=opt['method'],purpose=opt['goal'],
                 a=opt['first'],b=opt['second'],price=kind,available=int(opens[j]),count=len(y),
                 **dict(zip(KEYS,map(float,x),strict=True)),
                 **{'term'+str(i):float(v)for i,v in enumerate(credit[j])}))
    return rows


def file(name,s):return PATH/name/(s+'.json')


def cfg(name,s):
    return dict(code=sha(Path(__file__)),stage=s,corpus=name,models=list(FORMS),earlier=sorted(eligible()),
        transactions=[sha(reports(name,q))for q in periods(s)],seeds=list(SEEDS),seed=SEED,
        helpers=[sha(Path(m.__file__))for m in (value_scoperead,value_literalpolicy)])


def train(name,s):
    f=file(name,s);tic=monotonic();params=cfg(name,s)
    if f.is_file():read_accounts(name,s);return
    assert not (OUT/'frozen.json').is_file()
    table_={};all_=[]
    for t in TASKS:
        group=[]
        if t in eligible():
            for q in periods(s):group+=settle(t,s,name,q)
        table_[t]=group;all_+=group
    publish(f,dict(cfg=params,tasks=table_,digest=digest(table_),table=table(f.with_suffix('.csv'),all_),
         seconds=monotonic()-tic,utc=utc()))


@lru_cache(24)
def read_accounts(name,s):
    f=file(name,s);r=read(f)
    assert r['cfg']==cfg(name,s)and r['digest']==digest(r['tasks'])and r['table']==sha(f.with_suffix('.csv'))
    return r['tasks']


@lru_cache(128)
def account(t,s,name,mode):
    z,d=load(t,s,name);m=len(d['menu']);lines=read_accounts(name,s)[t]
    x={k:np.zeros(m)for k in (*KEYS,'available','repeat','count')}
    x['words']=np.zeros((m,K));x['repeat'][:]=1.
    for r in lines:
        if r['price']!=mode:continue
        j=r['j'];item=d['menu'][j]
        assert item['method']==r['method']and item['goal']==r['purpose']
        for k in (*KEYS,'available','count'):x[k][j]+=r[k]if k!='f'else r[k]*r['count']
        x['words'][j]+=np.array([r['term'+str(i)]for i in range(K)])
        x['repeat'][j]*=r['g']>EPS
    x['f']/=x['count'].clip(min=1)
    return x


def deploy(t,s,name=TIGHT,methods=ACTIVE,rule='proper',mode=PRIMARY,scene='free',as_seen=None,
           veto=True,override=None,mask=False,match=None,reader=None,goal=None):
    z,d=load(t,s,name)
    if t not in eligible():return absent(z)
    bank=account(t,s,name,mode)
    prices=bid(d,bank,methods,rule)
    if goal:
        prices[:,[j for j,v in enumerate(d['menu'])if v['goal']!=goal]]=-np.inf
    if override is None:idx,possible=plan(prices,d['allowed'],scene,match)
    else:idx,possible=override['request'][0],override['asked'][0]
    if reader:
        second,o=load(t,s,reader)
        assert d['menu']==o['menu']
        np.testing.assert_array_equal(z['ids'],second['ids']);d=o
    style=mode if as_seen is None else as_seen
    ids,bits,ts=receipts(d,style)
    i=np.arange(len(idx));j=idx.clip(min=0)
    returned=(idx>=0)&(ids[i,j]>0)
    assert np.all(ts[i,j][returned]<z['times'][returned])
    reject=vetoes(bits[i,j],bank['words'][j])if veto else np.zeros_like(returned)
    field=d['values'][STYLES.index(style),i,j]
    v=np.where(returned&~reject,field,0.)
    if mask:v[:]=0.
    delta=pair_delta(d['first'],d['second'],z['p'].shape[-1],v)
    return delivery(z,idx,possible,returned,delta)


def suite(t,s,names=RANGE):
    first,other=names
    z,d=load(t,s,first)
    def go(**options):return deploy(t,s,name=first,**options)
    a=go()
    out=dict(routine=absent(z),agent=a)
    for m in (*MIX,*LITERAL):
        if m not in ACTIVE:out[m]=go(methods=(m,))
    out['automatic']=go(methods=LITERAL)
    out['mixed']=go(methods=(*ACTIVE,*LITERAL))
    out['prior']=go(methods=('past','theory'))
    out['no_scope']=deploy(t,s,name=other)
    out['no_scope_same']=go(reader=other,override=a)
    out['force']=go(scene='all')
    out['no_veto']=go(veto=False)
    out['always']=go(scene='all',veto=False)
    out['blind']=go(mask=True,override=a)
    for style in ('previous','recent','title','heading','ordinary'):
        out['same_'+style]=go(override=a,as_seen=style)
    for m in FORMS[1:]:
        out[m+'_agent']=go(mode=m)
        out[m+'_auto']=go(mode=m,methods=LITERAL)
    for goal in DUTY:out[goal]=go(goal=goal)
    for rule in ('joint','match','reliable'):
        out['pay_'+rule]=go(rule=rule)
        out['auto_'+rule]=go(methods=LITERAL,rule=rule)
    for key in ('theory','scramble','contrast','automatic'):
        out['matched_'+key]=go(methods=LITERAL if key=='automatic'else (key,),scene='same',
                                  match=a['request'][0]>=0)
    for item in out.values():strict(z,item)
    return out


def evaluate(s,names=RANGE,title=TRIAL):
    for name in names:train(name,s)
    meta=dict(code=sha(Path(__file__)),stage=s,seeds=list(SEEDS),seed=SEED,
             funds=[sha(file(n,s))for n in names],base=PRIMARY,active=list(ACTIVE),
             materials=[sha(reports(n,s))for n in names])
    freeze(title,s,meta,lambda t,q:suite(t,q,names),False)
    if s=='cal':review_calibration(title)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=DEPLOY)
    evaluate(p.parse_args().stage)
