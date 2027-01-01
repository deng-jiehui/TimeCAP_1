"""Evaluate amended requests with fixed-source and replay controls on every assigned origin."""
from value_immediate import (ROOT,OUT,SEED,SEEDS,TASKS,Path,read,sha,publish,table,np,ArgumentParser,
      monotonic,utc,data,digest,DAY,lru_cache,Counter,defaultdict,SETUP,CACHE,save_npz,fixed,SPEC,training,vote,
      stats,state,previous,history,controls,posterior,limit,clean,signature,eligible,moved,reach,BOUND,
      absent,strict,freeze,review_calibration,pick,result,snapshot,delivery,LAYER,GUIDE,WITNESS,TERM,WEEKLY,
      PATCH,DRAIN,BULLETIN,SERIES,SLICE,MIN,EPS,STAGES,DEPLOY,document,DONE,catalogue,query,
      BOOK,STYLES,BASIC,RIDGE,NORM,CONTEXT,DURATION,mark as sensors,load,changes,bounded)
from value_foregone import worth,prices,report,file as ledger,role,current,periods,FIELDS,LEXICAL
from value_turnstile import (FOLDER,PROPOSALS,AUTO,LEVELS,N,VARIETY,HINTS,pair,pairs,describe,rank,
        evidence,heading,brief,jobs,path as written,config as author,questions,re)
from value_turnquery import (span,qualifier,file as matchfile,links,MODES)
from value_subevent import (mark as rights,verify,evidence as restricted,MODES as SUB,PRIOR,KEYS,outcomes,channel,transfer)
from value_turntrade import (TRIAL as parent,directory,apply,rank_options,plan,DEFAULT,RULE,READ,SOURCE)
from value_tutor import (STUDY,METHODS,LINES,RULES,terms,file as drafts,drafted,cfg as promptspec,parse as split)
from value_turntrade import explicit
from value_precursor import vi,query as vectorize,storage,Vectors,sqlite3,closing,META,DB
from value_tutorlink import (ALL,FIXED,file as index,mapping)
from value_subcontrast import responses
from value_foregone import profit
from value_tutorpay import (mark as trainingfile,issue,combine,registry,bank,KIND,MAIN,AGENT,SIZE,MODES as readers)
import value_tutorpay,value_tutorlink

TRIAL='tutor'
PRICING='fresh'
DETAIL=STUDY/'actions'
DECLINE='sign'


def qualifies(v,rule):
    if rule=='all':return True
    if v['g']<=SIZE:return False
    if rule=='profitable':return True
    if rule=='joint':return v['f']>SIZE
    if rule=='split':return min(v['early'],v['late'])>SIZE
    if rule=='fresh':return v['paired']>SIZE and v['lag']<v['g']-SIZE
    if rule=='strict':return qualifies(v,'fresh')and v['f']>SIZE
    raise ValueError(rule)


def settled(book,intent,r,scope):
    group=book[(*intent,'all')]
    if scope=='all':return group
    row=book[(*intent,r)]
    if scope=='local':return row
    if scope=='pool':return {k:row[k]+group[k]/max(1,group['alter']**.5)for k in row}
    raise ValueError(scope)


def act(t,s,method=AGENT,mode=MAIN,reader=KIND,aux='second',rule=PRICING,scope='all',
        post=DECLINE,old=0,override=None,budget=None,wide=False):
    z,d=load(t,s)
    if t not in eligible():return absent(z)
    found=issue(t,s,s,method,mode,reader,aux,old)
    original=found['idx'];k=z['p'].shape[-1]
    valid=original>=0
    n=len(valid);m=len(d['options'])
    i=np.arange(n);a,b=current(z)
    shift=found['delta'].copy()
    accept=shift[i,a]>shift[i,b]
    if rule=='all'and post=='any':
        offer=np.ones(n,bool);ok=np.ones(n,bool)
    else:
        rows=bank(t,s)
        state=(method,mode,reader,aux)
        q=[settled(rows,state,key,scope)for key in found['key']]
        offer=np.array([qualifies(row,rule)for row in q])
        if post=='any':ok=np.ones(n,bool)
        else:ok=np.array([row['defend_g'if side else 'contest_g']>SIZE for row,side in zip(q,accept)])
    use=found['asked']&offer
    if not wide:use&=reach(z)
    if budget is not None:use&=budget
    idx=np.where(use,np.where(valid,original,m),-1)
    if override is not None:
        idx=override['request'][0]
        assert np.all((idx<0)|(idx==np.where(valid,original,m)))
    observed=(idx>=0)&found['observed']
    shift[~(observed&ok)]=0.
    return delivery(z,idx,found['asked'],observed,shift)


def suite(t,s):
    z,d=load(t,s)
    def trial(*a,**kw):return act(t,s,*a,**kw)
    a=trial()
    out=dict(routine=absent(z),agent=a)
    for m in ALL:
        if m!=AGENT:out[m]=trial(m)
    for m in (AGENT,'blank','correct','critique','alternative','permuted','statistical','proven','question'):
        out['paid_'+m]=trial(m,rule='all',post='any')
        out['alone_'+m]=trial(m,mode='primary')
        out['matched_'+m]=trial(m,rule='all',post='any',budget=a['request'][0]>=0)
    out['no_veto']=trial(post='any')
    out['no_abstain']=trial(rule='all')
    out['blind']=trial(mode='none',rule='all',post='any',override=a)
    out['previous']=trial(old=1,override=a)
    for mode in ('primary','secondary','verify','both','minimum','opposed'):
        out['same_'+mode]=trial(mode=mode,override=a,rule='all',post='any')
    for aux in ('near','auto'):
        out['same_'+aux]=trial(aux=aux,override=a,rule='all',post='any')
    for style in ('direct','typed','combined'):
        out[style]=trial(reader=style)
        out['same_'+style]=trial(reader=style,rule='all',post='any',override=a)
    for rule in ('profitable','strict','joint','split'):
        out['agent_'+rule]=trial(rule=rule)
        out['statistical_'+rule]=trial('statistical',rule=rule)
    for scope in ('pool','local'):
        out[scope]=trial(scope=scope)
        out['auto_'+scope]=trial('statistical',scope=scope)
    for item in out.values():strict(z,item)
    return out


def config(s):
    return dict(code=sha(Path(__file__)),stage=s,records=sha(index(s)),payments=sha(trainingfile(s)),
          rights=sha(rights(s)),seed=SEED,seeds=list(SEEDS),rule=PRICING,primary=AGENT,mode=MAIN,
          helpers=[sha(Path(v.__file__))for v in (value_tutorlink,value_tutorpay)])


def log(s):
    f=DETAIL/s/'complete.json'
    if f.exists():
        m=read(f);assert m['input']==sha(snapshot(TRIAL,s))and m['table']==sha(f.with_suffix('.csv'))
        return
    rows=[]
    for t in TASKS:
        z,d=load(t,s);a,b=current(z);p=result(TRIAL,t,s)
        for arm in (*ALL,'agent'):
            m=AGENT if arm=='agent'else arm
            if m==AGENT and arm!='agent':continue
            info=issue(t,s,s,m)
            item=pick(p,arm);idx=item['request'][0]
            for i,j in enumerate(idx):
                view=registry(t,s)[pair(a[i],b[i]),m]
                opt=d['options'][j]if 0<=j<len(d['options'])else None
                d_=query(t,z['ix'][i],opt['receipt'])if opt else None
                if item['observed'][0,i]:assert d_ and d_['ts']<z['times'][i]
                rows.append(dict(task=t,id=z['ids'][i],arm=arm,status=view['status'],attempt=bool(j>=0),
                    legal=bool(opt),paid=int(j>=0),missing=int(j>=0 and not item['observed'][0,i]),
                    observed=int(item['observed'][0,i]),needs=int(j>=0 and info['needs_check'][i]),
                    check=int(j>=0 and info['checked'][i]),updated=int(item['step'][:,i].max()>0),
                    count=d_['cost']if d_ else 0,ref=d_['id']if d_ else '',query=view['primary'],
                    guard=view['check'],first=view['found'],second=view['field']))
    publish(f,dict(input=sha(snapshot(TRIAL,s)),table=table(f.with_suffix('.csv'),rows),utc=utc()))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=DEPLOY);s=p.parse_args().stage
    freeze(TRIAL,s,config(s),suite,False);log(s)
    if s=='cal':review_calibration(TRIAL)
