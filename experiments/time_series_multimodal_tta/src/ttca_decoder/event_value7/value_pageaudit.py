"""Measure source contamination under old, frozen purchases; never rewrite an earlier forecast."""
from value_pageparts import (LOG,STORE,SEED,SEEDS,TASKS,Path,sha,digest,read,publish,table,np,monotonic,
    utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY,archive,signature,PRESS,MANIFEST,
    SUBJECT,originals,stream,write,items,norm,BILL)
from value_articletrial import (TRIAL,MAIN_ARM,RESULTS,mark,result,pick,CLOSE,FULL,MEAN,market,trade,
    load,PUBLISHED,readback,ORIGINAL,assigned,new_prior)
from value_speechbank import source,TOKEN,SIGN
from value_livepair import load_,mark as receipt,DESK
from value_changedreceipts import PAIR,SOURCE,JOINT,EQUAL,MECHANICAL
from value_tworeceipts import hypotheses,DIRECT
from value_strongbed import TRIAL as STRONG,FULL as BEST,AUTO as STRONG_AUTO
from value_data import training,vote
import value_articletrial,value_pageparts,value_speechbank,value_tworeceipts,value_livepair,re

FILE=LOG/'affected.json'
PAIRS=[('autonomous','aa',EQUAL,BEST),('statistical','mm',MECHANICAL,STRONG_AUTO)]
DIRECTIONS=('even','open')


def kind(rows,u,j):
    if j<0:return 'none'
    if u['channel'][j]!=SUBJECT:return str(u['channel'][j])
    page=rows[str(u['raw'][j])]
    assert page['stamp']==int(u['time'][j]) and page['signature']==u['hashes'][j]
    return page['category']


def indicators(rows,u):
    p=load_(CLOSE)
    index={digest([DESK,(j,)]):j for j in range(len(u['time']))}
    for t in TASKS:
        z=result(SOURCE,t,CLOSE);out=result(STRONG,t,CLOSE)
        np.testing.assert_equal(z['ids'],out['ids'])
        y=training(t)[z['ix']];k=z['p'].shape[-1]
        before=pick(out,MEAN);pred=vote(before['pred'],k)
        _,d=hypotheses(DIRECT,t,CLOSE)
        for method,label,_,arm in PAIRS:
            x=pick(out,arm);after=vote(x['pred'],k)
            for flag in DIRECTIONS:
                readout=pick(z,flag+'_'+label)
                previous=p['orders'][t][method+'_'+flag]
                for i,tag in enumerate(previous):
                    j,l=-1,-1
                    if tag:
                        r=p['record'][tag]
                        if r['service']==DESK:
                            j=index[r['receipt']]
                            assert u['time'][j]==r['issued']<z['times'][i]
                    if readout['observed'][0,i]:
                        order=readout['request'][0,i]
                        assert order>=0
                        l=int(d['document'][i,order])
                        assert l>=0 and u['time'][l]<z['times'][i]
                    first=kind(rows,u,j);second=kind(rows,u,l)
                    if flag=='even':
                        moved=int(np.any(x['pred'][:,i]!=before['pred'][:,i]))
                        turn=int(pred[i]!=after[i])
                        fix=int(turn and after[i]==y[i]);harm=int(turn and pred[i]==y[i])
                    else:moved=turn=fix=harm=0
                    yield dict(task=t,uid=str(z['ids'][i]),path=method,rule=flag,first=first,second=second,
                           any_flip=moved,turn=turn,fix=fix,harm=harm)


def group(p):
    if p['shape']!='single':return p['shape']
    return 'verified'if p['verified']else 'unverified'


def tokens(v):return TOKEN.findall(v.lower())


def occurrences(parts,terms,head):
    # Does one individual text support both roles? A title and its own body count together.
    other=set(terms)-{head};complete=0;local=0;adjacent=0;direction=0
    for line in parts:
        w=tokens(line)
        if head not in w or not other.intersection(w):continue
        complete+=1
        fragments=re.split(r'[!?;]|\.(?:\s+|(?=[A-Z]))',line)
        for fragment in fragments:
            y=tokens(fragment)
            i=[i for i,a in enumerate(y)if a==head]
            j=[i for i,a in enumerate(y)if a in other]
            if not i or not j:continue
            local+=1
            if min(abs(a-b)for a in i for b in j)<=12:adjacent+=1
            if ('beat'in y or 'beats'in y or 'exceeded'in y)and set(y).intersection(
                 {'forecast','expectations','estimates','estimate','consensus'}):direction+=1
    return complete,local,adjacent,direction


def trace(rows,u):
    # Audit all purchased documents, without filtering on whether a classifier flipped.
    bank=readback(PUBLISHED);doc=load(PUBLISHED)
    task_rows={}
    for j,uid in enumerate(bank['uid']):
        task_rows.setdefault(uid,[]).append(j)
    for t in TASKS:
        z=new_prior(t,CLOSE);a=assigned(t,CLOSE,z)[MAIN_ARM]
        if not np.any(a>=0):continue
        questions=market(t)[1]
        from value_articlerole import finish
        heads=finish()[t]
        f=RESULTS/CLOSE/(t+'.npz')
        with np.load(f,allow_pickle=False)as h:
            i=list(h['arms']).index(MAIN_ARM)
            expected=h['report'][i];flip=h['flip'][i]
            np.testing.assert_equal(z['ids'],h['ids'])
            np.testing.assert_equal(a,h['q'][i])
        for i in np.flatnonzero(a>=0):
            q=a[i];terms=questions[q];name=heads[q]['head'];got=0
            for b in task_rows.get(z['ids'][i],[]):
                whole=np.arange(doc['first'][b],doc['end'][b])
                matches=doc['x'][whole][:,[doc['col'][k]for k in terms]].toarray()
                if not name:continue
                use=(matches[:,terms.index(name)]>0)&((matches>0).sum(1)>=2)
                got+=int(use.sum())
                for addr in doc['uid'][whole[use]]:
                    src=kind(rows,u,addr)
                    key=str(u['raw'][addr])
                    pulse=dict(task=t,uid=str(z['ids'][i]),query=int(q),key=signature(key),cause=src,
                           flipped=int(flip[i]),aligned=0,cards=0,leads=0,independent=0,sentence=0,near=0,positive=0,other=0)
                    if u['channel'][addr]==SUBJECT:
                        v=rows[key]
                        # Exclude titles when testing whether flattening alone created this association.
                        p=[r['text']for r in v['items']]
                        all_=([v['text']]if v['text']else [])+p
                        restored=[v['text']]if v['verified']else []
                        base=occurrences(restored,terms,name)[0]
                        own=[r['text']for r in v['items']if r['first']]
                        fresh=occurrences(own,terms,name)[0]
                        count,local,near,beat=occurrences(all_,terms,name)
                        pulse.update(aligned=count,cards=occurrences(p,terms,name)[0],leads=base,
                              independent=base+fresh,sentence=local,near=near,positive=beat,
                              other=int(count==0))
                    yield pulse
            assert got==expected[i],(t,i,got,expected[i])


def run():
    tic=monotonic()
    cfg=dict(owner=sha(Path(__file__)),seed=SEED,pages=sha(BILL),articles=sha(SIGN),phase=CLOSE,
        apply=sha(receipt(CLOSE)),scores=[sha(mark(k,CLOSE))for k in (TRIAL,SOURCE,STRONG)],
        deps=[sha(Path(v.__file__))for v in (value_articletrial,value_pageparts,value_speechbank,
              value_tworeceipts,value_livepair)])
    if not FILE.exists():
        rows={v['uid']:v|dict(category=group(v))for v in items()}
        u=source()
        first=list(indicators(rows,u))
        second=list(trace(rows,u))
        assert len(first)==4*1067
        out={};names={'history':first,'read':second}
        for name,data_ in names.items():
            out[name]=table(LOG/(name+'.csv'),data_)
        publish(FILE,dict(cfg=cfg,files=out,utc=utc(),seconds=monotonic()-tic))
        print(len(first),len(second))
    v=read(FILE)
    assert v['cfg']==cfg
    for k,h in v['files'].items():assert sha(LOG/(k+'.csv'))==h


if __name__=='__main__':run()
