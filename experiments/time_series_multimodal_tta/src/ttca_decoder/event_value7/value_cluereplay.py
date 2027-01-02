"""Training replay only. Exact per-clock budgets and controlled replacements for the learned request."""
from value_clueplans import (np,Path,sha,SEED,SEEDS,TASKS,read,publish,table,digest,utc,ArgumentParser,
     monotonic,Counter,lru_cache,prior,eligible,part,offset,TURN,VALID,CHECK,FIELD,PUBLIC,DECLINE,DEFAULT,
     DIRECT,BELIEF,INVERSE,ACTIONS,pay,forecast,write_file,joint,TOPIC,QUOTE,BOTH,TEXT,ACTUAL,CONCEAL,
     PLACEBO,INDEPENDENT,MAIN,OTHER,ARMS,tag,ARMS_TEXT,SWAPS,TOL,MAXIMUM,DESK,DATA,SINGLE,DUAL,
     NUMERIC,RAW,ONLY,MUTE,ALTERNATES,CUSTOM,action,recorded,finish,listed,mainkey,moved,AUTO,BASE,
     LIMIT,FIXED,MATCH,MATCH_RAW,DIRECTLY,FORCE,ADAPT,AUTO_POLICY,AUTO_FORCE,KEEP,FROZEN,
     SIGNAL,POSITION,BEST,CONTROLLED,POLICY,NO_GATE,FORCE_KEY,RAW_SET,orders,registered)
from value_panel import batch,marker
from value_clueheader import changes,file
import value_panel,value_clueactions,value_clueheader,value_clueplans

ROUTINE='routine'
TITLE='headline'
TITLE_ALL='all_headlines'
AUTO_TEXT='automatic_text_keep_earned_meter'
AUTO_NUMBER='automatic_readout_keep_earned_text'
TEXT_MATCH='automatic_pure_text'
CROSS=('no_reward','learned_topic','learned_terms','both_learned_fields')
FACTORS=('prose_no_reward','prose_learned_topic','prose_learned_terms','prose_both_learned')
SHORT='topic_alone'
TERMS='terms_alone'
DROP='no_meter_on_paid'
RETAIN='no_article_on_paid'
STAGES=(VALID,CHECK)
TRIAL=DESK/'paired'
TAPE=DATA/'paired'
SEALED=TRIAL/'registered.json'
TRACK=('p','pred','articles','quantities','dropped_text','dropped_number','active','changed','key','field')
COMPONENTS=(TITLE,TITLE_ALL,KEEP,RETAIN,DROP,NO_GATE)


def revise(z,shift,rate,allow):
    assert allow.dtype==bool and len(shift)==len(allow)==z['p'].shape[1]
    assert np.isfinite(shift).all()and np.max(abs(shift))<=MAXIMUM+1.e-10
    p=z['p'];q=p.mean(0)
    sign=shift[np.arange(len(q)),q.argmax(-1)]
    w=1. if rate is None else np.where(sign>0,rate[1],np.where(sign<0,rate[0],0.))
    f=allow&(np.max(abs(shift),axis=-1)>TOL)&(w>0)
    a=np.where(f,w,0.)
    out=np.where(f[None,:,None],p+a[None,:,None]*(moved(p,shift[None])-p),p)
    pred=(z['off']+z['slope']*out).argmax(-1)
    np.testing.assert_array_equal(out[:,~f],p[:,~f])
    np.testing.assert_array_equal(pred[:,~f],z['pred'][:,~f])
    np.testing.assert_allclose(out.sum(-1),1.,rtol=0.,atol=1.e-8)
    assert (out>=0.).all()
    return dict(p=out,pred=pred,active=f,changed=(pred!=z['pred']).any(0))


def share(m,w,signs):
    return joint(*signs,m,w)[0]


def book(z,v,r,h,clock):
    """Replace components, never drop a date. Reader and author are kept separate."""
    n=len(z['ids']);index=np.arange(n)
    for record in (v,r):
        for name in ('ids','times'):np.testing.assert_equal(record[name],z[name])
    for name in ('ask','buy'):np.testing.assert_equal(v[name],r[name])
    ask,buy,paid=r['ask'],r['buy'],r[POLICY]
    all_=r[CONTROLLED];scaled=r[SIGNAL]
    null=np.zeros(n,bool);zero=np.zeros_like(v['p'])
    signs=forecast(z);answers={}
    names=v['names'].tolist()
    def entry(name):return v['shift'][:,names.index(name)]
    def column(key):return ARMS_TEXT.index(key)
    def text(key):return v['score'][:,column(key)]
    def named(role):return text(tag(role,BOTH))
    def field(role,name=DIRECT):return v[role+'_field'][:,ACTIONS.index(name)]
    def issued(role,name=DIRECT):return v[role+'_hit'][:,ACTIONS.index(name)]
    def article(j):return v['automatic'][index,j%LIMIT]
    def auto(j):return v['shift'][index,np.asarray([names.index(s)for s in AUTO])[j]]
    def a_field(j):
        return v[ACTUAL+'_field'][index,j%LIMIT],v[ACTUAL+'_hit'][index,j%LIMIT]
    def ready(role):return field(role),issued(role)
    def add(name,x,planned,num,article_key,amount,scale=False):
        pos,hit=amount
        assert name not in answers and not (num&~planned).any() and not (planned&~all_).any()
        result=revise(z,x,scaled if scale else None,planned)
        dropped=planned&(article_key=='');lost=num&~hit
        assert not (result['active']&dropped&(~num|lost)).any()
        answers[name]=result|dict(articles=planned,quantities=num,dropped_text=dropped,
                dropped_number=lost,key=np.where(planned,article_key,''),field=np.where(num,pos,-1))
    def learned(key,shift,slots,scale=False):
        add(key,shift,slots,buy&slots,named(ACTUAL),ready(ACTUAL),scale)
    def automatic(key,j,slots,scale=False):
        add(key,auto(j),slots,(j>=LIMIT)&slots,article(j),a_field(j),scale)
    same=r[POSITION];best=r[BEST]
    assert np.array_equal(buy,same>=LIMIT)
    learned(FIXED,zero,null)
    learned(ADAPT,entry(ACTUAL),paid,True)
    automatic(MATCH,same,paid,True)
    automatic(AUTO_POLICY,best,r['auto_pays'],True)
    automatic(AUTO_FORCE,best,all_)
    learned(FROZEN,entry(ACTUAL),paid)
    automatic(MATCH_RAW,same,paid)
    learned(DIRECTLY,entry(ACTUAL),ask,True)
    automatic(FORCE,same,ask,True)
    automatic(FORCE_KEY,same,ask)
    learned(KEEP,zero,paid,True)
    learned(DROP,entry(ONLY),paid,True)
    learned(RETAIN,entry(MUTE),paid,True)
    learned(NO_GATE,entry(RAW),paid,True)
    np.testing.assert_equal(v['received'],h['hit'][:,0])
    header=share(entry(MUTE),h['shift'][:,0],signs)
    learned(TITLE,header,paid,True)
    learned(TITLE_ALL,header,ask)
    for role in (*CUSTOM,*ARMS[1:]):
        who=role if role in ARMS else ACTUAL
        order=np.isin(v[who+'_status'],(FIELD,PUBLIC))
        what=role if role in ALTERNATES else DIRECT
        slot=v[who+'_status']==FIELD
        add(role,entry(role),order,slot,named(who),(field(who,what),issued(who,what)))
    for j,label in enumerate(RAW_SET):
        automatic(label,np.where(buy,j+LIMIT,j),ask)
    # Replacing only the article is a matched causal contrast: the verified measurement is unchanged.
    auto_words=v['old_shift'][index,same%LIMIT]
    auto_read=v[ACTUAL+'_shift'][index,same%LIMIT]
    add(AUTO_TEXT,share(entry(MUTE),auto_words,signs),ask,buy,article(same),ready(ACTUAL))
    add(AUTO_NUMBER,share(np.where(buy[:,None],auto_read,0.),entry(ONLY),signs),ask,buy,named(ACTUAL),a_field(same))
    add(TEXT_MATCH,auto_words,ask,buy,article(same),a_field(same))
    # ONLY and TEXT_MATCH both retain the order receipt and mute its numerical contribution.
    for label,key in ((SHORT,TOPIC),(TERMS,QUOTE)):
        a=tag(ACTUAL,key)
        add(label,entry(action('hold_meter',a)),ask,buy,text(a),ready(ACTUAL))
    common=ask&np.isin(v[CONCEAL+'_status'],(FIELD,PUBLIC))
    for key,with_meter,without in zip(SWAPS,CROSS,FACTORS,strict=True):
        for name,prefix in ((with_meter,'hold_meter'),(without,'prose')):
            add(name,entry(action(prefix,key)),common,buy&common,text(key),ready(ACTUAL))
    for name in (MATCH,FROZEN,MATCH_RAW,*[x for x in COMPONENTS if x!=TITLE_ALL]):
        for key in ('articles','quantities'):np.testing.assert_equal(answers[name][key],answers[ADAPT][key])
    for name in (DIRECTLY,FORCE_KEY,FORCE,AUTO_TEXT,AUTO_NUMBER,TITLE_ALL,ONLY,TEXT_MATCH,*RAW_SET):
        for key in ('articles','quantities'):np.testing.assert_equal(answers[name][key],answers[ACTUAL][key])
    for x in (ACTUAL,TITLE_ALL,ONLY,MUTE,RAW,ADAPT,TITLE,KEEP):
        y=TITLE if x in (ADAPT,TITLE,KEEP)else ACTUAL
        for key in ('key','field'):np.testing.assert_equal(answers[x][key],answers[y][key])
    for field_name in ('p','pred'):
        np.testing.assert_equal(answers[KEEP][field_name],z[field_name])
        np.testing.assert_equal(answers[CROSS[-1]][field_name][:,common],answers[ACTUAL][field_name][:,common])
        np.testing.assert_equal(answers[FACTORS[-1]][field_name][:,common],answers[ONLY][field_name][:,common])
    return dict(ids=z['ids'],ix=z['ix'],times=z['times'],stages=np.full(n,clock),
            arms=np.asarray(list(answers)),**{k:np.stack([a[k]for a in answers.values()])for k in TRACK})


def background(t,z):
    full=batch(t,'fit')
    ix=np.searchsorted(full['ix'],z['ix'])
    for key in ('ix','times','ids'):np.testing.assert_array_equal(full[key][ix],z[key])
    return dict(dates=full['dates'][ix],p=full['p'][:,ix],pred=full['pred'][:,ix])


def assemble(t):
    rows=[]
    for k in STAGES:rows.append(book(prior(t,k),recorded(t,k),orders(t,k),changes(t,k),k))
    np.testing.assert_array_equal(rows[0]['arms'],rows[1]['arms'])
    table_={k:np.concatenate([r[k]for r in rows],axis=2 if k in ('p','pred')else 1 if k in TRACK else 0)
           for k in rows[0]if k!='arms'}
    d=background(t,table_)
    table_['arms']=np.append(rows[0]['arms'],ROUTINE)
    table_['dates']=d['dates']
    assert len(set(table_['ids']))==len(table_['ids'])
    for name in TRACK:
        last=d[name]if name in ('p','pred')else table_[name][0]
        table_[name]=np.concatenate([table_[name],last[None]])
    return table_


def trace(t,g):
    rows=[]
    for j,arm in enumerate(g['arms']):
        for k in STAGES:
            ix=g['stages']==k
            totals={m:int(g[m][j,ix].sum())for m in TRACK[2:-2]}
            rows.append(dict(task=t,stage=k,arm=str(arm),n=int(ix.sum()),**totals))
    return rows


def config():
    return dict(script=sha(Path(__file__)),seeds=list(SEEDS),seed=SEED,fit=sha(marker('fit')),
          orders=[sha(registered(k))for k in STAGES],content=[sha(finish(k))for k in STAGES],
          versions=[sha(Path(m.__file__))for m in (value_clueactions,value_clueheader,value_clueplans,
                    value_panel)],header=sha(file()),controls='same dates, same article and quantity counts')


def paths(t):return TRIAL/(t+'.json'),TAPE/(t+'.npz')


def lock():
    cfg=config();tic=monotonic()
    if not SEALED.exists():
        rows=[];files={}
        for t in TASKS:
            g,p=paths(t)
            if not g.exists():
                d=assemble(t)
                write_file(p,d)
                publish(g,dict(cfg=cfg,sha=sha(p),trace=trace(t,d)))
            m=read(g)
            assert sha(p)==m['sha']and m['cfg']==cfg
            files[t]=sha(g);rows+=m['trace']
            print(utc(),t,len(rows),round(monotonic()-tic,2),flush=True)
        publish(SEALED,dict(cfg=cfg,files=files,table=table(SEALED.with_suffix('.csv'),rows),
             seconds=monotonic()-tic,utc=utc()))
    v=read(SEALED);assert v['cfg']==cfg and v['table']==sha(SEALED.with_suffix('.csv'))


def frozen(t):
    g,p=paths(t);d=read(SEALED)
    assert d['cfg']==config()and sha(g)==d['files'][t]and read(g)['sha']==sha(p)
    with np.load(p,allow_pickle=False)as h:return dict(h)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['freeze'])
    p.parse_args()
    lock()
