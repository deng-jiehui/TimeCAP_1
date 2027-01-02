"""Attribute missing search proposals to draft syntax, the clocked archive or lack of prior support."""
from value_issueread import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,
    np,digest,ArgumentParser,ROOT,FRESH,PREPARED,TRACES,TRAIN,EARLY,MENU,QUESTIONS,ANSWERS,HEADS,CUES,
    BROAD,WILD,WILD_NONE,BOTH,NO_TOPIC,NO_WORD,NEITHER,FAKE_TOPIC,FAKE_WORD,EXTRA,STAT,PAID,
    proposed,preliminary,answers,questions,menus,ledger,training_data,keys,match,retrieve,title,
    ENOUGH,PREMIUM,TOL,SPANS)
import value_issuemenu,value_issueread
from value_replyloss import combine

DEST=ROOT/'allocation'/'history_checks.json'
STEPS=(BOTH,NO_TOPIC,NO_WORD,NEITHER,FAKE_TOPIC,FAKE_WORD,EXTRA,WILD,WILD_NONE)
REASONS=('bad_topic','declined_topic','not_present','bad_words','declined_words','absent_terms',
      'unfamiliar','unreliable','paid_candidate')


def viable(h):
    return ((h['active'].sum(0)>=ENOUGH)&(h['gain'].sum(0)>PREMIUM)&(h['delta'].sum(0)>=-TOL))


def diagnose(v,j,a,b,h,ok):
    if v['status']=='stop':return 'declined_topic'
    if not v['topic']:return 'bad_topic'
    if v['days']==0:return 'not_present'
    if v['word_status']=='stop':return 'declined_words'
    if not v['phrase']:return 'bad_words'
    assert j>=0
    if a+b==0:return 'absent_terms'
    if h['active'][:,j].sum()<ENOUGH:return 'unfamiliar'
    return 'paid_candidate'if ok[j]else 'unreliable'


def report(t):
    book=menus()[t];data=training_data(t)
    phase=combine(t)['phase']
    lookup={(v['slot'],v['label']):v for v in book['inputs']if v['slot']>=0}
    base={(r['slot'],r['arm']):r for r in proposed()if r['t']==t}
    h=ledger(t);ok=viable(h)
    for r in answers():
        k=r['arm']
        if r['t']!=t or k not in STEPS:continue
        a=lookup[r['slot'],k];j=a['q']
        early,fit=(int(np.sum((phase==s)&(data['count'][:,j]>0)))if j>=0 else 0 for s in (0,1))
        status=diagnose(r,j,early,fit,h,ok)
        assert status in REASONS
        prior=base[r['slot'],r['mode']]
        if j>=0:
            assert (data['when'][:,j]<combine(t)['times']).all()
            assert r['topic']==book['form'][j]['topic']
        yield dict(task=t,arm=k,origin=prior['status'],slot=r['slot'],topic=r['topic'],status=r['status'],
            word_status=r['word_status'],query=r['phrase'],known=r['days'],draft=k.startswith(BROAD),
            tried=j>=0,first=early,next=fit,program=j,verdict=status,received=int((data['receipt'][:,j]>=0).sum())if j>=0 else 0,
            use=int(h['active'][:,j].sum())if j>=0 else 0,gain=float(h['gain'][:,j].sum())if j>=0 else 0.,
            net=float(h['delta'][:,j].sum())if j>=0 else 0.)


def run():
    cfg=dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),menu=sha(MENU),history=sha(PREPARED),
        anchors=sha(QUESTIONS),terms=sha(ANSWERS),labels=list(REASONS),stages=list(STEPS),
        source=[sha(Path(m.__file__))for m in (value_issueread,value_issuemenu)])
    tic=monotonic()
    if not DEST.exists():
        rows=[r for t in menus()for r in report(t)]
        summary=[]
        for k in STEPS:
            a=[r for r in rows if r['arm']==k]
            row=dict(arm=k,total=len(a),topics=sum(bool(r['topic'])for r in a),
                   executable=sum(r['tried']for r in a),unique=len({(r['task'],r['program'])for r in a if r['tried']}))
            row.update({status:sum(r['verdict']==status for r in a)for status in REASONS})
            assert sum(row[v]for v in REASONS)==len(a)
            summary.append(row)
        publish(DEST,dict(cfg=cfg,summary=summary,table=table(DEST.with_suffix('.csv'),rows),
                    key=digest(summary),seconds=monotonic()-tic,utc=utc()))
    b=read(DEST)
    assert b['cfg']==cfg and b['key']==digest(b['summary'])and b['table']==sha(DEST.with_suffix('.csv'))
    for row in b['summary']:print(row)


if __name__=='__main__':
    ArgumentParser().parse_args()
    run()
