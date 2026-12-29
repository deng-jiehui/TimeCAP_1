"""Evaluate the fixed author and calendar protocols in a single matched replay."""
from pathlib import Path
import argparse
from time import monotonic
import numpy as np
from sklearn.metrics import roc_auc_score
from asof_fit import OUT,RAW,PRIOR,INTERVAL,gd,table,metadata,BLOCKS,majority,CLEAN,RUNS
from asof_inputs import FIN
from asof_health import clean_ids
from ground_score import evaluate,METRICS
from delay_stats import _check
from bias_score import join,subset

RELEASED = ('single','domain','lr','flat','conserve','shared','interval')
PAPER = dict(weather_hs=.614,weather_ny=.676,weather_sf=.632,finance_sp500=.398,
             finance_nikkei=.428,healthcare_positive=.962,healthcare_mortality=.947)


def check(root):
    lock = gd.read(root/'lock.json')
    for key,h in lock['files'].items():
        assert gd.sha(root/key)==h,key
    proto = gd.read(root/'protocol.json')
    for key,h in proto['code'].items():
        assert gd.sha(gd.HERE/(key+'.py'))==h
    for key,h in proto['files'].items():
        assert gd.sha(RUNS/key)==h
    assert proto['blocks']==BLOCKS and proto['reps']==5000 and list(gd.SEEDS)==proto['seeds']
    clean = CLEAN/'bert_run'
    for key,h in gd.read(clean/'lock.json')['files'].items():
        assert gd.sha(clean/key)==h
    assert gd.sha(CLEAN/'requests.json')==gd.read(clean/'lock.json')['requests']
    return gd.sha(root/'lock.json')


def read(root):
    def load(src,tag,ds):
        key = f'blind/{tag}/{ds}.npz'
        assert gd.sha(src/key)==gd.read(src/'lock.json')['files'][key]
        with np.load(src/key) as f:
            return dict(f)
    panels = {}
    for tag in ('author','gap','later','future'):
        tasks = {}
        for name in [*gd.DS,RAW] if tag=='author' else FIN:
            ds = gd.MORT if name==RAW else name
            a = load(root,tag,name)
            old = load(PRIOR,tag,ds)
            last = load(INTERVAL/'prior',tag,ds)
            for field in ['dates','ids']:
                np.testing.assert_array_equal(old[field],last[field])
            ids = a.pop('ids')
            dates = a.pop('dates')
            lookup = {k:i for i,k in enumerate(old['ids'])}
            assert len(set(ids))==len(set(dates))==len(ids)==len(lookup)==len(old['ids'])
            j = np.array([lookup[uid] for uid in ids])
            np.testing.assert_array_equal(old['dates'][j],dates)
            pred = {k:v for k,v in a.items() if not k.startswith('p_')}
            trace = {k[2:]:v for k,v in a.items() if k.startswith('p_')}
            if name==gd.MORT:
                with np.load(CLEAN/'bert_run/blind'/(ds+'.npz')) as f:
                    np.testing.assert_array_equal(ids,f['ids'])
                    np.testing.assert_array_equal(dates,f['dates'])
                    np.testing.assert_array_equal(pred['vote'],f['llm'])
                    pred['original'] = f['original']
            else:
                for k in ('original',*RELEASED):
                    pred[k] = (last['full'] if k=='interval' else old[k])[:,j]
                np.testing.assert_array_equal(pred['vote'],old['llm'][:,j])
            classes = 3 if ds in FIN else 2
            for p in pred.values():
                assert p.shape==(3,len(ids)) and np.isin(p,np.arange(classes)).all()
            tasks[name] = dict(ids=ids,dates=dates,group=ds.split('_')[0],pred=pred,trace=trace,
                               n_classes=classes,order=j)
        panels[tag] = tasks
    return panels


def report(folder,tasks):
    arms = list(next(iter(tasks.values()))['pred'])
    pairs = [('protected',k) for k in arms if k!='protected']
    pairs += [('main',k) for k in ('daily','history','open','direct','no_schedule','stale')]
    decisions = {ds:{k:majority(p,t['n_classes']) for k,p in t['pred'].items()} for ds,t in tasks.items()}
    r = evaluate(tasks,pairs,BLOCKS,5000,2026,gd.SEEDS,decisions)
    _check(r,tasks,decisions,pairs)
    agg = r['config']['aggregate']
    scores,changes,diag,ledger = [],[],[],[]
    for ds,items in r['scores'].items():
        for arm,v in items.items():
            row = dict(ds=ds,arm=arm)
            for k in METRICS:
                row.update({k:v[k]['mean'],k+'_sd':None if arm=='single' else v[k]['std']})
            scores.append(row)
        for a,b in pairs:
            v = r['pairs'][ds][a+'-'+b]
            m = r['pairs']['pooled' if ds==agg else ds][a+'-'+b]['mcnemar']['primary']
            row = dict(ds=ds,new=a,reference=b,**m)
            for k in METRICS:
                row.update({k:v[k]['mean'],k+'_lo':v[k]['ci'][0],k+'_hi':v[k]['ci'][1]})
            changes.append(row)
        print(folder.name,ds,*(round(items[k]['f1']['mean']*100,3) for k in ['original','protected','direct']),flush=True)
    for ds,t in tasks.items():
        y = t['y']
        for j,uid in enumerate(t['ids']):
            ledger.append(dict(ds=ds,id=uid,date=t['dates'][j],truth=y[j],**{k:v[j] for k,v in decisions[ds].items()}))
        for arm,p in t['trace'].items():
            binary = t['n_classes']==2
            auc = [roc_auc_score(y,q[:,1]) if binary else roc_auc_score(y,q,multi_class='ovr') for q in p]
            row = dict(ds=ds,arm=arm,auc=np.mean(auc),auc_sd=np.std(auc,ddof=1),risk_auc=None,sign_auc=None)
            if not binary:
                q=p.mean(0)
                event=y!=1
                row.update(risk_auc=roc_auc_score(event,1-q[:,1]),
                           sign_auc=roc_auc_score(y[event]==2,q[event,2]/(q[event,0]+q[event,2]+1e-14)))
            diag.append(row)
    folder.mkdir(parents=True)
    metadata(folder/'results.json',r)
    for name,rows in [('metrics',scores),('pairs',changes),('diagnostic',diag),('ledger',ledger)]:
        table(folder/(name+'.csv'),rows)
    if len(tasks)==7:
        rows = []
        for ds in [*gd.DS,agg]:
            p = r['scores'][ds]['protected']
            ref = r['scores'][ds]['original']
            paper = np.mean(list(PAPER.values())) if ds==agg else PAPER[ds]
            rows.append(dict(ds=ds,macro_f1=p['f1']['mean'],original=ref['f1']['mean'],paper=paper,
                             paper_delta=p['f1']['mean']-paper,**{k+'_delta':p[k]['mean']-ref[k]['mean'] for k in METRICS}))
        table(folder/'comparison.csv',rows)


def run(out):
    tick = monotonic()
    lock = check(out)
    panels = read(out)
    dest = out/'evaluation'
    dest.mkdir()
    snap = gd.read(PRIOR/'truth.json')
    assert snap['lock']==gd.sha(PRIOR/'lock.json') and snap['targets']==gd.sha(PRIOR/'truth.npz')
    metadata(dest/'start.json',dict(lock=lock,targets=snap['targets'],code=gd.sha(__file__)))
    with np.load(PRIOR/'truth.npz') as y:
        for tag,tasks in panels.items():
            for name,t in tasks.items():
                ds = gd.MORT if name==RAW else name
                t['y'] = y[tag+'_'+ds][t.pop('order')]
                tasks[name] = subset(t,np.argsort(t['dates']))
    calendar = panels['author']
    raw = calendar.pop(RAW)
    np.testing.assert_array_equal(raw['ids'],calendar[gd.MORT]['ids'])
    np.testing.assert_array_equal(raw['y'],calendar[gd.MORT]['y'])
    author = {**calendar,gd.MORT:raw}
    def common_rows(rows):
        return {k:{**t,'pred':{a:p for a,p in t['pred'].items() if a not in RELEASED}} for k,t in rows.items()}
    finance = {ds:join([panels[tag][ds] for tag in ('gap','later','future')]) for ds in FIN}
    report(dest/'author',author)
    report(dest/'calendar',common_rows(calendar))
    report(dest/'six',{ds:t for ds,t in author.items() if ds!=gd.MORT})
    report(dest/'clean49',{gd.MORT:subset(raw,np.isin(raw['ids'],clean_ids()))})
    report(dest/'forward',finance)
    metadata(dest/'receipt.json',dict(lock=lock,targets=snap['targets'],seconds=monotonic()-tick,
             code=gd.sha(__file__),files={str(f.relative_to(dest)):gd.sha(f) for f in dest.rglob('*') if f.is_file()}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=OUT)
    run(p.parse_args().out)
