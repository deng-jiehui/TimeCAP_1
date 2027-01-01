"""Ask the same writer to repair unusable or weak measurements after actual execution on old releases."""
from value_critique import (REPORT,NEW,BASE,MIN,SEED,SCHEMAS,Path,SPEC,OUT,TASKS,read,publish,sha,digest,
       utc,monotonic,np,Counter,defaultdict,lru_cache,ArgumentParser,observations,classes,original,revised,
       verify,write,instruction,frames,plan,run,initial,explained,message,SYNTAX,dictionary,SOURCE)
import value_critique,value_formula

FEEDBACK=BASE/'running.json'
REPAIRED=BASE/'executed.json'
VARIANTS=('repair','robust','verify')
PROMPTS={
    'repair':'Make a scalar queried over the full period. Repair the closest promising attempt.',
    'robust':'Make a scalar that still works when optional columns are absent. Preserve physical meaning.',
    'verify':'Make a scalar sensitive to a brief but relevant event. Use valid conditional probability rules.'}


def inspect(raw,a,y,ix):
    expression,value=run(raw,a['x'],a['inside'])
    if value is None:
        key=expression
        if key=='vector':
            status='array, must aggregate across time'
        elif key=='stop':status='abstained'
        else:status='invalid syntax or field'
        return dict(answer=raw,status=status)
    r=explained(y,value[ix])
    n=int(np.isfinite(value[ix]).sum())
    if r is None:return dict(answer=raw,status=f'only {n} usable answers or no variation')
    return dict(answer=raw,status='valid',diagnostic=dict(formula=expression,**r))


def details(t,key,c):
    names=tuple(key);g=names[0]
    x=frames(t)[names]
    base=initial(t)
    originals=original()[t][g]
    new=revised()[t][g]
    proposals=list(dict.fromkeys([v for k,v in new.items()if k.startswith(str(c)+'_')]+list(originals.values())))
    y=base['y']==c;ix=base['ix']
    good=x['inside'][ix].any(1)
    missing={k:int(np.sum(~np.isfinite(col[ix][good]).any(1)))for k,col in x['x'].items()}
    return dict(key=key,sample=int(good.sum()),missing=missing,
          run=[inspect(v,x,y,ix)for v in proposals])


def config():
    return dict(original=instruction(),archive=sha(REPORT),update=sha(NEW),
        program=sha(Path(__file__)),evaluator=sha(Path(value_formula.__file__)),seed=SEED)


def build():
    tic=monotonic()
    if FEEDBACK.exists():
        assert read(FEEDBACK)['config']==config()
        return
    assert not (OUT/'frozen.json').exists()
    total={};counts=Counter()
    for t,v in observations().items():
        notes=defaultdict(list)
        for d in v['offered']:
            g=d['key'][0]
            for c in classes(t):
                items=details(t,d['key'],c)
                notes[g+' #'+str(c)].append(items)
                counts.update([r['status'].split(',')[0]for r in items['run']])
        total[t]=dict(notes)
    print(utc(),counts)
    publish(FEEDBACK,dict(config=config(),summary=counts,results=total,identity=digest(total),utc=utc(),
                           seconds=monotonic()-tic))


@lru_cache(1)
def results():
    out=read(FEEDBACK)
    assert out['config']==config()and out['identity']==digest(out['results'])
    return out['results']


def advice(t,key):
    g,focus=key.split(' #')
    group=results()[t][key]
    d=max(group,key=lambda d:d['sample'])
    if not any(o['answer'].upper()!='STOP'for o in d['run']):return None
    previous=[]
    for q in d['run']:
        v=q.get('diagnostic')
        if v:previous.append(message(v))
        elif q['status']!='abstained':previous.append(q['answer'][:100]+' -> '+q['status'])
    missing=', '.join(k+' '+str(n)for k,n in d['missing'].items()if n)
    brief=('The forecasting task is: '+SPEC[t]['question']+' Want a score for "'+
          SPEC[t]['classes'][int(focus)]+'". One bulletin only. '+SOURCE[g]+'\n'
          'Execution on '+str(d['sample'])+' actual earlier reports for '+d['key'][-1]+': '+
          '; '.join(previous[:7])+'. Reports lacking a variable: '+(missing or 'none')+'.\n'
          +SYNTAX+' Use only these field names: '+dictionary(g)+'.\n')
    return brief


def jobs():
    prompts={}
    for t,groups in results().items():
        prompts[t]={}
        for key in groups:
            text=advice(t,key)
            if text:prompts[t][key]={v:text+PROMPTS[v]+' All arrays must be aggregated.'for v in VARIANTS}
    return prompts


def settings():return dict(feedback=sha(FEEDBACK),policy=config(),variants=list(VARIANTS))


@lru_cache(1)
def repaired():
    x=verify(REPAIRED,jobs(),settings())
    dest={}
    for t,cases in x.items():
        out=defaultdict(dict)
        for key,variants in cases.items():
            g,c=key.split(' #')
            for k,v in variants.items():out[g][c+'_'+k]=v
        dest[t]=dict(out)
    return dest


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('job',choices=('check','write'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.job=='check':build()
    else:
        assert a.physical in (0,1)
        # Hardware verifier enforces 3090 physical 0/1 -> CUDA logical 2/3 on ustc.
        write(REPAIRED,settings(),jobs(),a.physical)
