"""Keep writer proposals and execution failures separate. Offer source contract feedback before charging queries."""
from value_repairs import (BASE,SEED,SCHEMAS,Path,SPEC,OUT,TASKS,read,publish,sha,digest,
       utc,monotonic,np,Counter,defaultdict,lru_cache,ArgumentParser,observations,classes,original,revised,
       verify,write,instruction,frames,plan,run,initial,explained,message,SYNTAX,dictionary,SOURCE,
       repaired,REPAIRED,settings,inspect,results)
from value_bundles import (GUIDANCE,WEATHER,QUOTE,PUBLIC,REFERENCE)
import value_repairs

SUMMARY=BASE/'reviewed.json'
WRITER=BASE/'compiled.json'
# These identity constraints refer only to provider definitions. All competitors receive the same information.
QUALITY={
    GUIDANCE:('Conditional probabilities refer to alternate disjoint events. Example: given precipitation, '
        'freeze chance 0.2 and snow chance 0.3 leave conditional liquid chance 0.5, not 0.56. '
        'In the warm season no conditional type forecast is issued. A proxy may use overall occurrence '
        'as a fallback then, without claiming that the type is known. Include the fallback explicitly.'),
    WEATHER:('Weather codes describe preceding hours, not the future. A zero is different from missing. '
        'The observations are ordered from oldest to most recent.'),
    QUOTE:('For an instrument, moves are realized percent returns, not levels. An hourly percent return '
        'may be compared with typical variability or cumulative moves, never directly added to a proportion. '
        'A small move relative to its scale is not a directional shock.'),
    PUBLIC:('Irregular time series for a single published indicator. reading is the only indicator name. '
        'Use the named variable reading, never replace it with a title or unit.')}
ALTERNATIVES=('Quantify the expected total over the reported hours, or the most recent level if the reports are irregular.',
     'A brief extreme might matter. Aggregate to a single peak or a scalar deviation from typical conditions.',
     'Find the best overall indicator with a robust average or a trend. Handle missing fields using fill.')


def setup():
    return dict(parent=settings(),generation=sha(REPAIRED),rules=QUALITY,reference=REFERENCE,
          program=sha(Path(__file__)),counter=sha(Path(value_repairs.__file__)),seed=SEED)


def audit():
    now=monotonic()
    if SUMMARY.exists():
        assert read(SUMMARY)['spec']==setup()
        return
    assert not (OUT/'frozen.json').exists()
    checked={}
    for t,answers in repaired().items():
        store={}
        for g,attempts in answers.items():
            for c in classes(t):
                key=g+' #'+str(c)
                if key not in results()[t]:continue
                d=max(results()[t][key],key=lambda a:a['sample'])
                a=frames(t)[tuple(d['key'])];past=initial(t)
                terms=list(dict.fromkeys(v for k,v in attempts.items()if k.startswith(str(c)+'_')))
                if not terms:continue
                rows=[inspect(v,a,past['y']==c,past['ix'])for v in terms]
                store[key]=dict(sample=d['sample'],attempts=rows)
        checked[t]=store
    publish(SUMMARY,dict(spec=setup(),results=checked,hash=digest(checked),seconds=monotonic()-now,utc=utc()))


def prompts():
    m=read(SUMMARY)
    assert m['spec']==setup()and m['hash']==digest(m['results'])
    out={}
    for t,d in m['results'].items():
        out[t]={}
        for key,entry in d.items():
            g,c=key.split(' #')
            hint=[]
            for row in entry['attempts']:
                z=row.get('diagnostic')
                note='valid on %d of %d earlier reports, AUC %.2f'%(z['n'],entry['sample'],z['auc'])if z else row['status']
                hint.append(row['answer'][:95]+' -> '+note)
            intro=('Write one mathematical expression to help answer "'+SPEC[t]['question']+'" for class "'+
                  SPEC[t]['classes'][int(c)]+'".\n'+SOURCE[g]+'\nEarlier output: '+'; '.join(hint)+'.\n'
                  'Publication definitions: '+QUALITY[g]+'\nAllowed variables: '+dictionary(g)+'.\n'+SYNTAX+
                  ' No prose, no comparisons, no labels. The full output must be ONE number for each bulletin.\n')
            out[t][key]={str(j):intro+opt+' Reply only with the corrected expression:'
                         for j,opt in enumerate(ALTERNATIVES)}
    return out


def design():return dict(source=sha(SUMMARY),rules=setup(),requests=list(ALTERNATIVES))


@lru_cache(1)
def compiled():
    out={}
    for t,mapping in verify(WRITER,prompts(),design()).items():
        cases=defaultdict(dict)
        for key,d in mapping.items():
            g,c=key.split(' #')
            for v,expr in d.items():cases[g][c+'_'+v]=expr
        out[t]=dict(cases)
    return out


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--physical',type=int,choices=(0,1),required=True)
    a=p.parse_args()
    audit()
    # Keep the single-card guard. Physical 0/1 are logical 2/3 on ustc.
    write(WRITER,design(),prompts(),a.physical)
