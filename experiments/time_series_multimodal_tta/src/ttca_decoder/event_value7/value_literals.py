"""Learn open phrases for exceptional events in archived texts. Templates describe a purpose, never a source."""
from value_leads import (OUT,SEED,SEEDS,DAY,Path,TASKS,CACHE,SETUP,SPEC,read,utc,sha,digest,publish,
       table,np,lru_cache,Counter,defaultdict,monotonic,ArgumentParser,save_npz,data,stats,vote,training,
       signature,history,limit,controls,state,posterior,previous,ROOT,PRIVATE,LABEL,H,WIDTH,marker,
       normalized,load,ids,open_archive,closing,re,frequency,CONTRACT,current,fixed,eligible,details,
       INDEX,PATTERN,BLIND,FRESHNESS,visible,elapsed,evidence)
from value_seek import write,request,w,REVISION,SYSTEM,LIMIT
from value_recipe import verify
from itertools import permutations
import value_leads,value_seek,value_recipe

HOME=ROOT/'lexicon'
DEST=HOME/'questions.json'
TREATMENTS=('open',*BLIND)
EVENTS=dict(
   constraint='What would make the usual proxy fail? Seek a specific exception incompatible with the leading call, even if the prior evidence looks strong.',
   direct='Find the strongest direct evidence that the alternative will occur. Seek a single concrete condition that can be reported in advance.',
   shock='Seek an abrupt change or extreme event powerful enough to invalidate the leading prediction. Avoid mere names and generic conditions.')
K=6
MAX_WORDS=4
FEEDBACK=12
LOOP=('fit','cal','review')


def pair(a,b):return f'{a}>{b}'


def cases(t):return tuple(permutations(range(len(SPEC[t]['classes'])),2))


def heading(t,a,b):
    d=SPEC[t]['classes']
    return (SPEC[t]['question']+' '+CONTRACT[frequency(t)]+'\nBackground: '+', '.join(fixed(t))+
       '. It favors "'+d[a]+'". Look for omitted public evidence specifically supporting "'+d[b]+
       '" over "'+d[a]+'". A forecast of a different quantity might not count. '
       'Use only current news, prior reports or forecasts available BEFORE the target starts.')


def ask(t,a,b,goal,version):
    lines=[heading(t,a,b),EVENTS[goal]]
    if version!='open':
        info=evidence()[t]['out'][version]
        if version=='incidence':
            lines.append('Terms common in the earlier archive: '+', '.join(q['text']for q in info[str(b)][:FEEDBACK]))
        else:
            lines.append('Potential clues from historical forecasting errors. Most can be accidental. Ignore irrelevant clues. Counts are decision dates.')
            for c in (b,a):
                items=info[str(c)][:FEEDBACK]
                clue=', '.join(v['text']+' ('+str(v['count'])+')'for v in items)
                lines.append('Words overrepresented for "'+SPEC[t]['classes'][c]+'": '+clue)
    lines.append('Write a literal archive search for ONE informative exception or event. List up to six '
        'alternative short phrases likely to occur verbatim in the original reports. Include synonyms or '
        'professional shorthand. Use only English words, one to four per phrase, separated by commas. '
        'No dates, symbols, explanation, outcome, or place names. If no plausible precursor, just STOP.')
    return '\n'.join(lines)


@lru_cache(1)
def prompts():
    return {t:{pair(a,b)+'/'+goal:{v:ask(t,a,b,goal,v)for v in TREATMENTS}
           for a,b in cases(t)for goal in EVENTS}for t in TASKS}


def parse(text):
    # Literals only. A generated token is never an operator or a part of SQL.
    text=normalized(text).strip(chr(96)+' .').lower()
    if text=='stop':return 'stop',()
    if not text or len(text)>384:return 'invalid',()
    seen=[]
    for part in re.split(r'[,;|]+',text):
        q=normalized(part.strip(' \t."\''+chr(96)).replace('-',' '))
        if not re.fullmatch('[a-z]{1,24}(?: [a-z]{1,24}){0,3}',q):continue
        if q in ('stop','none','or','and','not')or len(q)<2:continue
        if q not in seen:seen.append(q)
        if len(seen)==K:break
    return ('search',tuple(seen))if seen else ('invalid',())


def config():
    return dict(program=sha(Path(__file__)),past=sha(INDEX),model=REVISION,seed=SEED,
       roles=list(TREATMENTS),goals=EVENTS,words=MAX_WORDS,size=K,feedback=FEEDBACK,top_p=1.,
       temperature=0.,tokens=LIMIT,system=digest(SYSTEM),helpers=[sha(Path(m.__file__))for m in
             (value_leads,value_seek,value_recipe)])


@lru_cache(1)
def written():return verify(DEST,prompts(),config())


def record():
    q=written();out=DEST.with_suffix('.csv');p=HOME/'parsed.json'
    if p.exists():
        r=read(p)
        assert sha(DEST)==r['input']and sha(out)==r['table']
        return
    rows=[]
    for t in TASKS:
        for key,items in q[t].items():
            for v,text in items.items():
                flag,terms=parse(text)
                rows.append(dict(task=t,condition=key,channel=v,status=flag,n=len(terms),query=', '.join(terms)))
    m=Counter(a['status']for a in rows)
    publish(p,dict(input=sha(DEST),counts=m,table=table(out,rows),utc=utc()))
    print(utc(),len(rows),m)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('step',choices=('prepare','write','parse'))
    p.add_argument('--physical',type=int,choices=(0,1));a=p.parse_args()
    if a.step=='prepare':
        k=prompts();print(utc(),len(request(k)[0]),'independent prompts')
    elif a.step=='write':
        # Mapping on ustc is physical 0/1 on logical CUDA 2/3. Shared writer checks actual RTX 3090.
        write(DEST,config(),prompts(),a.physical)
        record()
    else:record()
