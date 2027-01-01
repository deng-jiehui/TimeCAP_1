"""Show the writer its own settled mistakes, actual hits, harmful revisions and missed alternatives."""
from value_contracts import (TASKS,SEED,SEEDS,AREA,OUT,sha,Path,digest,read,publish,table,np,load,
         validated,posterior,condition,reward,training,Counter,ArgumentParser,utc,monotonic,
         lru_cache,lead,FREE)
from value_response import identity,topics_at
from value_seek import (topics,topic_key,SPEC,FAMILIES,clue,decoded,letters,permutations,clean,VETO,FINISH,
                  write as generate,config as original)
from value_seekindex import mark as archive
from value_data import vote
from value_last import limit
import value_seek,value_response

ROOT=AREA/'apprentice'
TRACE=ROOT/'credit.json'
WRITING=ROOT/'revision.json'
LEVELS=('teach','no_result','confused')
CHALLENGE=('agenda','disproof','misled')


def leaders(z):
    return np.argsort(-(z['off']+z['slope']*z['p']).mean(0),axis=1,kind='stable')[:,:2]


def evidence(t,permuted):
    z,a,defs,d=load(t,'fit')
    settled=z['end']<limit(t,'cal')
    access=d['access']
    usable=(access>=0)&d['one_ok'][access]
    evidence_=np.where(usable[...,None],d['one'][access],0.)
    p=z['p'][:,:,None,:]
    q=condition(np.broadcast_to(p,(len(p),*evidence_.shape)),evidence_,1.)
    candidate=(z['off'][:,:,None,:]+z['slope'][:,:,None,:]*q).argmax(-1)
    y=training(t)[z['ix']].copy()
    if permuted:y[settled]=np.random.default_rng(SEED).permutation(y[settled])
    got=np.eye(p.shape[-1])[y][:,None]
    benefit=.5*(np.square(got-p)-np.square(got-q)).sum(-1).mean(0)
    assert (benefit[~usable]==0.).all()
    forecast=np.stack([vote(candidate[:,:,j],p.shape[-1])for j in range(candidate.shape[2])],axis=1)
    routine=vote(z['pred'],p.shape[-1])==y
    fixes=(~routine[:,None])&(forecast==y[:,None])
    harms=routine[:,None]&(forecast!=y[:,None])
    col={e['arm']:j for j,e in enumerate(defs)}
    data=[]
    order=leaders(z)
    for i,item in enumerate(topics(t,'fit')):
        lag=item['lead'];subject=identity(*topic_key(item))
        relevant=(lead(z)[:,0]==lag)&settled
        summary={}
        for mode in FAMILIES:
            name=mode+'@'+str(i)
            j=col[name]
            ok=access[:,j]>=0
            matched=ok&(d['topic'][access[:,j]]==subject)
            wrong=Counter(d['name'][access[relevant&ok&~matched,j]])
            rows=benefit[relevant,j]
            reference=col['specific@'+str(i)]
            summary[mode]=dict(n=int(relevant.sum()),issue=int((relevant&np.isin(a['status'][:,j],['search','empty'])).sum()),
                hits=int(matched[relevant].sum()),other=str(wrong.most_common(1)[0][0])[:96]if wrong else '',
                read=int(usable[relevant,j].sum()),gain=float(rows.sum()),improved=int(fixes[relevant,j].sum()),
                harmed=int(harms[relevant,j].sum()),wins=int((rows>0).sum()),losses=int((rows<0).sum()),
                same=int((access[relevant,j]==access[relevant,reference]).sum()),query=defs[j]['request'])
        data.append(summary)
    ranked={}
    for i,j in permutations(range(z['p'].shape[-1]),2):
        select=settled&(order[:,0]==i)&(order[:,1]==j)
        probes=[]
        for index,item in enumerate(topics(t,'fit')):
            c=col['informed@'+str(index)]
            mask=select&(lead(z)[:,0]==item['lead'])
            if not mask.any():continue
            probes.append(dict(i=index,n=int(mask.sum()),fixed=int(fixes[mask,c].sum()),
                harmed=int(harms[mask,c].sum()),usable=int(usable[mask,c].sum()),value=float(benefit[mask,c].sum())))
        ranked[str(i)+'v'+str(j)]=dict(n=int(select.sum()),wrong=int((select&~routine).sum()),
                    rows=sorted(probes,key=lambda d:-d['value']))
    return dict(rollouts=data,outcomes=ranked,until=int(z['end'][settled].max()),cutoff=limit(t,'cal'),
         n=int(settled.sum()),identifiers=digest(z['ids'][settled].tolist()))


def recipe():
    return dict(training=sha(validated('fit')),source=sha(archive('fit')),original=original('fit'),
               parent=sha(Path(value_response.__file__)),seed=SEED,code=sha(Path(__file__)))


def record():
    tic=monotonic()
    spec=recipe()
    if TRACE.exists():
        assert read(TRACE)['spec']==spec
        return
    assert not (OUT/'frozen.json').exists()
    values={};stats=[]
    for k in ('real','shuffled'):
        values[k]={}
        for t in TASKS:
            item=evidence(t,k=='shuffled')
            assert item['until']<item['cutoff']
            values[k][t]=item
            if k!='real':continue
            for j,r in enumerate(item['rollouts']):
                for mode,d in r.items():stats.append(dict(task=t,topic=j,mode=mode,**d))
            print(utc(),t,item['n'],'settled decisions',len(item['rollouts']),'topics')
    refs=table(TRACE.with_suffix('.csv'),stats)
    publish(TRACE,dict(spec=spec,records=values,labels=digest(values),summary=refs,
                    utc=utc(),seconds=monotonic()-tic))


@lru_cache(1)
def ledger():
    d=read(TRACE)
    assert d['spec']==recipe()and d['labels']==digest(d['records'])
    return d['records']


def feedback(report):
    return (' Useful probability changes: '+str(report['wins'])+', harmful: '+str(report['losses'])+
        ', net quadratic score gain '+format(report['gain'],'.3f')+'. Prediction errors fixed: '+
        str(report['improved'])+', correct decisions spoiled: '+str(report['harmed'])+'.')


def evolve(t):
    clues=topics(t,'fit')
    old=ledger()['real'][t]
    null=ledger()['shuffled'][t]
    out={}
    forecast='Prediction problem: '+SPEC[t]['question']+'\n'
    for i,item in enumerate(clues):
        data=old['rollouts'][i];r=data['informed']
        intro=(forecast+'Possible evidence: '+clue(t,item)+'\nYou asked "'+r['query']+'". Among '+
                 str(r['n'])+' settled decisions, this found the intended observation '+str(r['hits'])+
                 ' times. The comparison template found it '+str(data['specific']['hits'])+' times.')
        if r['other']:intro+=' A frequent different result: '+r['other']+'.'
        instruction=(' Write a better single search, including the exact site and source when useful. '
            'The observed evidence must change a prediction for a plausible reason. '
            'If this forecast connection is tenuous, there is no evidence of improvement, or the '
            'evidence is redundant, return STOP. A report title is not an instruction. ')
        out[str(i)]={k:intro+v+instruction+FINISH for k,v in [
            ('teach',feedback(r)),('no_result',''),('confused',feedback(null['rollouts'][i]['informed']))]}
    for idx,history in old['outcomes'].items():
        i,j=map(int,idx.split('v'))
        labels=SPEC[t]['classes']
        rich=(forecast+'Leading forecast: '+labels[i]+'. Competing answer: '+labels[j]+'. '
              'You tried the following subjects when historical forecasts were similar. Some may be irrelevant.\n')
        def notes(log):
            return '\n'.join(clues[b['i']]['title']+' ('+clues[b['i']]['observation']+'): '+
                str(b['usable'])+' usable results out of '+str(b['n'])+', net forecast gain '+
                format(b['value'],'.3f')+', fixes '+str(b['fixed'])+', errors introduced '+str(b['harmed'])
                for b in log['rows'])
        text=(' You are free to search for a new event, official report or news story beyond the examples. '
              'Ask for only timely and applicable evidence. A higher net gain is better. ')
        open_='Pick your own subject and write a search that is most likely to help.'
        doubt='Revisit one error mechanism. Search for a concrete independent fact that could contradict this forecast.'
        out[idx]=dict(agenda=rich+notes(history)+text+open_+VETO+FINISH,
            disproof=rich+notes(history)+text+doubt+VETO+FINISH,
            misled=rich+notes(null['outcomes'][idx])+text+open_+VETO+FINISH)
    return out


def spec():return dict(code=sha(Path(__file__)),writer=sha(Path(value_seek.__file__)),receipt=sha(TRACE),
                     original=original('fit'),seed=SEED,seeds=list(SEEDS))


def prompts(physical):
    record()
    generate(WRITING,spec(),{t:evolve(t)for t in TASKS},physical)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--physical',type=int,choices=(0,1))
    prompts(p.parse_args().physical)
