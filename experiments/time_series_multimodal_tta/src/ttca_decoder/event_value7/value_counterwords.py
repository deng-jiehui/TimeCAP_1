"""Teach two rival searches with matched settled mistakes, then paraphrase independently of the feedback."""
from value_topicviews import (SEED,SEEDS,SPEC,TASKS,OUT,Path,sha,digest,read,publish,table,np,training,monotonic,
    utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY,state,history,controls,posterior,normal,
    residual,informative,strict,freeze,result,pick,snapshot,review_calibration,absent,delivery,vote,stats,metrics,
    good,re,SPACE,FIND,ISSUE,book,DESK,CROWD,press,layout,connection,tokenized,lexical,open_terms,word_index,
    scope,match,SOCIAL,RELEASES,SETUP,write,w,REVISION,SYSTEM,LIMIT,request,decode,benchmark,USUAL,PLAIN,
    HEADER_ONLY,zeros,FIELDS,clean_terms,stemming,records,csr_matrix,sha256,STAMP)
from value_actionloss import (TRAIN,PHASES,CLOSE,UNIT,MAXIMUM,EPSILON,training_log,mark as payoff,infer,evaluate)
import value_topicviews,value_actionloss,value_speechbank,value_streamtext
from scipy.optimize import linear_sum_assignment
from scipy.special import softmax
from itertools import product,chain
from value_specimens import (AREA,PROOF,FIELDSHOWN,COST,SAMPLES,DISAGREE,GROUPS,SERVICE,PANEL,EARLY,
     MAXIMUM_AGE,selection,params,documents)
import value_specimens,value_seek

TOLD='teaching'
BLIND='common'
PLACEBO='shifted'
LITERAL='ranked'
ASSISTED=(TOLD,BLIND,PLACEBO)
EXPERIMENT=ASSISTED+(LITERAL,)
SIDES=('up','down')
CITE={
 'discussion':'regional area forecast discussions',
 'zone':'local detailed zone outlooks',
 'taf':'airport weather forecasts, decoded TAF',
 'HWO':'hazardous weather outlooks',
 'LSR':'local storm reports',
 'NOW':'short term weather forecasts',
 'news':'published news stories',
 'flu':'US public influenza reports',
 'statement':'policy statements',
 'board_press':'US central bank press releases',
 'board_speeches':'US central bank speeches',
 'monetary':'issued monetary policy reports'
}
COUNT=5
TERMS=12
REMARKS=('This is query planning, not a request to predict. Propose one observable development '
         'which could recur in this source BEFORE the deadline, not a reference to the outcome itself. '
         'Exclude historical names and dates. Prefer a specific, plausible mechanism; '
         'ignore accidental associations in the examples. Output only the search subject in three to six '
         'English words or STOP if there is no credible connection.')
REWRITE=('Express this exact search subject as 3 to 6 different index terms a person reading this source '
         'might actually find. Synonyms and abbreviations are useful. Use plain English words separated by '
         'spaces. No dates, punctuation, function words, prediction, explanation or sentence. You may return STOP.')


@lru_cache(1)
def previous():
    log=read(PROOF)
    assert log['spec']==params()
    for b in log['examples'].values():
        if not b['negative']:assert b['settled']<b['start']
    return log['examples']


def citation(name):
    if name==PANEL:return 'short messages about a US equity index ETF by traders on a stock forum'
    assert name.startswith(SERVICE)
    code=name[len(SERVICE):]
    return CITE.get(code,code)


def agree(t,r,k):
    cls=SPEC[t]['classes'];a=r['side']
    pieces=[v for j,v in enumerate(cls)if (j==a)==(k==SIDES[0])]
    return ' or '.join(pieces)


def words(terms,n=TERMS):return ' '.join(o[0]for o in terms[:n])


def cues(r,kind,k):
    if kind==BLIND:return 'Some terms that occur in this archive: '+words(r[BLIND])+'.'
    other=SIDES[1-SIDES.index(k)]
    return ('Past episodes with similar forecasts but opposite outcomes were paired. '
        'Terms more frequent before the indicated class: '+words(r[kind][k])+
        '. Terms more frequent before alternatives: '+words(r[kind][other])+'.')


def planning(t,r,kind,k):
    return '\n'.join(('Problem: '+SPEC[t]['question'],'Searchable archive: '+citation(r['service']),
       'Suppose our old forecast underestimated the chance of "'+agree(t,r,k)+'".',
       cues(r,kind,k),REMARKS))


def writing(r,subject):
    return '\n'.join(('Searchable archive: '+citation(r['service']),
            'Past archive vocabulary: '+words(r[BLIND]),'Search subject: '+subject,REWRITE))


def ticket(k):return AREA/(k+'.json')


@lru_cache(2)
def jobs(k):
    earlier={}if k==ISSUE else answers(ISSUE)
    plans={t:{}for t in TASKS}
    for t,info in previous().items():
        for j,r in enumerate(info['rows']):
            pairs={}
            for kind,side in product(ASSISTED,SIDES):
                key=kind+'_'+side
                if k==ISSUE:pairs[key]=planning(t,r,kind,side)
                else:
                    status,subject=earlier[t][str(j)][key]
                    if status=='search':pairs[key]=writing(r,subject)
            plans[t][str(j)]=pairs
    return plans


def conditions(k):
    return dict(seed=SEED,seeds=list(SEEDS),code=sha(Path(__file__)),training=sha(PROOF),
         generator=sha(Path(value_seek.__file__)),model=REVISION,temperature=0.,top_p=1.,limit=LIMIT,
         system=digest(SYSTEM),stage=k,subjects=sha(ticket(ISSUE))if k!=ISSUE else None)


@lru_cache(2)
def answers(k):
    raw=decode(ticket(k),jobs(k),conditions(k))
    return {t:{idx:{a:w.decode(text)for a,text in group.items()}for idx,group in plans.items()}
             for t,plans in raw.items()}


def entries(t):
    proposals=answers(ISSUE)[t];rewrites=answers(FIND)[t]
    for j,r in enumerate(previous()[t]['rows']):
        for kind in EXPERIMENT:
            out=dict(side=r['side'],channel=r['service'],j=j,style=kind)
            for stage in [ISSUE,FIND]:
                for h in SIDES:
                    key=kind+'_'+h
                    if kind==LITERAL:
                        text=words(r[TOLD][h],COUNT);status='search'
                    else:
                        sel=proposals if stage==ISSUE else rewrites
                        status,text=sel[str(j)].get(key,('unavailable',''))
                    out[stage+'_'+h]=text if status=='search'else ''
            yield out


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('kind',choices=(ISSUE,FIND))
    p.add_argument('--physical',type=int,choices=(0,1));p.add_argument('--inspect',action='store_true')
    a=p.parse_args()
    plan=jobs(a.kind)
    print(utc(),a.kind,len(request(plan)[0]),'distinct requests')
    if not a.inspect:
        write(ticket(a.kind),conditions(a.kind),plan,a.physical)
        if ticket(a.kind).is_file():print(utc(),read(ticket(a.kind))['counts'])
