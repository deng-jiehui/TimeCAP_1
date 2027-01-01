"""Write executable questions about an archive's field dictionary. No current values enter these prompts."""
from value_data import (OUT,Path,TASKS,SPEC,SEED,SEEDS,SETUP,read,sha,digest,utc,monotonic,
                        publish,table,Counter,np,ArgumentParser,lru_cache,defaultdict)
from value_seek import write,request,SYSTEM,REVISION,LIMIT
from value_sequences import (GUIDANCE,WEATHER,QUOTE,PUBLIC,VIEW,FIELD)
import value_seek,value_sequences

BASE=OUT/'recipes'
SCHEMAS={
    GUIDANCE:dict(pop='chance of precipitation at this hour',
        ice='probability of freezing type conditional on precipitation',
        snow='probability of snow type conditional on precipitation',
        liquid='liquid type is the likeliest conditional type, binary',
        measurable='chance of 0.01 inch or more over the preceding 6 hours, every sixth hour',
        wet='forecast precipitation occurring at this hour, binary',
        spread='dewpoint depression F',wind='wind speed',visibility='visibility category',
        ceiling='cloud ceiling category',temp='air temperature F'),
    WEATHER:dict(drops='rain or drizzle code',traces='wet including trace, binary',
        amount='observed precipitation inches',spread='dewpoint depression F',temp='temperature F',
        wind='wind speed knots',pressure='pressure mb',visibility='miles of visibility',
        clouds='low clouds',frozen='snow or freezing code'),
    QUOTE:dict(move='hourly log return, percent',vol='realized volatility, percent',
        high='maximum 5 minute gain, percent',low='minimum 5 minute return, percent',
        close='last 5 minute return, percent',breadth='share of positive 5 minute returns'),
    PUBLIC:dict(reading='published value, percent',age='days since the dated release')}
SOURCE={
    GUIDANCE:('a station guidance bulletin issued before the decision for all 24 hours of the target. '
              'Rain (including drizzle), freezing, and snow are exhaustive mutually exclusive types. '
              'The two conditional probabilities may be absent during the warm season.'),
    WEATHER:'hourly public airport observations in the previous 12 hours.',
    QUOTE:'12 hourly observations for a tradable instrument ending shortly before decision time.',
    PUBLIC:'a time series of up to 12 already published surveillance values, irregular report dates.'}
OPTIONS=(
    'Measure the closest direct proxy for the requested outcome.',
    'Construct the most useful interaction. Combine physically related quantities at each time, then aggregate.',
    'Remove confounding events that resemble the target but have the wrong type or meaning.',
    'Look for a short extreme that a typical value or a long average would overlook.',
    'Distinguish a sustained trend from a temporary extreme or a reversal.',
    'Combine two or more fields to isolate the direction of a change.',
    'Quantify the intensity or dispersion of a potential surprise, irrespective of direction.',
    'Propose a different formula that tracks a meaningful threshold or exception.',
)
SYNTAX=(
    'Create exactly one scalar query over a single bulletin, or STOP when the source is unrelated. '
    'All series run oldest to newest. Probabilities and shares run from 0 to 1, percent series are in points. '
    'Use only variable names listed here, numbers, parentheses, + - * / and these functions: '
    'mean(x), sum(x), max(x), min(x), first(x), last(x), std(x), rms(x), change(x) for last minus first, '
    'abs(x), pos(x) for positive part, fill(x,y) for replacing missing x with y. '
    'Missing values are ignored in aggregates. No comparisons, indexing or code. '
    'Return only a short expression, no explanation.')


def dictionary(g):
    return ', '.join(name+' = '+desc for name,desc in SCHEMAS[g].items())


def question(t,g,focus,observation=''):
    return ('Prediction question: '+SPEC[t]['question']+' The possible answers are '+
        ', '.join(SPEC[t]['classes'])+'.\nAvailable archive: '+SOURCE[g]+
        (' Each report concerns just one of: '+', '.join(FIELD)+'.'if g==PUBLIC else '')+
        '\nFields: '+dictionary(g)+'.\n'+observation+focus+'\n'+SYNTAX)


def prompts():
    return {t:{g:{str(j):question(t,g,idea)for j,idea in enumerate(OPTIONS)}for g in SCHEMAS}for t in TASKS}


def params():
    return dict(model=REVISION,temperature=0.,top_p=1.,limit=LIMIT,system=digest(SYSTEM),
           generator=sha(Path(value_seek.__file__)),seed=SEED,fields=SCHEMAS,code=sha(Path(__file__)),
           precheck=sha(SETUP),schema=sha(VIEW))


def submit(physical):
    assert sorted(read(SETUP)['eligible'])==sorted(TASKS)
    # All model loads go through hardware(), on ustc physical 0/1 map to logical 2/3.
    write(BASE/'original.json',params(),prompts(),physical)


def verify(file,plans,spec):
    x=read(file)
    work,index=request(plans)
    assert index==x['mapping'] and x['spec']==spec and set(work)==set(x['results'])
    return {t:{g:{k:x['results'][v]for k,v in row.items()}for g,row in cases.items()}for t,cases in index.items()}


@lru_cache(1)
def original():return verify(BASE/'original.json',prompts(),params())


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--physical',type=int,choices=(0,1),required=True)
    submit(parser.parse_args().physical)
