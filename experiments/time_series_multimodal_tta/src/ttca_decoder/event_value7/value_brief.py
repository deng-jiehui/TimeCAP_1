"""Time-indexed publisher views, not task decisions. The full raw document remains in its source archive."""
from value_data import DAY
from value_archive import signature,split_body
from replay_data import stamp,digest,clean
from datetime import datetime,timezone
from collections import defaultdict
import re

# Published legends. Do not map precipitation to a rain outcome or infer absence from an omitted group.
PFM_HELP='https://www.weather.gov/lwx/readrdf'
TAF_HELP='https://aviationweather.gov/help/data/'
UNITS={'POP 12HR':'precipitation probability (%)','QPF 12HR':'precipitation amount (inch)',
       'TEMP':'temperature (F)','DEWPT':'dew point (F)','RH':'relative humidity (%)',
       'WIND SPD':'wind speed (mph)','CLOUDS':'cloud cover'}
LABELS={'RAIN SHWRS':'rain showers','TSTMS':'thunderstorms','FRZNG RAIN':'freezing rain',
        'FRZNG DRZL':'freezing drizzle','SNOWSHWRS':'snow showers'}
CODES={'S':'slight chance','C':'chance','L':'likely','D':'definite','O':'occasional','IS':'isolated',
       'SC':'scattered','NM':'numerous','WD':'widespread','AR':'areas'}
PHENOMENA={'DZ':'drizzle','RA':'rain','SN':'snow','SG':'snow grains','IC':'ice crystals','PL':'ice pellets',
           'GR':'hail','GS':'small hail','UP':'unknown precipitation','BR':'mist','FG':'fog','FU':'smoke',
           'VA':'volcanic ash','DU':'dust','SA':'sand','HZ':'haze','PY':'spray','PO':'dust whirls',
           'SQ':'squalls','FC':'funnel cloud','SS':'sandstorm','DS':'duststorm'}
DESCRIPTORS={'MI':'shallow','BC':'patches','PR':'partial','DR':'low drifting','BL':'blowing','SH':'showers',
             'TS':'thunderstorm','FZ':'freezing'}
INTENSITY={'+':'heavy','-':'light','VC':'vicinity'}


def overlaps(r,s):
    return s['start']<r['end'] and s['end']>r['start']


def interval(a,b):
    return datetime.fromtimestamp(a,timezone.utc).strftime('%m-%d %H:%M')+' to '+datetime.fromtimestamp(
          b,timezone.utc).strftime('%m-%d %H:%M')


def point(r,d):
    periods=defaultdict(list);scalars=defaultdict(list)
    for a in d['spans']:
        if not overlaps(r,a):continue
        field=a['field'];v=a['token']
        key=(a['start'],a['end'])
        if field.endswith('12HR'):
            periods[key].append(UNITS[field]+' '+v)
        elif field in UNITS:scalars[field].append(v)
        else:periods[key].append(LABELS.get(field,field.lower())+' '+CODES.get(v,v))
    if not periods:return ''
    parts=['Point outlook. Periods in UTC. Precipitation includes both liquid and frozen forms.']
    for (start,end),items in sorted(periods.items(),key=lambda a:(a[0][0]-a[0][1],a[0])):
        parts.append(interval(start,end)+': '+', '.join(items)+'.')
    for key,vals in scalars.items():
        parts.append(UNITS[key]+' in three-hour sequence: '+', '.join(vals)+'.')
    return '\n'.join(parts)


def taf_token(token):
    if token=='NSW':return 'no significant weather'
    s=token
    groups=[]
    for choices in (INTENSITY,DESCRIPTORS):
        k=next((k for k in choices if s.startswith(k)),None)
        if k:
            groups.append(choices[k]);s=s[len(k):]
    if len(s)%2 or len(s)>6 or (not s and token not in ('TS','VCTS','VCSH')):return ''
    for j in range(0,len(s),2):
        if s[j:j+2]not in PHENOMENA:return ''
        groups.append(PHENOMENA[s[j:j+2]])
    return ' '.join(groups)


def aviation(r,d):
    spans=sorted(d['spans'],key=lambda a:a['start'])
    parts=[]
    for a in spans:
        start=a['start']
        end=a['end']
        if end is None and a['kind']=='Forecast':
            # Use only explicit validity or the next replacement. A missing terminal date is unknown.
            end=next((s['start']for s in spans if s['kind']=='Forecast' and s['start']>start),None)
        if end is None:
            if not r['start']<=start<r['end']:continue
            valid='from '+stamp(start)+' (end unspecified)'
        else:
            if not overlaps(r,dict(start=start,end=end)) or end<=start:continue
            valid=interval(start,end)+' UTC'
        raw=clean(a['text'])
        meaning=[v for token in raw.split()if (v:=taf_token(token))]
        words=' ['+', '.join(meaning)+']' if meaning else ''
        parts.append(valid+' '+a['kind']+' '+raw+words)
    return '\n'.join(parts)


def zone(r,d):
    return '\n'.join(interval(a['start'],a['end'])+' UTC '+a['text'] for a in d['spans'] if overlaps(r,a))


def bulletin(r,d):
    active=[a for a in d['spans']if overlaps(r,a)]
    if not active:return ''
    return '\n'.join('Advance notice only. '+stamp(a['start'])+' through '+stamp(a['end'])+
                          ' (exclusive). '+a['text'] for a in active)


ADAPTERS=dict(zone=zone,taf=aviation,point=point,announced=bulletin)


def brief(r,d):
    assert d['ts']<r['cut']<=r['start']
    raw=ADAPTERS[d['stream']](r,d)
    if not raw:return None
    # Single-message cap. Do not publish a truncated fact.
    parts=[]
    for ln in raw.splitlines():
        if len('\n'.join(parts+[ln]))<=1500:parts.append(ln)
    text='\n'.join(parts)
    if not text:return None
    key=digest([d['uid'],d['ts'],r['start'],r['end'],text])
    content=signature(text)
    included=[s for s in d['spans'] if s['end'] is not None and overlaps(r,s)]
    return dict(uid=key,issuer=d['issuer'],title=d['title'],body=text,ts=d['ts'],content=content,
             url=d['url'],stream=d['stream'],origin='validity',parent=d['uid'],raw=d['content'],
             ranges=list(split_body(text)),truncated=len(parts)<len(raw.splitlines()),
             explicit=len(included),interval=[r['start'],r['end']])
