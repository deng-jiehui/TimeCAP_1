"""Bounded read-only aggregation of a dated relation. No generated string is evaluated as code."""
from dataclasses import dataclass
from functools import lru_cache
import operator,re
import numpy as np
from value_eventjoin import get,news,COLUMNS,PAPER
from value_data import data

AGG=('rate','mean','max','min','range','std')
CMP={'<':operator.lt,'>':operator.gt,'<=':operator.le,'>=':operator.ge,'=':operator.eq,'!=':operator.ne}
LIMIT=3
TERM=re.compile(r'@[a-z][a-z0-9]{1,31}')
NAME=r'@?[a-z][a-z0-9]*'
NUM=r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)'
CLAUSE=re.compile(r'('+NAME+r')\s*(<=|>=|!=|==|=|<|>)\s*('+NUM+'|'+NAME+r')')


@dataclass(frozen=True)
class Query:
    kind:str
    op:str
    field:str
    conditions:tuple
    conjunction:str

    def words(self):
        values={self.field}
        for name,_,v in self.conditions:
            values.add(name)
            if isinstance(v,str):values.add(v)
        return tuple(sorted(values-{''}))

    def text(self):
        a=self.op+' '+self.field if self.field else self.op
        if self.conditions and self.field:a+=' if'
        if self.conditions:a+=' '+(' '+self.conjunction+' ').join(
              u+op+(w if isinstance(w,str)else format(w,'.12g'))for u,op,w in self.conditions)
        return a


def parse(k,raw):
    if not isinstance(raw,str)or k not in COLUMNS:return
    s=raw.lower().strip().strip('\x60').strip()
    if not s or len(s)>260 or '\n'in s:return
    s=re.sub(r'^(?:query|search):\s*','',s).replace('≥','>=').replace('≤','<=')
    s=s.removesuffix('.').replace(' where ',' if ').replace('&&',' and ').replace('||',' or ')
    g=s.split(maxsplit=1)
    if len(g)!=2 or g[0]not in AGG:return
    op,tail=g
    def valid(x):return x in COLUMNS[k]or k==PAPER and TERM.fullmatch(x)
    if op=='rate':
        tail=tail.removeprefix('if ')
        if not tail:return
        field=''
    else:
        a=re.split(r'\s+if\s+',tail)
        if len(a)>2 or not valid(a[0]):return
        field=a[0];tail=''if len(a)==1 else a[1]
    conditions=[];binary='and'
    if tail:
        parts=re.split(r'\s+(or|and)\s+',tail)
        words=set(parts[1::2])
        if len(words)>1 or len(parts)>2*LIMIT-1:return
        if words:binary=next(iter(words))
        for fragment in parts[::2]:
            m=CLAUSE.fullmatch(fragment.strip())
            if not m or not valid(m[1]):return
            left,symbol,y=m.groups();symbol='='if symbol=='=='else symbol
            if re.fullmatch(NUM,y):
                right=float(y)
                if not np.isfinite(right)or abs(right)>1.e8 or len(y)>12:return
            elif valid(y)and y!=left:right=y
            else:return
            conditions.append((left,symbol,right))
    return Query(k,op,field,tuple(conditions),binary)


@lru_cache(128)
def keyword(name):
    d=news();n=d['postings'].shape[0]
    j=d['terms'].get(name[1:])
    if j is None:return np.zeros(n)
    return d['postings'][:,j].toarray().ravel().astype(float)


def field(rows,k,name):
    if name.startswith('@'):
        assert k==PAPER
        return keyword(name)[rows['position']]
    return rows['x'][:,COLUMNS[k].index(name)]


def mask(rows,query):
    def get_(f):return field(rows,query.kind,f)
    n=len(rows['row'])
    column=get_(query.field)if query.field else np.ones(n)
    measured=np.isfinite(column)
    tests=[]
    for a,op,b in query.conditions:
        x=get_(a);y=get_(b)if isinstance(b,str)else b
        measured&=np.isfinite(x)&np.isfinite(y)
        tests.append(CMP[op](x,y))
    if not tests:hit=measured
    elif query.conjunction=='and':hit=measured&np.logical_and.reduce(tests)
    else:hit=measured&np.logical_or.reduce(tests)
    return column,measured,hit


def aggregate(n,ids,values,observed,hit,op):
    assert op in AGG and np.all(observed[hit])
    groups=np.bincount(ids,minlength=n)
    support=np.bincount(ids[observed],minlength=n)
    ix=ids[hit];v=values[hit]
    matched=np.bincount(ix,minlength=n)
    def total(a):return np.bincount(ix,weights=a,minlength=n)
    if op=='rate':
        # A verified zero in a covered relation counts. No rows or unknowns alone never count as zero.
        x=matched/np.maximum(support,1)
        x[support==0]=np.nan
    else:
        if op in ('mean','std'):
            x=total(v)/np.maximum(matched,1)
            if op=='std':x=np.sqrt(total((v-x[ix])**2)/np.maximum(matched,1))
        else:
            low=np.full(n,np.inf);high=-low.copy()
            np.maximum.at(high,ix,v);np.minimum.at(low,ix,v)
            x={'min':low,'max':high,'range':high-low}[op]
        x[matched<(2 if op in ('std','range')else 1)]=np.nan
    assert np.all(np.isnan(x)|np.isfinite(x))
    return dict(value=x,available=groups,complete=support,matched=matched)


def execute(t,q,delay=0):
    r=get(t,q.kind,delay)
    n=len(data(t)['times'])
    if r is None:return dict(value=np.full(n,np.nan),available=np.zeros(n,int),
                    complete=np.zeros(n,int),matched=np.zeros(n,int))
    return aggregate(n,r['row'],*mask(r,q),q.op)
