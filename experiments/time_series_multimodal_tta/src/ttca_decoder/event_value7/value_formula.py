"""Small numerical query language. Interpret a whitelist of data operations without executing model code."""
import ast
import re
import warnings
from functools import lru_cache
import numpy as np

STAT=('mean','sum','max','min','first','last','std','rms','change')
ELEMENT=('abs','pos','fill')
OPS={ast.Add:np.add, ast.Sub:np.subtract, ast.Mult:np.multiply, ast.Div:np.divide}
EPS=1.e-10


def clean(s):
    return s.strip().lower().strip(chr(96)+' \t\n')


def compile_node(x,columns):
    if isinstance(x,ast.Name)and x.id in columns:return ('field',x.id)
    if isinstance(x,ast.Constant)and type(x.value)in (int,float) and abs(x.value)<=1000:return ('number',float(x.value))
    if isinstance(x,ast.UnaryOp)and isinstance(x.op,ast.USub):return ('minus',compile_node(x.operand,columns))
    if isinstance(x,ast.BinOp)and type(x.op)in OPS:
        return ('binary',type(x.op),compile_node(x.left,columns),compile_node(x.right,columns))
    if isinstance(x,ast.Call)and isinstance(x.func,ast.Name)and not x.keywords:
        code=x.func.id
        if code in STAT+ELEMENT and len(x.args)==(2 if code=='fill'else 1):
            return (code,*(compile_node(v,columns)for v in x.args))
    raise ValueError('unsupported operation')


@lru_cache(8192)
def plan(raw,columns):
    text=clean(raw)
    if text=='stop':return 'stop',None
    if not text or len(text)>192 or not re.fullmatch(r'[a-z0-9_(),.+*/\s-]+',text):return 'format',None
    try:
        node=ast.parse(text,mode='eval')
        walk=list(ast.walk(node))
        if len(walk)>96 or not any(isinstance(x,ast.Name)and x.id in columns for x in walk):return 'format',None
        return ast.unparse(node),compile_node(node.body,columns)
    except (SyntaxError,ValueError,RecursionError):return 'format',None


def compute(plan_,data,inside):
    operation=plan_[0]
    n,width=inside.shape
    if operation=='field':return np.where(inside,data[plan_[1]],np.nan)
    if operation=='number':return np.full((n,1),plan_[1],float)
    if operation=='binary':
        _,op,a,b=plan_
        x,y=compute(a,data,inside),compute(b,data,inside)
        if op==ast.Div:y=np.where(abs(y)>EPS,y,np.nan)
        result=OPS[op](x,y)
        return np.where(np.isfinite(result),result,np.nan)
    arg=compute(plan_[1],data,inside)
    if operation=='abs':return np.abs(arg)
    if operation=='pos':return np.maximum(0.,arg)
    if operation=='minus':return -arg
    if operation=='fill':
        b=compute(plan_[2],data,inside)
        v=np.where(np.isfinite(arg),arg,b)
        return np.where(inside,v,np.nan)if v.shape[1]>1 else v
    if operation in ('first','last','change'):
        first=arg[np.arange(n),np.argmax(inside,axis=1)if arg.shape[1]>1 else 0]
        end=arg[:,-1]
        out={'first':first,'last':end,'change':end-first}[operation]
    elif operation=='rms':out=np.sqrt(np.nanmean(np.square(arg),axis=1))
    elif operation in STAT:out=getattr(np,'nan'+operation)(arg,axis=1)
    else:raise ValueError('unknown')
    return np.where(np.isfinite(arg).any(1)&inside.any(1),out,np.nan)[:,None]


def run(raw,fields,inside):
    text,program=plan(raw,tuple(fields))
    if program is None:return text,None
    assert inside.ndim==2 and inside.dtype==bool
    with np.errstate(all='ignore'),warnings.catch_warnings():
        warnings.filterwarnings('ignore',category=RuntimeWarning)
        x=compute(program,fields,inside)
    if x.shape!=(len(inside),1):return 'vector',None
    y=x[:,0]
    return text,np.where(np.isfinite(y)&(abs(y)<1.e8)&inside.any(1),y,np.nan)
