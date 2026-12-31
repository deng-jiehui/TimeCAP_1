"""Reported market changes at a strictly earlier timestamp. Reuse annual files, never fetch another copy."""
from value_marketwire import (MARKETS,VOLATILITY,MINUTE,settings,instrument,quotes,options,times,
     OUT,Path,sha,utc,monotonic,digest,np,read,publish,save_npz,lru_cache,DAY,ArgumentParser)
import value_marketwire

STORE=OUT/'archive/intraday'
# Public timestamp of the last eligible measurement must be strictly before that of the query.
HOLD=MINUTE
SYMBOLS=tuple(MARKETS)+tuple(VOLATILITY)


def contract(key):
    return dict(code=sha(Path(__file__)),release=sha(Path(value_marketwire.__file__)),symbol=settings(key),
              early_seconds=HOLD)


def flag(key):return STORE/(key+'.json')


def compile_tape(selected):
    t=times()
    start=monotonic()
    for key in selected:
        cfg=contract(key)
        f=flag(key)
        product=f.with_suffix('.npz')
        if f.exists():
            assert read(f)['spec']==cfg and read(f)['signature']==sha(product)
            continue
        assert not (OUT/'frozen.json').exists()
        wide=instrument(key)
        np.testing.assert_array_equal(wide['clock'],t)
        # The previous study admits quotes available exactly at t. Re-read the affected timestamps only.
        mask=(wide['when']==t)
        if mask.any():
            extra,when=(quotes if key in MARKETS else options)(key,t[mask]-HOLD)
            x=wide['x'].copy()
            arrivals=wide['when'].copy()
            x[mask]=extra
            arrivals[mask]=when
        else:x,arrivals=wide['x'],wide['when']
        assert (arrivals<t).all() and np.array_equal(arrivals>0,np.isfinite(x).any(1))
        sig=save_npz(product,x=x,fields=wide['fields'],clock=t,when=arrivals)
        publish(f,dict(spec=cfg,signature=sig,n=int((arrivals>0).sum()),realigned=int(mask.sum()),utc=utc(),
                    cumulative_seconds=monotonic()-start))
        print(utc(),key,int(mask.sum()),int((arrivals>0).sum()),round(monotonic()-start,1),flush=True)


@lru_cache(16)
def aligned(key):
    f=flag(key);meta=read(f)
    assert meta['spec']==contract(key) and meta['signature']==sha(f.with_suffix('.npz'))
    with np.load(f.with_suffix('.npz'),allow_pickle=False)as z:return dict(z)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--keys',nargs='+',choices=SYMBOLS,default=SYMBOLS)
    compile_tape(parser.parse_args().keys)
