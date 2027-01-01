"""Resume a pinned public download when the metadata server and CDN need different connections."""
from value_crossmarket import (ArgumentParser,STORE,LOCK_EX,LOCK_NB,requests,flock,collect,DERIVATIVES,
    FUNDS,GROUPS,INDEX,URL,urlparse)
from contextlib import ExitStack


class Split:
    def __init__(self,stack):
        self.service=stack.enter_context(requests.Session())
        self.blob=stack.enter_context(requests.Session())
        self.blob.trust_env=False

    def get(self,url,**kwargs):
        if url.startswith((INDEX,URL)):return self.service.get(url,**kwargs)
        assert urlparse(url).scheme=='https' and urlparse(url).hostname.endswith(('.hf.co','.huggingface.co'))
        return self.blob.get(url,**kwargs)


def fetch(keys):
    STORE.mkdir(parents=True,exist_ok=True,mode=0o700)
    with (STORE/'index.lock').open('a')as mutex,ExitStack()as stack:
        flock(mutex,LOCK_EX|LOCK_NB)
        client=Split(stack)
        for key in keys:collect(client,key,False)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('keys',nargs='+',choices=(*DERIVATIVES,*FUNDS))
    fetch(p.parse_args().keys)
