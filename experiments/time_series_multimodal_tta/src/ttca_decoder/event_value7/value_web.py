"""Optionally discover links from actual pre-search 9B proposals. No web snippet is ever scored."""
from value_data import (OUT,CACHE,TASKS,read,sha,Path,digest,utc,publish,ArgumentParser)
from value_writer import rows,file,TAGS
from value_archive import MARK,archive
from web_search import public_search
from datetime import datetime,timezone
import re,os
from getpass import getpass

DISCOVER=OUT/'discovery'


def public_words(raw):
    if not (3<=len(raw.split())<=24 and len(raw)<=210):return False
    if not re.fullmatch(r"[a-zA-Z0-9 &+%.,()'\-]+",raw):return False
    if re.search(r'\d{5}|password|token|credential|user.?name|secret|api.?key',raw,re.I):return False
    return True


def gap_queries(tag):
    bank=archive()['views']
    for r in rows('fit',tag):
        v=bank[r['id']]
        if v['items'] or r['status']!='search' or not public_words(r['query']):continue
        when=datetime.fromtimestamp(v['cut'],timezone.utc)
        words=r['query']+' '+when.strftime('%B %Y')
        yield dict(id=r['id'],cut=v['cut'],words=words,origin=r['key'])


def lookup(batch,token,limit,count=15):
    # Never send the original prompt, local IDs, model outputs beyond the public wording, or labels.
    distinct=list(dict.fromkeys(r['words'] for r in batch))
    if len(distinct)>limit:raise ValueError('explicit request bound exceeded')
    receipts={}
    for words in distinct:
        if not public_words(words):raise ValueError('unsafe wording')
        records=public_search(words,token,count)
        assert records['for_discovery_only'] and records['request']['query']==words
        receipts[words]=dict(sha=digest(records),https=len(records['results']))
    return receipts


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('--proposal',choices=TAGS,default=TAGS[0])
    cli.add_argument('--request-limit',type=int,default=0)
    cli.add_argument('--count',type=int,choices=range(1,51),default=15)
    args=cli.parse_args()
    batch=list(gap_queries(args.proposal))
    for r in batch:print(r['words'])
    if args.request_limit:
        assert 1<=args.request_limit<=10
        path=DISCOVER/(args.proposal+'.json')
        spec=dict(archive=sha(MARK),proposals=sha(file('fit',args.proposal)),batch=digest(batch),
                  source=sha(Path(__file__)),count=args.count)
        if path.exists():
            assert read(path)['spec']==spec
        elif batch:
            key=os.environ.get('DEEPSEEK_API_KEY') or getpass('Search credential (hidden): ')
            receipts=lookup(batch,key,args.request_limit,args.count)
            publish(path,dict(spec=spec,receipts=receipts,utc=utc(),scored_as_evidence=False))
            print('link candidates',sum(row['https']for row in receipts.values()))
