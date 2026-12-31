"""Verify completed query vectors and their exact signed request list without loading any model."""
from pathlib import Path
from argparse import ArgumentParser
from replay_data import PARTS, SEED, sha, read
from replay_retrieve import before, query_mark, query_text, check_vectors
import replay_index
from replay_archive import MANIFEST


def verify_queries(part):
    mark = query_mark(part)
    metadata = read(mark)['spec']
    assert metadata['code'] == sha(Path(replay_index.__file__))
    assert metadata['parent'] == sha(MANIFEST) and metadata['seed'] == SEED
    assert metadata['model'] == replay_index.EMB.name and metadata['limit'] == replay_index.LIMIT
    assert metadata['training'] == before(part)
    vectors = check_vectors(query_text(part), mark)
    assert metadata['size'] == len(vectors)
    print('Reusing checked query index', part, len(vectors), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('part', choices=PARTS)
    verify_queries(parser.parse_args().part)
