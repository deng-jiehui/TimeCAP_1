"""Greedy local reader for matched no-example and five-example TimeCAP queries."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import monotonic
from types import SimpleNamespace

from ground_reader import DEFAULT, MAPPING, TASKS, metadata, publish, sha

PROMPTS = Path(__file__).resolve().parents[1]/'run_timecap_faithful_incontext.py'
SEEDS = (2022, 2024, 2026)
FIELDS = ('ids', 'texts', 'tr', 'train_y', 'val', 'test', 'seeds', 'refs')
LEAD = dict(weather='The weather of the last', finance='The financial situation of the last',
            healthcare='The healthcare situation of the last')


def arr_hash(x):
    return sha256(repr((x.shape, x.dtype.str)).encode()+x.tobytes()).hexdigest()


def inputs(source):
    import numpy as np
    with np.load(source, allow_pickle=False) as z:
        a = {key: z[key] for key in FIELDS}
    d = SimpleNamespace(**a)
    q = np.r_[d.val, d.test]
    assert len(set(d.ids)) == len(d.ids) == len(d.texts)
    np.testing.assert_array_equal(np.r_[d.tr, q], np.arange(len(d.ids)))
    assert tuple(d.seeds) == SEEDS and d.refs.shape == (3, len(q), 5)
    assert np.isin(d.refs, d.tr).all() and len(d.train_y) == len(d.tr)
    assert (np.diff(np.sort(d.refs, axis=-1), axis=-1) > 0).all()
    return d, q, {k: arr_hash(v) for k, v in a.items()}


def user_message(template, bundle, pos, examples):
    user = template.build_user_prompt(bundle, int(pos), examples)
    # Keep the released descriptions and outcome words. Only the requested
    # response is changed to a single class token in both prompt conditions.
    body, instruction = user.rsplit('\n', 1)
    assert 'Respond' in instruction and 'provided examples' in instruction
    desc = LEAD[bundle.domain]
    if not examples:
        start = body.index('First, review')
        end = body.index(desc, start)
        body = body[:start].rstrip() + '\n\n' + body[end:]
        instruction = f'Predict the outcome of the current {bundle.domain} summary.'
    else:
        instruction = instruction.split(' Respond', 1)[0]
    assert body.count('Outcome #') == len(examples)
    options = ' / '.join(f'{a} = {b}' for a, b in zip('ABC', bundle.class_names))
    return body + '\n' + instruction + '\n' + options + '\nReply with exactly one letter.'


def iter_messages(ds, d, queries):
    """Yield (system, user), P3 for all queries then P4 grouped by training seed."""
    sys.path.insert(0, str(PROMPTS.parent))
    import run_timecap_faithful_incontext as template
    domain, target = ds.split('_')
    labels = getattr(template, domain.upper()+'_LABELS')
    indices = [int(i.rsplit('_', 1)[1]) for i in d.ids]
    assert all(name == ds+'_'+str(i) for name, i in zip(d.ids, indices))
    bundle = SimpleNamespace(domain=domain, target=target, indices=indices, class_names=labels,
                             window_size=24 if domain == 'weather' else 20,
                             summaries=dict(zip(indices, d.texts)))
    system = template.system_prompt(bundle)
    train = dict(zip(d.tr, d.train_y))
    assert all(0 <= y < len(labels) for y in train.values())
    for refs in (None, *d.refs):
        for i, q in enumerate(queries):
            examples = []
            if refs is not None:
                for rank, j in enumerate(refs[i], 1):
                    examples.append(dict(rank=rank, sample_index=indices[j], label_id=int(train[j]),
                                         summary=' '.join(d.texts[j].split())))
            user = user_message(template, bundle, q, examples)
            yield system, user


def prompts(ds, d, queries, tok):
    prompts, keys = {}, []
    for system, user in iter_messages(ds, d, queries):
        chat = [dict(role='system', content=system), dict(role='user', content=user)]
        rendered = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        digest = sha256(rendered.encode()).hexdigest()
        keys.append(digest)
        prompts.setdefault(digest, rendered)
    import run_timecap_faithful_incontext as template
    labels = getattr(template, ds.split('_')[0].upper()+'_LABELS')
    return labels, prompts, keys


def predict(ds, tok, net, labels, prompts, args):
    import numpy as np
    import torch
    tick = monotonic()
    letters = [tok.encode(c, add_special_tokens=False) for c in 'ABC'[:len(labels)]]
    if any(len(a) != 1 for a in letters):
        raise ValueError('Every class symbol must be a single token')
    classes = [a[0] for a in letters]
    pieces = tok(list(prompts.values()), add_special_tokens=False, truncation=False,
                 return_attention_mask=False)['input_ids']
    order = sorted(range(len(pieces)), key=lambda i: -len(pieces[i]))
    longest = len(pieces[order[0]])
    if longest+1 > net.config.max_position_embeddings:
        raise ValueError(f'Full prompt exceeds model context at {longest} tokens')
    stats = dict(labels=labels, tokens=classes, unique=len(order), max_input=longest,
                 total_tokens=sum(map(len, pieces)))
    print(ds, stats, flush=True)
    out = np.empty((len(pieces), len(labels)), dtype=np.float32)
    offset, batches = 0, 0
    with torch.inference_mode():
        while offset < len(order):
            width = len(pieces[order[offset]])
            bs = max(1, min(args.batch, args.token_budget//width))
            rows = order[offset:offset+bs]
            x = torch.full((len(rows), width), tok.pad_token_id, dtype=torch.long)
            last = []
            for i, j in enumerate(rows):
                n = len(pieces[j])
                x[i, :n] = torch.as_tensor(pieces[j])
                last.append(n-1)
            # Right padding only. The causal decoder cannot see any token after
            # each last real input, and this permits mask-free causal SDPA.
            h = net.model(input_ids=x.to(net.device), use_cache=False).last_hidden_state
            z = net.lm_head(h[torch.arange(len(rows), device=net.device), last])[:, classes]
            out[rows] = z.float().cpu().numpy()
            if not np.isfinite(out[rows]).all():
                raise ArithmeticError(f'Invalid logits, {ds} at offset {offset}')
            del h, z
            offset += len(rows)
            batches += 1
            if batches % 40 == 0 or offset == len(order):
                print(ds, offset, '/', len(order), 'seconds', round(monotonic()-tick, 1), flush=True)
    stats.update(batches=batches, inference_seconds=monotonic()-tick, logits_sha256=arr_hash(out))
    return dict(zip(prompts, out.argmax(1))), stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', required=True, type=Path, help='Run directory containing encoder/')
    ap.add_argument('--weights', type=Path, default=DEFAULT)
    ap.add_argument('--datasets', nargs='+', choices=TASKS, default=TASKS[-2:]+TASKS[:-2])
    ap.add_argument('--batch', type=int, default=48)
    ap.add_argument('--token-budget', type=int, default=24576)
    ap.add_argument('--physical-gpu', type=int, choices=MAPPING, default=2)
    ap.add_argument('--seed', type=int, default=2026)
    args = ap.parse_args()
    if min(args.batch, args.token_budget) <= 0:
        ap.error('batch size and token budget must be positive')
    # Physical 0/1/2/3 map to logical 2/3/0/1 before visibility filtering.
    logical = MAPPING[args.physical_gpu]
    os.environ['CUDA_VISIBLE_DEVICES'] = str(logical)
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    os.environ['HF_HUB_OFFLINE'] = '1'
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[key] = '1'
    import numpy as np
    import torch
    import transformers
    from transformers import AutoTokenizer, AutoModelForCausalLM
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    assert torch.cuda.device_count() == 1
    dest = args.out/'local'
    dest.mkdir(parents=True, exist_ok=True)
    cfgpath = dest/'config.json'
    files = sorted(p for p in args.weights.iterdir() if p.suffix in ('.json', '.txt', '.safetensors', '.jinja'))
    cfg = dict(model=str(args.weights), weights={p.name: sha(p) for p in files},
               code=sha(Path(__file__)), prompts_source=sha(PROMPTS), torch=torch.__version__,
               transformers=transformers.__version__, gpu=torch.cuda.get_device_name(0),
               physical_gpu=args.physical_gpu, logical_gpu=logical, seed=args.seed,
               attention='causal sdpa, right padding, read final non-padding position',
               precision='float16', temperature=0, top_p=1, max_tokens=1, truncation=False,
               decision='greedy over A/B or A/B/C, using full chat prompt',
               training_seeds=list(SEEDS), batch=args.batch, token_budget=args.token_budget,
               order='val then test, P3 no examples once, P4 five training references per training seed',
               inputs='Only training labels and query IDs, reference indices and summaries. No query labels.')
    if cfgpath.exists():
        assert json.loads(cfgpath.read_text()) == cfg, 'Changed inference configuration'
    else:
        metadata(cfgpath, cfg)
    print('GPU', args.physical_gpu, 'logical', logical, cfg['gpu'], flush=True)
    net = None
    for ds in args.datasets:
        path, note = dest/(ds+'.npz'), dest/(ds+'.json')
        d, qs, input_hashes = inputs(args.out/'encoder'/(ds+'.npz'))
        if note.exists():
            prev = json.loads(note.read_text())
            assert (prev['input_sha256'] == input_hashes and prev['output_sha256'] == sha(path)
                    and prev['config_sha256'] == sha(cfgpath))
            print(ds, 'verified complete', flush=True)
            continue
        if path.exists():
            raise FileExistsError(f'Existing predictions lack metadata for {ds}')
        if net is None:
            start = monotonic()
            tok = AutoTokenizer.from_pretrained(args.weights, local_files_only=True, padding_side='right')
            if tok.pad_token_id is None:
                tok.pad_token_id = tok.eos_token_id
            net = AutoModelForCausalLM.from_pretrained(args.weights, local_files_only=True, dtype=torch.float16,
                                                        attn_implementation='sdpa').eval().to('cuda:0')
            load_seconds = monotonic()-start
        torch.cuda.reset_peak_memory_stats()
        start = monotonic()
        labels, unique, keys = prompts(ds, d, qs, tok)
        pred, stats = predict(ds, tok, net, labels, unique, args)
        votes = np.asarray([pred[k] for k in keys], dtype=np.int64).reshape(4, len(qs))
        arrays = dict(ids=d.ids[qs], p3=votes[0], p4=votes[1:])
        publish(path, lambda fp: np.savez_compressed(fp, **arrays))
        metadata(note, dict(dataset=ds, n_queries=len(qs), n_val=len(d.val), n_test=len(d.test),
                            input_sha256=input_hashes, config_sha256=sha(cfgpath), output_sha256=sha(path),
                            predictions_sha256=[arr_hash(row) for row in votes],
                            prompts_sha256=arr_hash(np.asarray(keys, dtype='S64').reshape(4, -1)),
                            peak_bytes=torch.cuda.max_memory_allocated(), load_seconds=load_seconds,
                            seconds=monotonic()-start, **stats))
        print(ds, 'ready', len(qs), 'queries in', round(monotonic()-start, 1), 's', flush=True)


if __name__ == '__main__':
    main()
