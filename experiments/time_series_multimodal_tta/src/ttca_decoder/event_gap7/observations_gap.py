"""Descriptive features of archived searches only. Neither labels nor simulated forecasts."""
import re
from collections import defaultdict
from functools import lru_cache

import numpy as np
from archive_facts import areas, extract, INTERVAL, stamp
from scope_check import Request, reason, REASON, MATCHED
from scope_io import HISTORY, PRIOR, SEEDS, SPEC, digest, read, sha
from study_config import HIST
from audit_fit import prefix
from delta_config import split, receipt
from registry import library, align
from trajectories import Search, unique

# Only describes the archive's physical format. No predictor or gap rule sees these names.
HEADER = ("cdc mmwr", "bank of japan monetary policy", "world health organization",
          "us federal reserve", "european central bank")
SECTION = ("", "monetary policy", "banking and consumer regulatory policy", "other announcements")
CODE = re.compile(r"\b[A-Z]{4}\.[A-Z]{2}\.[A-Z]\.\d{4}\b")


def twice(text):
    """After removing literal publisher and section, require two complete copies of one string."""
    text = " ".join(text.casefold().split())
    for header in HEADER:
        if text.startswith(header + " "):
            rest = text[len(header) + 1:].split()
            for section in SECTION:
                mid = section.split()
                k = (len(rest) - len(mid)) // 2
                if k > 0 and rest == rest[:k] + mid + rest[:k]:
                    return True
    return False


def codes(article, req):
    """Incident identifiers only where the same visible segment covers the request."""
    text = article["text"]
    if article["stream"] != "active":
        return set()
    keys = set()
    for m in INTERVAL.finditer(text):
        if m[1] not in req.subjects:
            continue
        left, right = stamp(m[2]), stamp(m[3])
        if max(req.start, left if left is not None else req.start) >= min(
                req.end, right if right is not None else req.end):
            continue
        labels = CODE.findall(text[:m.start()])
        if labels:
            keys.add(labels[-1])
    return keys


def similarity(a, b):
    a, b = a.astype(float), b.astype(float)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def overlap(text, history):
    def words(s):
        return set(re.findall("[a-z0-9]+", s.casefold()))
    # Text overlap is not evidence of shared causal content.
    a, b = words(text), words(history)
    return len(a & b) / max(1, len(a | b))


def initial(t, ids, dates, times, pos):
    """Look up only train-period summary vectors and numeric feeds under the original clocks."""
    n = int(pos.max()) + 1
    f = HIST/"vectors"/(t + "_history.npz")
    label = read(f.with_suffix(".json"))
    source = read(HISTORY/"features/complete.json")
    assert label["output"] == sha(f) and label["model"] == source["model"] == "Qwen3-Embedding-0.6B"
    assert label["weights"] == source["weights"]
    np.testing.assert_array_equal(prefix(f, "ids", n).ravel()[pos], ids)
    vec = prefix(f, "vector", n)[pos]
    fields = read(PRIOR/"policy/background"/(t + ".json"))["fields"]
    assert len(set(fields)) == 2
    feeds, clocks, days = library(False)
    np.testing.assert_array_equal(clocks[t][pos], times)
    np.testing.assert_array_equal(days[t][pos], dates.astype("datetime64[D]").astype(int) * 86400)
    availability, samples = [], []
    for name in fields:
        feed = next(x for x in feeds if x.name == name)
        values, stamp = align(feed, times, days[t][pos])
        assert np.all(stamp <= times)
        availability.append(np.isfinite(values).any(1) & (stamp > 0))
        # Preserve the frozen numeric inputs for inspection only, without imputing missing cells.
        samples.append([[float(x) if np.isfinite(x) else None for x in row] for row in values])
    return vec, np.array(availability).sum(0), fields, samples


def before_search(prob, size, count):
    q = np.sort(prob)
    return dict(available_feeds=int(count), eligible_documents=size, top=int(prob.argmax()),
                prior=prob.tolist(), margin=float(q[-1]-q[-2]),
                entropy=float(-prob @ np.log(prob) / np.log(len(prob))))


def before_follow(context, summary, vec, books, j, req, flag, first_logits):
    """No second document, alternative result, label, or later judgment is an input."""
    if j < 0:
        return dict(first=-1, first_scope="no_document", first_incident="", headline_only="",
                    history_cosine="", history_jaccard="", id_in_summary="", relation="absent")
    d = books.docs[j]
    assert reason(extract(d), req) == flag
    keys = codes(d, req)
    assert bool(keys) == (flag == MATCHED)
    k = len(context["prior"])
    choice = first_logits.argmax()
    if choice == 3:
        relation = "unrelated"
    elif choice == 2:
        relation = "ambiguous" if k == 2 else "tails"
    else:
        relation = "supports_top" if choice * (k-1) == context["top"] else "other_class"
    # The reader's independent first-document judgment is observable after the article.
    # It was not itself a field of the archived second-action prompt.
    return dict(first=int(j), first_scope=REASON[flag], first_incident="|".join(sorted(keys)),
                headline_only=int(twice(d["text"])), history_cosine=similarity(vec, books.x[j]),
                history_jaccard=overlap(d["text"], summary),
                id_in_summary=int(any(key.casefold() in summary.casefold() for key in keys)) if keys else "",
                relation=relation)


def support(books, pool, request, lead, slots, eligible, full, flag, facts):
    """After-the-fact supply audit. No alternative is assigned a forecast or evaluated for utility."""
    known = facts(lead)
    others = set(pool) - {lead}
    possible = {k for k in others if flag(k) == MATCHED}
    additional = {k for k in possible if facts(k) - known}
    options = set(slots[9:12].tolist()) if eligible else set()
    assert options <= others and (-1 not in options)
    assert all(0 < request.cutoff - books.docs[k]["ts"] <= 336*3600 for k in others)
    return dict(other_available=len(others), other_scoped=len(possible),
                other_incident=len(additional), action_options=len(options),
                action_with_incident=len(options & additional),
                action_has_new_issuer=int(any(books.docs[k]["issuer"] != books.docs[lead]["issuer"]
                                              for k in options)) if options else "",
                auto_new_incident=int(bool(additional & set(full))))


def after_read(books, j, k, flags, facts, same, equal, mask, mask_follow):
    """Follow-up contents and overlap with the existing controls. No truth fields."""
    a, b = books.docs[j], books.docs[k]
    assert j != k and a["uid"] != b["uid"] and a["textsha"] != b["textsha"]
    keys = facts(k)
    assert bool(keys) == (flags(k) == MATCHED)
    return dict(second=int(k), second_scope=REASON[flags(k)], second_incident="|".join(sorted(keys)),
                additional_id=int(bool(keys - facts(j))), words=len(b["text"].split()),
                repeated_title=int(twice(b["text"])), same_publisher=int(a["issuer"] == b["issuer"]),
                same_stream=int(a["stream"] == b["stream"]), first_cosine=similarity(books.x[j], books.x[k]),
                second_in_equal=int(k in equal), second_is_auto=int(k == same),
                second_is_mask=int(k == mask), mask_follow=int(mask_follow))


def describe(bank):
    books = Search()
    docs = books.docs
    index = defaultdict(list)
    for t, (a, z) in bank.items():
        path = PRIOR/"policy/controlled"/(t+".npz")
        with np.load(path, allow_pickle=False) as f:
            ctl = {k: f[k] for k in ("ids", "slots", "prior", "count", "times")}
        lookup = {name: i for i, name in enumerate(ctl["ids"])}
        ii = np.array([lookup[name] for name in a["ids"]])
        np.testing.assert_array_equal(ctl["times"][ii], a["times"])
        np.testing.assert_array_equal(ctl["prior"][ii], a["semantic"].mean(0))
        pools = books.pools(t, "policy", ctl["times"])
        info = read(path.with_suffix(".json"))
        assert digest(pools) == info["pools"]
        with receipt("policy", t) as b:
            np.testing.assert_array_equal(b["ids"][ii], a["ids"])
            summaries = b["summary"][ii]
        vectors, nfields, fields, samples = initial(t, a["ids"], a["dates"], a["times"], split(t)[0] + ii)
        assert tuple(a["plans"]) == ("active", "equal", "auto", "masked", "first", "same")
        index["sources"].append(dict(task=t, fields=fields, direct=info["needs"][0],
                                     counter=info["needs"][1], question=SPEC[t]["question"]))
        for i, row in enumerate(ii):
            key = dict(task=t, id=str(a["ids"][i]), date=str(a["dates"][i]))
            pool = unique(pools[row], docs)
            assert len(pool) == ctl["count"][row]
            ctx = before_search(ctl["prior"][row], len(pool), nfields[i])
            index["origins"].append(dict(**key, **ctx))
            index["regular"].append(dict(**key, feed_1=samples[0][i], feed_2=samples[1][i]))
            cut = int(a["times"][i])
            req = Request(areas(t), cut, cut, int(a["ends"][i]))
            slots = ctl["slots"][row]
            assert set(slots[slots >= 0]) <= set(pool)

            @lru_cache(None)
            def flags(k):
                return reason(extract(docs[k]) if k >= 0 else None, req)

            @lru_cache(None)
            def facts(k):
                return codes(docs[k], req) if k >= 0 else set()

            # The masked, first-only and same-first controls share the active first article.
            for s, seed in enumerate(SEEDS):
                p = (0, s, i)
                j, k = a["documents"][p]
                first, follow = a["columns"][p]
                assert all((int(slot) < 0 and doc == -1) or (slot >= 0 and slots[slot] == doc)
                           for slot, doc in ((first, j), (follow, k)))
                available = len(pool) >= 2 and first == 0
                status = ("empty" if not pool else "one" if len(pool) == 1 else
                          "committed" if first != 0 else "stop" if k < 0 else "continue")
                assert (k >= 0) == (status == "continue")
                base = dict(**key, seed=seed)
                pre = before_follow(ctx, summaries[i], vectors[i], books, j, req, z["scope"][p][0],
                                    a["logits"][p][0])
                index["first"].append(dict(**base, **pre, entropy=ctx["entropy"], margin=ctx["margin"],
                                            can_follow=int(available), status=status, kept=int(z["after"][p][0]==4)))
                same = a["documents"][5, s, i, 1]
                mask = a["documents"][3, s, i, 1]
                equal = a["documents"][1, s, i]
                supply = support(books, pool, req, j, slots, available, a["documents"][2, s, i], flags, facts)
                index["supply"].append(dict(**base, status=status, **supply))
                if k >= 0:
                    assert flags(k) == z["scope"][p][1]
                    extra = after_read(books, j, k, flags, facts, same, equal, mask, mask >= 0)
                    index["follow"].append(dict(**base, first=int(j), action=int(follow),
                                                **extra, accepted=int(z["after"][p][1]==4)))
    assert len(index["origins"]) == 256 and len(index["first"]) == len(index["supply"]) == 768
    assert len(index["follow"]) == 406
    return index
