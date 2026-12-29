"""Two unjudged free queries. Recompute rankings from numerical records, never from sample labels."""

from functools import lru_cache
from math import log2

from .io import REPO, read, require
from .reader_pair import paired_card, TUNED

FILE = REPO / "reports/examples/reader-pairs.json"


def merge(ids, scores, weight):
    """Dependency-free reference for the public demo. Kept in sync with policy.mix by tests."""
    n = len(scores)
    require(0 <= weight <= 1 and 2 <= n <= min(10, len(ids)), "Invalid blend")
    reference = {d: 1 / log2(i + 2) for i, d in enumerate(ids[:n])}
    require(reference.keys() == scores.keys(), "Misaligned documents")
    order = sorted(reference, key=lambda d: -scores[d])
    for i, d in enumerate(order):
        reference[d] = (1 - weight) * reference[d] + weight * (1 / log2(i + 2))
    return sorted(reference, key=lambda d: -reference[d]) + ids[n:]


def card(row, config):
    ids, details = row["initial"], row["first_ten"]
    require(len(set(ids)) == len(ids) == 20, "Invalid initial set")
    require(
        config["reader"] == TUNED and row["front_pairs"] == row["per_reader"] == 10, "Cost drift"
    )
    require(set(ids) == row["topics"].keys(), "Missing editorial summary")
    require(details.keys() == set(ids[:10]), "Missing document details")
    cheap = {d: v["cheap"] for d, v in details.items()}
    tuned = {d: v["margin"] for d, v in details.items()}
    front = merge(ids, cheap, config["front_weight"])
    require(front == row["front"], "Front-end order has changed")
    require(merge(front, tuned, config["weight"]) == row["mixed"], "Reader blend has changed")
    tokens = [details[d]["tokens"] for d in front[:10]]
    require(sum(tokens) == row["tokens"], "Changed input lengths")
    original = dict(
        key=None,
        forum=row["forum"],
        question=row["question"],
        titles=row["topics"],
        snippets=row["notes"],
        brief=True,
        allocation=dict(tokens=tokens, counts={}),
        orders=dict(joint=ids, fixed0=front, fixed10=row["mixed"]),
        details=details,
        cfg=config,
        positives={},
        costs=None,
        guide={},
    )
    head = paired_card(original, row["baseline"])
    for k, expected in row["raw"].items():
        require(head["orders"][k] == expected, "Incorrect raw reader order")
    return original, head


@lru_cache(maxsize=1)
def load():
    record = read(FILE)
    conf = record["config"]
    study = REPO / "reports/25-fields"
    ref = read(study / "fitted.json")["config"]
    require(
        all(conf[k] == ref[k] for k in ("front", "front_weight", "reader", "weight"))
        and conf["adapter"] == read(study / "training.json")["screened-42"]["adapter_sha256"],
        "Examples do not describe this reader",
    )
    return {k: card(r, conf) for k, r in record["samples"].items()}


def describe(info):
    """Presentation only. Never send edited titles to retrieval, tokenization or a model."""
    if info["forum"] != "unix":
        return info
    titles, notes = {}, {}
    for original, _ in load().values():
        titles.update(original["titles"])
        notes.update(original["snippets"])
    return {
        **info,
        "titles": {d: titles.get(d, "帖子 #" + d) for d in info["titles"]},
        "snippets": {d: notes.get(d, "") for d in info["titles"]},
        "brief": True,
    }


def with_weight(original, pair, arm, weight):
    require(arm in ("base", "lora"), "Unknown reader")
    orders = original["orders"]
    ranks = merge(orders["fixed0"], pair["reader_scores"][arm], weight)
    return {
        **original,
        "orders": {**orders, "fixed10": ranks},
        "details": {
            d: {**rec, "margin": pair["reader_scores"][arm][d]}
            for d, rec in original["details"].items()
        },
    }
