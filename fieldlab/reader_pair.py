"""An opt-in matched comparison of two readers. No retrieval or fitting in this module."""

from math import isfinite
from time import perf_counter

from .audit import decode
from .io import require

BASE = "joint-full-base"
TUNED = "joint-full-screened-42"
HEADINGS = {"base": "Qwen 基座", "lora": "Qwen + LoRA"}


def paired_card(info, old, *, elapsed_ms=None):
    """Reorder the same ten documents by raw margin alone. Ties retain joint retrieval order."""
    original = info["orders"]["joint"]
    ids = original[:10]
    require(
        info["cfg"]["reader"] == TUNED
        and len(ids) == len(set(ids)) == 10
        and set(ids) == set(info["orders"]["fixed0"][:10]) == set(old)
        and len(info["allocation"]["tokens"]) == 10,
        "Expected ten shared model inputs",
    )
    scores = {"base": old, "lora": {d: info["details"][d]["margin"] for d in ids}}
    rankings = {}
    for arm, values in scores.items():
        require(
            all(v is not None and isfinite(v) for v in values.values()),
            "Missing or non-finite reader margin",
        )
        rankings[arm] = sorted(ids, key=lambda d: -values[d]) + original[10:]
    # A separate view keeps model-only scores out of the end-to-end stage controls.
    return {
        **{k: info[k] for k in ("question", "key", "forum", "titles", "positives", "details")},
        "snippets": info.get("snippets", {}),
        "brief": info.get("brief", False),
        "orders": dict(joint=original, fixed0=original, **rankings),
        "cfg": dict(front=None, reader=TUNED),
        "allocation": dict(
            counts={"base": 10, "lora": 10}, tokens=[info["details"][d]["tokens"] for d in ids]
        ),
        "reader_scores": scores,
        "extra_ms": elapsed_ms,
        "guide": {},
        "costs": info["costs"],
    }


def archived(archive, info):
    g, q = info["key"].split("/")
    ranks, evidence = archive.data(g)
    original = info["orders"]["joint"]
    base = dict(zip(original[:10], evidence[q]["scores"][BASE], strict=True))
    card = paired_card(info, base)
    locked = decode(ranks["names"], ranks["queries"][q])
    for key, name in (("base", BASE), ("lora", TUNED)):
        require(card["orders"][key] == locked[name], "Reader comparison does not match archive")
    return card


def physical(engine, info):
    """Use the exact retained prompt IDs and the same decoder, with its adapter disabled once."""
    inputs = info.get("reader_inputs", {})
    keys = info["orders"]["fixed0"][:10]
    require(
        info["key"] is None
        and info["costs"]["reader_pairs"] == len(inputs) == 10
        and info["cfg"]["reader"] == engine.cfg["reader"] == TUNED
        and list(inputs) == keys
        and [len(inputs[d]) for d in keys] == info["allocation"]["tokens"],
        "Search with all ten documents before comparing adapters",
    )
    start = perf_counter()
    with engine.disable_reader_adapter():
        margins = engine.reader([inputs[d] for d in keys])
    elapsed_ms = (perf_counter() - start) * 1000
    return paired_card(info, dict(zip(keys, margins, strict=True)), elapsed_ms=elapsed_ms)
