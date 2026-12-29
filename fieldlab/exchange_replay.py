"""Look up actual fixed-depth results only after a budget move has been selected."""

from math import fsum

from .audit import score
from .io import require


def affected(choice):
    """Keep the selected query visible, including when its depth stays unchanged."""
    focus = choice["query"]
    if not choice["changed"]:
        return [
            dict(qid=focus, before=choice["baseline"], after=choice["forced"], predicted_delta=0)
        ]
    return sorted(choice["changed"], key=lambda e: e["qid"] != focus)


def order_at(rankings, query, depth):
    row = rankings["queries"][query]
    pos = rankings["names"].index("fixed" + str(depth))
    return [row["ids"][i] for i in row["ranks"][pos]]


def timeline(choice, outcome=None, rankings=None, relevance=None):
    """Ten positions on either side of a single edit. Hide all qrels until explicit reveal."""
    rows = affected(choice)
    if outcome is None:
        return [(r["qid"], (r["before"], None, None), (r["after"], None, None)) for r in rows]
    lines = []
    for r, obs in zip(rows, outcome["rows"], strict=True):
        q = r["qid"]
        require(q == obs["qid"], "Rows are not aligned")
        sides = []
        for side in ("before", "after"):
            depth = r[side]
            ids = order_at(rankings, q, depth)
            relevant = relevance[q]
            mask = tuple(d in relevant for d in ids[:10])
            require(
                len(mask) == 10 and abs(score(ids, relevant) - obs[side]) < 1e-12,
                "Changed outcome in replay",
            )
            sides.append((depth, mask, obs[side]))
        lines.append((q, *sides))
    return lines


def reveal(choice, plans, rankings, relevance):
    """Read frozen rankings at the prescribed depths. No optimizing on these outcomes."""
    effects = []
    total = 0
    require(len(set(rankings["names"])) == len(rankings["names"]), "Duplicate stages")
    for entry in affected(choice):
        q = entry["qid"]
        before, after = entry["before"], entry["after"]
        total += after - before
        require(before == plans[q]["counts"]["decision_dp"], "Wrong old depth")
        relevant = relevance[q]
        require(relevant, "Missing judgments")

        old, new = order_at(rankings, q, before), order_at(rankings, q, after)
        require(
            len(old) == len(new) == len(set(old)) == 20 and set(old) == set(new),
            "Changed candidate pool",
        )
        old_score, new_score = score(old, relevant), score(new, relevant)
        effects.append(
            dict(
                qid=q,
                before=old_score,
                after=new_score,
                delta=new_score - old_score,
                earlier=old[0],
                later=new[0],
            )
        )
    require(total == 0 and len({e["qid"] for e in effects}) == len(effects), "Changed ledger")
    delta = fsum(x["delta"] for x in effects)
    return dict(rows=effects, total=delta, forum_delta=delta / len(plans))
