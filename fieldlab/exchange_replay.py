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
        row = rankings["queries"][q]
        relevant = relevance[q]
        require(relevant, "Missing judgments")

        def rank(k):
            pos = rankings["names"].index("fixed" + str(k))
            order = [row["ids"][i] for i in row["ranks"][pos]]
            require(len(order) == len(set(order)) == 20, "Invalid top 20")
            return order

        old, new = rank(before), rank(after)
        require(set(old) == set(new), "Changed candidate pool")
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
