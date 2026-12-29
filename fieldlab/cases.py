"""Score a fresh query or inspect a previously committed order. Keep these paths distinct."""

import argparse
from functools import lru_cache
from pathlib import Path
from time import perf_counter
import re

from .audit import DEFAULT, decode, score
from .catalog import STORE
from .io import GROUPS, read, require, write

STAGES = ("full_rrf", "joint", "fixed0", "fixed6", "probe6", "token_cap", "fixed10")
NAMES = {
    "full_rrf": "旧召回",
    "joint": "学习排序",
    "fixed0": "前级",
    "fixed6": "固定六篇",
    "probe6": "两档分配",
    "decision_dp": "五档分配",
    "token_cap": "词元限额",
    "fixed10": "读满十篇",
}
FILTERS = {
    "curated": "精选案例",
    "all": "全部问题",
    "rescue": "正例新入围",
    "miss": "正例被挤出",
    "promote": "重排升到首位",
    "demote": "重排丢掉首位",
    "gain": "两档分配优于固定六篇",
    "loss": "两档分配不及固定六篇",
    "better": "五档分配优于固定六篇",
    "worse": "五档分配不及固定六篇",
    "unseen": "两路都没召回",
}


def diff_flags(orders, rel):
    old, joint = (bool(set(orders[k]).intersection(rel)) for k in ("full_rrf", "joint"))
    prior, final = (orders[k][0] in rel for k in ("fixed0", "fixed10"))
    gap = score(orders["probe6"], rel) - score(orders["fixed6"], rel)
    flags = {
        "rescue": joint and not old,
        "miss": old and not joint,
        "promote": final and not prior,
        "demote": prior and not final,
        "gain": gap > 1e-12,
        "loss": gap < -1e-12,
        "unseen": not old and not joint,
    }
    if "decision_dp" in orders:
        change = score(orders["decision_dp"], rel) - score(orders["fixed6"], rel)
        flags.update(better=change > 1.0e-12, worse=change < -1.0e-12)
    return [name for name, value in flags.items() if value]


def build(folder):
    truth = read(folder / "judgments.json.gz")["cqa"]["labels"]
    result = {}
    extra = read(folder / "decision-allocation.json.gz")
    for g in GROUPS:
        archive = read(folder / "rankings" / (g + ".json.gz"))
        require(archive["queries"].keys() == truth[g].keys(), "Missing judgments")
        for q, item in archive["queries"].items():
            ranks = decode(archive["names"], item)
            ranks["decision_dp"] = ranks["fixed" + str(extra[g][q]["counts"]["decision_dp"])]
            result[g + "/" + q] = diff_flags(ranks, truth[g][q])
    return result


def source_link(forum, docid):
    require(forum in GROUPS and str(docid).isdecimal(), "Invalid public ID")
    domain = {"programmers": "softwareengineering"}.get(forum, forum)
    return f"https://{domain}.stackexchange.com/questions/{docid}"


def position(ids, d):
    return ids.index(d) + 1 if d in ids else None


def quota(name, allocation):
    if name in allocation["counts"]:
        return allocation["counts"][name]
    if name.startswith("fixed"):
        return int(name[5:])
    return 0


def observed(row, stage):
    count = quota(stage, row["allocation"])
    return row["orders"]["fixed0"][:count]


def metadata(info, stage, d):
    orders = info["orders"]
    seen = observed(info, stage)
    detail = info["details"].get(d, {})
    front_enabled = stage not in ("full_rrf", "joint")
    return dict(
        initial=position(orders["joint"], d),
        front=position(orders["fixed0"], d) if front_enabled else None,
        rank=position(orders[stage], d),
        lexical=detail.get("lexical"),
        dense=detail.get("dense"),
        cheap=detail.get("cheap") if front_enabled else None,
        margin=(
            info.get("reader_scores", {}).get(stage, {}).get(d, detail.get("margin"))
            if d in seen
            else None
        ),
        tokens=detail.get("tokens") if d in seen else None,
        read=d in seen,
        positive=d in info["positives"],
    )


def plain(text):
    return re.sub(r"\s+", " ", text or "").strip()


class Archive:
    def __init__(self, folder=DEFAULT, root=None):
        from .exchange import Exchanges, FILE

        self.folder, self.root = folder, root
        self.labels = read(folder / "judgments.json.gz")["cqa"]["labels"]
        self.flags = read(folder / "cases.json.gz")
        self.exchanges = Exchanges(folder) if (folder / FILE).is_file() else None
        self.extra = (
            self.exchanges.plans if self.exchanges else read(folder / "decision-allocation.json.gz")
        )
        self.cfg = read(folder / "fitted.json")["config"]
        self.guides = read(folder / "examples.json") if (folder / "examples.json").exists() else {}
        self.private = bool(
            root and all((root / STORE / (g + ".json.gz")).is_file() for g in GROUPS)
        )
        self.questions = {}
        if self.private:
            for g in GROUPS:
                q = self.titles(g)["questions"]
                self.questions.update({g + "/" + k: plain(q[k]) for k in self.labels[g]})
        for key, item in self.guides.items():
            self.questions.setdefault(key, item["topic"])
        require(set(self.guides).issubset(self.flags), "Unknown example in the guide")

    @lru_cache(maxsize=2)
    def titles(self, g):
        return (
            read(self.root / STORE / (g + ".json.gz"))
            if self.private
            else {"titles": {}, "questions": {}}
        )

    @lru_cache(maxsize=1)
    def data(self, g):
        return (
            read(self.folder / "rankings" / (g + ".json.gz")),
            read(self.folder / "evidence" / (g + ".json.gz")),
        )

    def choose(self, kind, forum=None, pattern=""):
        require(kind in FILTERS, "Unknown case filter")
        terms = plain(pattern).lower().split()
        choices = self.guides if kind == "curated" else self.flags
        output = []
        for key in choices:
            if forum and not key.startswith(forum + "/"):
                continue
            if kind not in ("curated", "all") and kind not in self.flags[key]:
                continue
            if terms:
                hay = (
                    key
                    + " "
                    + self.questions.get(key, "")
                    + " "
                    + self.guides.get(key, {}).get("topic", "")
                ).lower()
                if not all(w in hay for w in terms):
                    continue
            output.append(key)
        return output

    def get(self, key):
        require(key in self.flags, "Unknown query")
        g, q = key.split("/")
        data, evidence = self.data(g)
        row = evidence[q]
        all_orders = decode(data["names"], data["queries"][q])
        orders = {k: all_orders[k] for k in STAGES}
        budget = self.extra[g][q]["counts"]["decision_dp"]
        orders["decision_dp"] = all_orders[f"fixed{budget}"]
        alloc = dict(data["allocation"][q])
        alloc["counts"] = {**alloc["counts"], "decision_dp": budget}
        reference = orders["joint"][:10]
        front = orders["fixed0"][:10]
        reader, cheap = self.cfg["reader"], self.cfg["front"]
        titles = self.titles(g)["titles"]
        guide = self.guides.get(key, {})
        rel = self.labels[g][q]
        require(diff_flags(orders, rel) == self.flags[key], "Invalid case flags")
        ids = set().union(*orders.values(), rel)
        details = {}
        for j, d in enumerate(reference):
            details[d] = dict(
                lexical=row["fields"][j][0],
                dense=row["fields"][j][1],
                cheap=row["scores"][cheap][j] if cheap else None,
                margin=row["scores"][reader][j],
                tokens=alloc["tokens"][front.index(d)],
            )
        return dict(
            key=key,
            forum=g,
            question=self.questions.get(key, key),
            orders=orders,
            allocation=alloc,
            positives=rel,
            titles={
                d: plain(titles.get(d) or guide.get("documents", {}).get(d) or "帖子 #" + d)
                for d in ids
            },
            details=details,
            guide=guide,
            cfg=self.cfg,
            costs=None,
            flags=self.flags[key],
        )


def live(engine, text, count, *, retain_inputs=False):
    """Perform exactly one query. Budget controls the actual reader call, no replay score lookups."""
    from .runtime import budgeted_read

    text = plain(text)
    require(
        1 <= len(text) <= 300 and count in (0, 6, 10),
        "Enter one question and select a valid budget",
    )
    require(engine.cfg is not None or count == 0, "Reader not loaded")
    start = perf_counter()
    candidates = engine.retrieve([text])
    retrieval = perf_counter()
    (item,), front_bill = engine.front([text], candidates)
    original, front = item["order"], item["front"]
    orders = {"joint": original, "fixed0": front}
    seen, cost, passes = {}, 0, []
    clipped = 0
    if count:
        clipped = engine.tokenize([text], [item])
        prepared = perf_counter()
        mode = "fixed" + str(count)
        (out,), passes = budgeted_read([item], engine.reader, mode, engine.cfg)
        orders[mode] = out["ids"]
        seen, cost = out["observed"], out["tokens"]
    else:
        prepared = perf_counter()
    finished = perf_counter()
    require(len(seen) == sum(passes) == count, "Incorrect on-demand bill")
    cfg = engine.cfg or dict(front=None, reader=None, weight=0, front_weight=0)
    card = live_card(
        engine,
        text,
        item,
        orders,
        seen,
        dict(
            retrieve_ms=(retrieval - start) * 1000,
            prepare_ms=(prepared - retrieval) * 1000,
            read_ms=(finished - prepared) * 1000,
            total_ms=(finished - start) * 1000,
            reader_pairs=count,
            reader_tokens=cost,
            front_pairs=front_bill["pairs"],
            front_tokens=front_bill["tokens"],
            clipped=clipped,
        ),
        cfg,
    )
    if retain_inputs and count == 10:
        card["reader_inputs"] = {d: item["ids"][d] for d in front[:10]}
    return card


def live_card(engine, text, item, orders, seen, costs, cfg):
    """One GUI record. Only pass in scores returned by this particular search."""
    original, front = item["order"], item["front"]
    require(list(seen) == list(front[: len(seen)]), "Observed scores are not in reading order")
    details = {
        d: dict(
            lexical=item["fields"][j][0],
            dense=item["fields"][j][1],
            cheap=item["cheap"][j] if cfg["front"] else None,
            margin=seen.get(d),
            tokens=len(item["ids"][d]) if d in seen else None,
        )
        for j, d in enumerate(original[:10])
    }
    docs = engine.data
    return dict(
        key=None,
        forum=docs.forum,
        question=text,
        orders=orders,
        allocation=dict(
            counts={"session": len(seen)}, tokens=[len(item["ids"][d]) for d in front[: len(seen)]]
        ),
        titles={d: plain(docs.titles[d]) or "帖子 #" + d for d in original},
        snippets={d: plain(docs.full[d][len(docs.titles[d]) :])[:850] for d in original},
        details=details,
        guide={},
        cfg=cfg,
        positives={},
        flags=[],
        costs=costs,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=DEFAULT)
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    records = build(args.folder)
    file = args.folder / "cases.json.gz"
    if args.record:
        require(not file.exists(), "Refuse to replace case flags")
        write(file, records)
    else:
        require(read(file) == records, "Wrong case filters")
    print(
        len(records),
        "queries",
        {k: sum(k in v for v in records.values()) for k in list(FILTERS)[2:]},
    )
