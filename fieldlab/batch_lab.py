"""Small-batch budget inspector. Frozen replay needs only the standard library.

The table shown BEFORE revealing outcomes has no target data. For the physical
experiment, the user can pause after exactly two Qwen calls per question.
"""

from math import isfinite
from time import perf_counter

from .audit import decode, score
from .cases import live_card, plain
from .io import read, require

DEPTHS = (2, 4, 6, 8, 10)
MAX_ROWS = 6


def small_dp(values, average=6, *, at_most=False):
    """Independent, inspectable reference implementation. Same tie rules as decision.exact."""
    n = len(values)
    require(2 <= n <= MAX_ROWS and average in (4, 6, 8), "需要 2 至 6 道题，均额为 4、6 或 8 篇")
    target = average * n
    states = {0: (0, ())}
    keys = sorted(values)
    for key in keys:
        row = values[key]
        require(len(row) == 5 and all(map(isfinite, row)), "无效的五档收益")
        updates = {}
        for j in (2, 1, 3, 0, 4):
            action = DEPTHS[j]
            reward = round(row[j] * 1_000_000) * (4 * n + 1) - (j - 2) ** 2
            for used, (total, path) in states.items():
                new = used + action
                if new > target:
                    continue
                if new not in updates or updates[new][0] < total + reward:
                    updates[new] = (total + reward, path + (action,))
        states = updates
    require(target in states, "总预算无法满足")
    if at_most:
        # Viewer-only counterfactual. Production and all benchmark arms require equality.
        target = max(states, key=lambda used: (states[used][0], -used))
    return dict(zip(keys, states[target][1], strict=True))


def keys_for(lines, archive):
    keys = [plain(s).lower().lstrip("#") for s in lines if plain(s)]
    require(2 <= len(keys) <= MAX_ROWS, "请每行输入一个社区/题号，保留 2 至 6 行")
    require(len(set(keys)) == len(keys), "同一批不能重复选题")
    for key in keys:
        require(key in archive.flags, f"找不到 {key[:48]}，可在实验复盘里复制社区/题号")
    return keys


class FrozenBatch:
    physical = False

    def __init__(self, archive, lines, average):
        self.archive, self.average = archive, average
        self.keys = keys_for(lines, archive)
        self.values = {}
        self.text = {}
        for k in self.keys:
            g, q = k.split("/")
            self.values[k] = archive.extra[g][q]["values"]["decision"]
            self.text[k] = archive.questions.get(k, k)
        self.counts = small_dp(self.values, average)
        self.revealed = False
        self.cards = {}
        self.actual = {}
        self.summary = {}

    def reveal(self):
        require(not self.revealed, "该批次已经复盘过")
        sums = [0.0, 0.0]
        cost = [0, 0]
        for k in self.keys:
            g, q = k.split("/")
            spec, _ = self.archive.data(g)
            all_orders = decode(spec["names"], spec["queries"][q])
            card = self.archive.get(k)
            n = self.counts[k]
            for i, (stage, number) in enumerate((("uniform", self.average), ("session", n))):
                card["orders"][stage] = all_orders["fixed" + str(number)]
                card["allocation"]["counts"][stage] = number
                sums[i] += score(card["orders"][stage], card["positives"])
                cost[i] += sum(card["allocation"]["tokens"][:number])
            self.actual[k] = tuple(
                score(card["orders"][name], card["positives"]) for name in ("uniform", "session")
            )
            card["guide"] = {"note": "这里对自选批次重新分配，篇数可能不同于整社区实验。"}
            self.cards[k] = card
        self.summary = dict(
            scores=[s / len(self.keys) for s in sums], tokens=cost, total=sum(self.counts.values())
        )
        self.revealed = True
        return self


class PhysicalBatch:
    physical = True

    def __init__(self, engine, lines, *, model=None):
        from .decision_live import ReadSession

        texts = [plain(s) for s in lines if plain(s)]
        require(
            2 <= len(texts) <= MAX_ROWS and all(len(s) <= 300 for s in texts),
            "请输入 2 至 6 个英文问题，每行一题，每题不超过 300 个字符",
        )
        require(len({s.casefold() for s in texts}) == len(texts), "请删除重复问题")
        if model is None:
            require(
                engine.cfg == read(engine.release / "fitted.json")["config"], "读者与已训练分配器不匹配"
            )
            model = read(engine.release / "decision-model.json")
        self.average, self.engine = 6, engine
        self.revealed = False
        self.cards = {}
        self.summary = {}
        self.actual = {}
        start = perf_counter()
        items, self.front_bill = engine.front(texts, engine.retrieve(texts))
        self.clipped = engine.tokenize(texts, items)
        scoring_fn = getattr(engine, "batch_reader", engine.reader)
        self.session = ReadSession(items, scoring_fn, engine.cfg, model)
        self.first_ms = 1000 * (perf_counter() - start)
        self.keys = [p.key for p in self.session.probes]
        self.text = dict(zip(self.keys, texts, strict=True))
        self.values = {q: self.session.plans[q]["values"]["decision"] for q in self.keys}
        self.counts = small_dp(self.values)
        require(
            [self.counts[k] for k in self.keys] == list(self.session.counts), "两种求解器分配不一致"
        )
        self.visible = {q: p.visible for q, p in zip(self.keys, self.session.probes, strict=True)}
        self.first_tokens = sum(sum(p.lengths[:2]) for p in self.session.probes)
        require(all(len(r) == 2 for r in self.session.records), "提前访问了未获批的候选")

    def reveal(self):
        require(not self.revealed, "该批次已经扩读过")
        start = perf_counter()
        answers, passes, _ = self.session.expand()
        elapsed = 1000 * (perf_counter() - start)
        for k, item, reply in zip(self.keys, self.session.items, answers, strict=True):
            orders = dict(joint=item["order"], fixed0=item["front"], session=reply["ids"])
            card = live_card(
                self.engine,
                self.text[k],
                item,
                orders,
                reply["observed"],
                dict(reader_pairs=reply["bill"], reader_tokens=reply["tokens"]),
                self.engine.cfg,
            )
            self.cards[k] = card
            self.actual[k] = (item["front"][0], reply["ids"][0])
        self.summary = dict(
            passes=passes,
            front=self.front_bill["pairs"],
            total=sum(passes),
            tokens=sum(r["tokens"] for r in answers),
            ms=self.first_ms + elapsed,
        )
        self.revealed = True
        return self
