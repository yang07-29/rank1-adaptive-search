"""One request at a time. No labels, future request vectors or tensors enter the controller.

A credit is two additional reader pairs. Each arrival funds two such credits
after paying for the mandatory two-pair probe. Every complete window settles.
"""

from dataclasses import dataclass
from math import isfinite
from hashlib import sha256

WINDOW = 32
CAPACITY = 4
SCALE = 1_000_000
CHOICES = (2, 1, 3, 0, 4)
CAUSAL = ("fixed6", "myopic", "priced", "bellman")
BATCH = ("offline_credit", "offline_total")
METHODS = CAUSAL + BATCH
SEEDS = (42, 137, 2026, 0, 1, 2, 3, 4)
PRIMARY = ("bellman", "fixed6")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def units(values):
    """Fixed point, round half to even. No row-dependent scaling."""
    score = tuple(float(x) for x in values)
    check(
        len(score) == 5
        and score[0] == 0
        and all(isfinite(x) and abs(x) < 1e6 for x in score),
        "Expected five finite incremental rewards, starting at zero",
    )
    return tuple(round(x * SCALE) for x in score)


def arrivals(seed, forum, keys):
    """A synthetic arrival order. Arrival count is known, future content is not."""
    return sorted(
        keys, key=lambda q: sha256(f"{seed}:{forum}:{q}".encode("utf-8")).digest()
    )


def admissible(left, credit, cap=CAPACITY):
    """A unit costs two reads; at most two banked units can be spent per remaining arrival."""
    check(left >= 1 and 0 <= credit <= min(cap, 2 * left), "Unsettleable balance")
    return tuple(
        (j, credit + 2 - j)
        for j in CHOICES
        if 0 <= credit + 2 - j <= min(cap, 2 * (left - 1))
    )


def fixed_price(data):
    """Find the first integer quote where unconstrained empirical demand is <= supply."""
    check(data, "No reference requests")
    edge = 2 * max(abs(x) for row in data for x in row) + 1

    def demand(price):
        return sum(max(CHOICES, key=lambda j: row[j] - price * j) for row in data)

    lo, hi = -edge, edge
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if demand(mid) <= len(data) * 2:
            hi = mid
        else:
            lo = mid
    return hi, demand(lo), demand(hi)


@dataclass(frozen=True)
class Tariff:
    """V[h][b] is stored as its exact numerator; the common denominator is size**h."""

    size: int
    price: int
    demand_before: int
    demand_at: int
    table: tuple

    def serialize(self):
        # Protect large exact numerators from JSON decoders with a 53-bit integer range.
        return dict(
            size=self.size,
            price=self.price,
            demand_before=self.demand_before,
            demand_at=self.demand_at,
            table=[[str(v) for v in row] for row in self.table],
        )

    @classmethod
    def load(cls, obj):
        table = tuple(tuple(map(int, row)) for row in obj["table"])
        check(
            len(table) == WINDOW + 1
            and table[0] == (0,)
            and all(
                len(row) == min(CAPACITY, 2 * h) + 1 for h, row in enumerate(table)
            ),
            "Malformed continuation values",
        )
        check(
            0
            <= obj["demand_at"]
            <= 2 * obj["size"]
            < obj["demand_before"]
            <= 4 * obj["size"],
            "Malformed reference demand",
        )
        return cls(
            obj["size"], obj["price"], obj["demand_before"], obj["demand_at"], table
        )

    def select(self, reward, left, credit, mode):
        choices = admissible(left, credit)
        if mode == "fixed6":
            check(credit == 0, "Fixed depth cannot inherit a balance")
            return 2, 0
        if mode == "myopic":
            return max(choices, key=lambda x: reward[x[0]])
        if mode == "priced":
            return max(choices, key=lambda x: reward[x[0]] - self.price * x[0])
        check(mode == "bellman", "Unknown streaming policy")
        denominator = self.size ** (left - 1)
        continuation = self.table[left - 1]
        return max(
            choices, key=lambda x: denominator * reward[x[0]] + continuation[x[1]]
        )


def train(reference):
    """Bellman recursion with empirical arrivals. The max is inside the expectation."""
    rows = tuple(units(v) for v in reference)
    price, before, at = fixed_price(rows)
    table = [(0,)]
    denominator = 1
    for left in range(1, WINDOW + 1):
        continuation = table[-1]
        values = []
        for credit in range(min(CAPACITY, 2 * left) + 1):
            options = admissible(left, credit)
            values.append(
                sum(
                    max(denominator * row[j] + continuation[nxt] for j, nxt in options)
                    for row in rows
                )
            )
        table.append(tuple(values))
        denominator *= len(rows)
    return Tariff(len(rows), price, before, at, tuple(table))


class Ledger:
    """Serve one previously declared window. No method accepts the future score matrix."""

    def __init__(self, tariff, size, mode="bellman"):
        check(
            type(size) is int and 1 <= size <= WINDOW and mode in CAUSAL,
            "Invalid contract",
        )
        self.tariff, self.mode, self.size = tariff, mode, size
        self.left, self.credit, self.pairs = size, 0, 0

    def commit(self, current):
        """Record an irrevocable choice. A failed forward must abort the live window."""
        check(self.left > 0, "Window closed")
        j, new_credit = self.tariff.select(
            units(current), self.left, self.credit, self.mode
        )
        count = 2 + 2 * j
        self.credit = new_credit
        self.left -= 1
        self.pairs += count
        check(
            self.pairs + 2 * self.credit == 6 * (self.size - self.left),
            "Ledger mismatch",
        )
        check(0 <= self.credit <= min(CAPACITY, 2 * self.left), "Unpaid balance")
        return count


def foresight(rows, constrained):
    """Future *predictions* are available here only. No relevance labels anywhere."""
    check(1 <= len(rows) <= WINDOW, "Invalid lookahead")
    optimum, back = {0: 0}, []
    for i, r in enumerate(rows):
        left = len(rows) - i - 1
        best, path = {}, {}
        for j in CHOICES:
            for balance, old in optimum.items():
                nxt = balance + 2 - j
                if abs(nxt) > 2 * left or (constrained and not 0 <= nxt <= CAPACITY):
                    continue
                value = old + r[j]
                if nxt not in best or value > best[nxt]:
                    best[nxt], path[nxt] = value, (balance, j)
        optimum = best
        back.append(path)
    balance, actions = 0, []
    for path in reversed(back):
        balance, j = path[balance]
        actions.append(2 + 2 * j)
    check(balance == 0, "Invalid initial balance")
    return actions[::-1]


def balances(actions, bounded=True):
    balance = 0
    result = []
    for count in actions:
        check(type(count) is int and count in (2, 4, 6, 8, 10), "Illegal depth")
        balance += 6 - count
        check(not bounded or 0 <= balance <= 2 * CAPACITY, "Invalid prefix bill")
        result.append(balance)
    check(balance == 0, "Did not settle")
    return result


def schedule(values, tariff):
    """Offline experiment harness. Each sequential policy sees one request at a time."""
    n = len(values)
    accounts = {mode: Ledger(tariff, n, mode) for mode in CAUSAL}
    result = {k: [] for k in CAUSAL}
    for scores in values:
        for k, ledger in accounts.items():
            result[k].append(ledger.commit(scores))
    rows = list(map(units, values))
    for key in BATCH:
        result[key] = foresight(rows, key == "offline_credit")
    pred = {}
    for key, actions in result.items():
        balances(actions, bounded=key != "offline_total")
        pred[key] = sum(r[c // 2 - 1] for r, c in zip(rows, actions, strict=True))
    check(
        pred["offline_total"] >= pred["offline_credit"] >= max(pred[k] for k in CAUSAL),
        "Future information decreased the predicted optimum",
    )
    return result
