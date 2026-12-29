"""Interactive, label-free inspection of first-place changes in the packing trials."""

from fractions import Fraction
from math import log2
import tkinter as tk

from .audit import DEFAULT
from .desktop import block, button, configure_windows, dropdown, label
from .io import read, require
from .packing_cases import one_output
from .rank_stability import box_change, radius
from .stability_audit import evaluate
from .view import BLUE, BODY, INK, MUTED, NAV, PALE, PAPER, RED, RULE, TEAL, TINT, face

NAMES = {"decision_dp": "按题分配", "fixed6": "每题六篇"}
VIEWS = dict(
    first="原批次",
    single="只换选中篇",
    last="优化批次",
    edge="恰到临界值",
    example="换位反例",
    box="逐篇误差内",
)
START = "gaming/101810"
GROUPS = dict(first="实测首位变化", box="逐篇误差内可能换位", all="所有问题")


def load(folder=DEFAULT):
    result, info = evaluate(folder)
    require(read(folder / "packing-stability.json") == result, "Stored comparison changed")
    data = {}
    for g, part in read(folder / "packing-live.json.gz")["experiments"].items():
        arms = one_output(part["rounds"])
        for i, q in enumerate(part["keys"]):
            for mode in NAMES:
                a, b = (arms[mode + "/" + s][i]["observed"] for s in ("greedy", "cost"))
                data[mode, g + "/" + q] = (
                    tuple(a),
                    tuple(map(Fraction, a.values())),
                    tuple(map(Fraction, b.values())),
                )
    return info, data


def ranking(scores):
    reader = sorted(range(len(scores)), key=lambda i: -scores[i])
    front = range(len(reader))
    value = [0.5 / log2(i + 2) + 0.5 / log2(reader.index(i) + 2) for i in front]
    final = sorted(front, key=lambda i: -value[i])
    return reader, value, final


class Inspection:
    def __init__(self, row):
        self.ids, self.old, self.new = row
        self.radius = radius(self.old)
        self.errors = [abs(x - y) for x, y in zip(self.old, self.new, strict=True)]
        self.box = box_change(self.old, self.errors)
        self.selected = 2 if len(self.ids) > 2 else 0
        self.original = ranking(self.old)
        self.boundary = None
        if self.radius.example:
            cap = self.radius.distance
            self.boundary = tuple(
                max(x - cap, min(x + cap, y)) for x, y in zip(self.old, self.radius.example)
            )
            require(
                (ranking(self.boundary)[2][0] != self.original[2][0]) == self.radius.attained,
                "Wrong boundary tie",
            )

    def variant(self, action):
        if action == "first":
            return self.old, "实测　原分批。读者只排已获准的几篇，融合时两路名次折扣各占一半。"
        if action == "last":
            return (
                self.new,
                "实测　使用不同的分批边界。文档和有效词元相同，重新把读者输出送入融合。",
            )
        if action == "single":
            vals = list(self.old)
            vals[self.selected] = self.new[self.selected]
            return tuple(
                vals
            ), "模拟　只把选中篇换成优化分批的分数，其他篇不动。点击表中另一行可更换文档。"
        if action == "box":
            if self.box:
                return (
                    self.box,
                    "模拟　每篇的偏移不超过各自两次实测的绝对差。这是一组能换第一的可能值，不是实测。",
                )
            return self.old, "逐篇误差范围内找不到能换第一的分数组合，保留原分数。"
        if not self.radius.example:
            return (
                self.old,
                "两篇等权时，前级第一即使被读者排到第二也能赢下平局。这里没有有限的换位临界值。",
            )
        if action == "edge":
            effect = (
                "这时已经可以换第一。"
                if self.radius.attained
                else "这时仍保留原首位，至少有一篇要再走一点。"
            )
            return self.boundary, "模拟　把各篇最大偏移限制在共同临界值。" + effect
        require(action == "example", "Unknown score panel")
        return (
            self.radius.example,
            "模拟　给出一组能换第一的分数。若临界点本身不能换位，示例会越过它一点。",
        )


class Viewer(tk.Frame):
    def __init__(self, w, data):
        super().__init__(w, bg=PAPER)
        self.pack(fill="both", expand=True)
        self.db, self.raw = data
        self.mode = "decision_dp"
        self.group = "first"
        self.key = START
        header = block(self, NAV)
        header.pack(fill="x")
        label(header, "Rank1    /    榜首为什么会换", 18, PAPER, True).pack(
            side="left", padx=20, pady=11
        )
        self.tag = label(header, "", 14, "#CDD9E3")
        self.tag.pack(side="right", padx=20)
        bar = block(self, PALE)
        bar.pack(fill="x")
        self.mode_menu = dropdown(bar, NAMES, self.mode, self.change_mode)
        self.mode_menu.pack(side="left", padx=(18, 10), pady=8)
        self.group_menu = dropdown(bar, GROUPS, self.group, self.change_group)
        self.group_menu.pack(side="left")
        self.prev = button(bar, "上一题", lambda: self.cycle(-1))
        self.prev.pack(side="left", padx=(14, 2))
        self.next = button(bar, "下一题", lambda: self.cycle(1))
        self.next.pack(side="left")
        self.counter = label(bar, "", 14, MUTED)
        self.counter.pack(side="left", padx=10)
        self.name = label(bar, "", 16, INK, True)
        self.name.pack(side="right", padx=20)
        row = block(self)
        row.pack(fill="x", padx=18, pady=8)
        self.views = {}
        for key, name in VIEWS.items():
            v = button(row, name, lambda a=key: self.show(a), size=15, padx=11)
            self.views[key] = v
            v.pack(side="left", padx=(0, 6))
        label(row, "点行切换文档", 13, MUTED).pack(side="right", padx=(0, 3))
        head = block(self)
        head.pack(fill="x", padx=20, pady=(2, 8))
        self.winner = label(head, "", 20, TEAL, True)
        self.winner.pack(side="left")
        self.note = label(head, "", 15, BODY)
        self.note.pack(side="right")
        self.canvas = tk.Canvas(self, bg=PAPER, highlightthickness=0, bd=0, height=200)
        self.canvas.pack(fill="both", expand=True, padx=18)
        self.canvas.bind("<Configure>", lambda e: self.draw())
        self.canvas.bind("<Button-1>", self.pick)
        explain = block(self, PALE)
        explain.pack(side="bottom", fill="x")
        self.summary = label(explain, "", 15, INK, True)
        self.summary.pack(anchor="w", padx=20, pady=(12, 5))
        self.control = label(explain, "", 14, BODY)
        self.control.pack(anchor="w", padx=20, pady=2)
        self.hint = label(explain, "", 14, MUTED)
        self.hint.pack(anchor="w", padx=20, pady=(3, 12))
        w.bind("<Left>", lambda e: self.cycle(-1))
        w.bind("<Right>", lambda e: self.cycle(1))
        self.refresh()

    def change_group(self, group):
        self.group = group
        self.refresh()

    def change_mode(self, mode):
        self.mode = mode
        self.refresh()

    def cycle(self, step):
        self.open(self.keys[(self.keys.index(self.key) + step) % len(self.keys)])

    def refresh(self):
        db = self.db[self.mode]
        self.keys = [
            q
            for q, d in db.items()
            if self.group == "all"
            or (d["changed"] if self.group == "first" else not d["individual"])
        ]
        changes = sum(d["changed"] for d in db.values())
        self.tag.configure(text=f"A100   /   {len(db)} 道不同问题   ·   {changes} 道首位改变")
        self.open(self.key if self.key in self.keys else self.keys[0])

    def open(self, key):
        self.key = key
        self.study = Inspection(self.raw[self.mode, key])
        self.name.configure(text=key)
        self.counter.configure(text=f"{self.keys.index(key) + 1} / {len(self.keys)}")
        self.show("first")

    def show(self, action):
        self.action = action
        for key, b in self.views.items():
            b.configure(bg=NAV if action == key else PALE, fg=PAPER if action == key else BLUE)
        study = self.study
        self.values, desc = study.variant(action)
        self.result = ranking(self.values)
        old, now = study.original[2][0], self.result[2][0]
        self.winner.configure(
            text=f"第一名    #{study.ids[old]}   →   #{study.ids[now]}",
            fg=TEAL if old == now else RED,
        )
        self.note.configure(text="箭头按读者名次连接    /    表格保留前级顺序")
        d = study.radius
        cap = "无穷大" if d.distance is None else f"{float(d.distance):.9f}"
        move = max(abs(x - y) for x, y in zip(study.old, self.values))
        self.summary.configure(
            text=f"共同偏移临界值    {cap}         当前最大偏移    {float(move):.9f}         逐篇误差内    "
            + ("能构造换位" if study.box else "首位不变")
        )
        self.control.configure(text=desc)
        self.hint.configure(
            text="逐篇误差取两次实测分数之差的绝对值。显示值四舍五入，判断用原数。此处不评价相关性，也不保证下次计算的误差范围。"
        )
        self.draw()

    def pick(self, event):
        for x0, y0, x1, y1, i in self.targets:
            if x0 <= event.x < x1 and y0 <= event.y < y1:
                self.study.selected = i
                self.show("single")
                break

    def draw(self):
        c = self.canvas
        c.delete("all")
        w, h = c.winfo_width(), c.winfo_height()
        if w < 10 or h < 10 or not hasattr(self, "result"):
            return
        s = self.study
        n = len(s.ids)
        row = min(54, (h - 42) / n)
        self.targets = []

        def txt(x, y, t, size=14, col=BODY, bold=False, anchor="w"):
            c.create_text(
                x * w,
                y,
                text=t,
                font=face(size, "bold" if bold else "normal"),
                fill=col,
                anchor=anchor,
            )

        xcols = (0.356, 0.422, 0.536, 0.666, 0.785, 0.888, 0.986)
        c.create_rectangle(0, 0, w, 31, outline="", fill=PALE)
        txt(0.008, 15, "原读者榜", 14, MUTED, True)
        txt(0.311, 15, "当前读者榜", 14, MUTED, True, "e")
        for x, name in zip(
            xcols, ("前级", "文档", "原分差", "当前分差", "读者位次", "融合分", "最终位次")
        ):
            txt(x, 15, name, 14, MUTED, True, "e")
        extra = h - 42 - n * row
        y0 = 36 if extra >= 124 else 36 + min(extra / 2, 9)
        c.create_line(0.32 * w, 0, 0.32 * w, y0 + n * row, fill=RULE)
        if extra >= 124:
            # Compare the incumbent with its current rival. Each component is
            # drawn on the same 0-to-1 scale, including when scores are tied.
            old, now = s.original[2][0], self.result[2][0]
            first, second = now, old if now != old else self.result[2][1]
            baseline = y0 + n * row + max(27, (extra - 64) / 2)
            equal = self.result[1][first] == self.result[1][second]
            txt(0.012, baseline, "融合分拆解", 15, INK, True)
            txt(0.162, baseline, "前级贡献", 14, BLUE, True)
            txt(0.292, baseline, "读者贡献", 14, TEAL, True)
            state = (
                "两篇同分，前级靠前的一篇胜出"
                if equal
                else ("现首位与原首位" if now != old else "当前前两名")
            )
            txt(0.982, baseline, state, 14, MUTED, False, "e")
            for k, i in enumerate((first, second)):
                y = baseline + 33 + k * 30
                front = 0.5 / log2(i + 2)
                total = self.result[1][i]
                txt(0.012, y, "#" + s.ids[i], 15, INK, i == first)
                txt(0.162, y, f"{front:.5f}", 15, BLUE)
                txt(0.292, y, f"{total - front:.5f}", 15, TEAL)
                for start, end, col in [(0, 1, PALE), (0, front, BLUE), (front, total, TEAL)]:
                    c.create_rectangle(
                        w * (0.40 + 0.48 * start),
                        y - 6,
                        w * (0.40 + 0.48 * end),
                        y + 6,
                        outline="",
                        fill=col,
                    )
                txt(0.982, y, f"{total:.5f}", 15, INK, i == first, "e")

        def pos(i):
            return y0 + row * (i + 0.5)

        for i, doc in enumerate(s.ids):
            y = pos(i)
            a, b = s.original[0].index(i), self.result[0].index(i)
            win = self.result[2][0] == i
            active = s.selected == i
            touch = s.old[i] != self.values[i]
            dark = TEAL if active else INK
            arrow = TEAL if active else RED if a != b else "#B3C0CB"
            c.create_line(
                0.102 * w,
                pos(a),
                0.217 * w,
                pos(b),
                fill=arrow,
                width=2.4 if a != b or active else 1.2,
                arrow="last",
                arrowshape=(7, 8, 3),
            )
            for x, yx, anchor in [(0.009, pos(a), "w"), (0.31, pos(b), "e")]:
                txt(x, yx, "#" + doc, 14, dark, active, anchor)
            left = 0.322 * w
            if active or win:
                c.create_rectangle(
                    left,
                    y - row / 2,
                    w,
                    y + row / 2,
                    outline="",
                    fill=TINT if active else "#F0F4FA",
                )
            c.create_line(left, y + row / 2, w, y + row / 2, fill=RULE)
            values = (
                str(i + 1),
                "#" + doc,
                f"{float(s.old[i]):.7f}",
                f"{float(self.values[i]):.7f}",
                f"{a + 1} → {b + 1}",
                f"{self.result[1][i]:.5f}",
                str(self.result[2].index(i) + 1),
            )
            for j, (x, v) in enumerate(zip(xcols, values)):
                col = RED if (j == 3 and touch) or (j == 4 and a != b) else dark
                txt(x, y, v, 14, col, win or active, "e")
            self.targets.append((left, y - row / 2, w, y + row / 2, i))


def main():
    configure_windows()
    data = load()
    w = tk.Tk()
    w.title("Rank1   /   分批与排序")
    w.minsize(1040, 638)
    w.geometry(f"{min(1320, w.winfo_screenwidth() - 55)}x{min(760, w.winfo_screenheight() - 82)}")
    Viewer(w, data)
    w.mainloop()


if __name__ == "__main__":
    main()
