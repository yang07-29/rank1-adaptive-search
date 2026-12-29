"""A manual, price-neutral intervention on one frozen community batch."""

import tkinter as tk

from .desktop import block, button, label
from .exchange import DEPTHS, UNIT
from .exchange_replay import affected, reveal, timeline
from .view import BLUE, BODY, INK, MUTED, PALE, PAPER, RED, RULE, TEAL, TINT, face, fit


def signed(value):
    return f"{value:+.6f}" if abs(value) >= 0.5e-6 else "0.000000"


def tone(value):
    return TEAL if value > 1e-12 else RED if value < -1e-12 else BODY


class Experiment:
    """While hidden, the result pane only depends on scores frozen before evaluation."""

    def __init__(self, studio):
        self.app = studio
        self.archive = studio.archive
        info = studio.case_result
        self.g, self.q = info["key"].split("/")
        exchange = self.archive.exchanges
        self.plans = exchange.plans[self.g]
        self.n = len(self.plans)
        self.options = exchange.options(self.g, self.q)
        self.old = self.plans[self.q]["counts"]["decision_dp"]
        self.frame = root = block(studio.page)
        root.place(x=0, y=0, relwidth=1, relheight=1)
        root.lift()
        nav = block(root, PALE, height=52)
        nav.pack(fill="x")
        nav.pack_propagate(False)
        self.back = button(nav, "‹  返回排名", studio.exit_exchange, 15, BLUE, PAPER, True)
        self.back.pack(side="left", padx=(25, 18))
        label(nav, f"预算交换    /    {self.g}    /    #{self.q}", 15, INK, True).pack(side="left")
        label(nav, f"本社区 {self.n:,} 题     Qwen 总额 {self.n * 6:,} 对", 15, MUTED).pack(
            side="right", padx=26
        )
        self.question = label(root, "", 21, INK, True)
        self.question.pack(fill="x", padx=28, pady=(18, 12))
        self.title = info["question"] if info["question"] != info["key"] else f"问题 #{self.q}"
        self.question.bind("<Configure>", lambda e: self.fit_title())
        controls = block(root)
        controls.pack(fill="x", padx=28)
        label(controls, f"原定 {self.old} 篇，改为", 16, BODY).pack(side="left", padx=(0, 10))
        self.buttons = {}
        for depth, value in zip(DEPTHS, self.options, strict=True):
            b = button(
                controls, f"{depth} 篇", lambda d=depth: self.choose(d), 16, BLUE, PALE, True, 18, 6
            )
            b.pack(side="left", padx=(0, 6))
            self.buttons[depth] = b
            if value is None:
                b.configure(state="disabled")
        self.check = button(controls, "核对实际得分", self.toggle, 16, PAPER, BLUE, True, 17, 6)
        self.check.pack(side="right")
        self.reset = button(controls, "恢复原方案", lambda: self.choose(self.old), 15, BLUE)
        self.reset.pack(side="right", padx=9)
        self.story = label(root, "", 15, MUTED)
        self.story.pack(fill="x", padx=28, pady=(12, 15))
        rule = block(root, RULE, height=1)
        rule.pack(fill="x", padx=28)
        self.table = block(root)
        self.table.pack(fill="x", padx=28)
        self.headers = (
            "问题编号",
            "原篇数",
            "新篇数",
            "阅读增减",
            "预测变化",
            "实测变化",
            "首位文档编号",
        )
        self.cells = []
        for j in range(len(self.headers)):
            weight = (17, 10, 10, 12, 16, 16, 19)[j]
            self.table.columnconfigure(j, weight=weight, uniform="cols")
        for i in range(7):
            row = []
            for j, title in enumerate(self.headers):
                cell = label(
                    self.table,
                    title if i == 0 else "",
                    14 if i == 0 else 16,
                    MUTED if not i else INK,
                    i == 6,
                )
                cell.configure(anchor="w" if j == 0 else "e", padx=10, pady=7)
                cell.grid(row=i, column=j, sticky="ew")
                row.append(cell)
            self.cells.append(row)
        self.note = label(root, "", 15, INK, True)
        self.note.pack(fill="x", padx=28, pady=(12, 4))
        label(
            root,
            "变化量均为新方案减原方案，按题计算 nDCG@10。合计只加表中各行。前级另计每题 10 对。",
            14,
            MUTED,
        ).pack(fill="x", padx=28, pady=(4, 2))
        label(
            root,
            "分配只使用预测。点击核对后，才用已保存的排名和标注计分。按 Esc 返回。",
            14,
            MUTED,
        ).pack(fill="x", padx=28, pady=(2, 6))
        self.chart = tk.Canvas(root, bg=PAPER, height=1, width=1, bd=0, highlightthickness=0)
        self.chart.pack(fill="both", expand=True, padx=28, pady=(6, 8))
        self.chart.bind("<Configure>", self.paint)
        self.lines = []
        self.revealed = False
        self.choose(self.old)
        self.buttons[self.old].focus_set()

    def fit_title(self):
        self.question.configure(
            text=fit(self.title, self.question.winfo_width() - 6, face(21, "bold"))
        )

    def choose(self, depth):
        self.choice = self.options[DEPTHS.index(depth)]
        self.revealed = False
        self.render()

    def toggle(self):
        self.revealed = not self.revealed
        self.render()

    def render(self):
        c = self.choice
        for depth, b in self.buttons.items():
            on = depth == c["forced"]
            b.configure(bg=TEAL if on else PALE, fg=PAPER if on else BLUE)
        self.check.configure(text="收起实际得分" if self.revealed else "核对实际得分")
        rows = affected(c)
        outcome = None
        if self.revealed:
            rankings, _ = self.archive.data(self.g)
            outcome = reveal(c, self.plans, rankings, self.archive.labels[self.g])
        n = len(c["changed"])
        if not n:
            text = "先选一个不同的篇数。其余问题会重新分配阅读额度，保证社区总额不变。"
        else:
            text = (
                f"共改动 {n} 题。预测本题 {signed(c['focal_delta'] / UNIT)}，"
                f"其他题合计 {signed(c['others_delta'] / UNIT)}。在同样好的分配中，优先少改题。"
            )
        self.story.configure(text=text)
        old = sum(z["before"] for z in rows)
        new = sum(z["after"] for z in rows)
        for i, row in enumerate(self.cells[1:6]):
            active = i < len(rows)
            actual = outcome["rows"][i] if outcome and active else None
            if active:
                data = rows[i]
                k = data["after"] - data["before"]
                prediction = data["predicted_delta"] / UNIT
                first = "—"
                if actual:
                    before, after = actual["earlier"], actual["later"]
                    first = before if before == after else f"{before} → {after}"
                values = [
                    ("本题  " if i == 0 else "") + data["qid"],
                    str(data["before"]),
                    str(data["after"]),
                    f"{k:+d}" if k else "0",
                    signed(prediction),
                    signed(actual["delta"]) if actual else "—",
                    first,
                ]
                colors = {
                    3: tone(k),
                    4: tone(prediction),
                    5: tone(actual["delta"]) if actual else MUTED,
                }
            for j, widget in enumerate(row):
                if active:
                    widget.configure(
                        text=values[j],
                        bg=TINT if i == 0 else PALE if i % 2 else PAPER,
                        fg=colors.get(j, INK),
                        font=face(14 if j == 6 else 16, "bold" if not i else "normal"),
                    )
                    widget.grid()
                else:
                    widget.grid_remove()
        total = [
            "合计",
            str(old),
            str(new),
            "0",
            signed(c["predicted_delta"] / UNIT),
            signed(outcome["total"]) if outcome else "—",
            "",
        ]
        for w, value in zip(self.cells[-1], total, strict=True):
            w.configure(text=value, bg=PALE, fg=INK)
        if outcome:
            s = f"全社区的平均分变化为 {outcome['total']:+.6f} ÷ {self.n:,} = {outcome['forum_delta']:+.9f}。"
            if abs(outcome["total"]) < 1e-12:
                s = "这些题的实测得分合计不变。换了篇数，也可能没有改变标注正例的名次。"
        elif n:
            s = "预测合计的减少量，是坚持这次换档要付出的代价。它不保证实测变化同向。"
        else:
            s = "指定新篇数后，表格会列出同时需要调整的题目。"
        self.note.configure(text=s)
        self.lines = (
            timeline(c, outcome, rankings, self.archive.labels[self.g]) if outcome else timeline(c)
        )
        self.paint()

    def paint(self, _event=None):
        """Never read predictions or judgments on resize, and never draw partial rows."""
        c = self.chart
        c.delete("all")
        w, h = c.winfo_width(), c.winfo_height()
        n = len(self.lines)
        if not n or h < 52 + 23 * n or w < 800:
            return

        def text(x, y, title, color=BODY, size=14, bold=False, anchor="w"):
            font = face(size, "bold" if bold else "normal")
            c.create_text(x, y, text=title, fill=color, font=font, anchor=anchor)

        c.create_line(0, 0, w, 0, fill=RULE)
        text(0, 20, "前十个位置", INK, 16, True)
        key = "蓝线内为 Qwen 已读范围"
        if self.revealed:
            key += "      绿色数字为标注正例的排名      右侧为 nDCG@10"
        else:
            key += "      点击核对后显示正例位置与得分"
        text(w - 1, 20, key, MUTED, 14, anchor="e")
        start = max(106, w * 0.115)
        gap = (w - start + 20) / 2
        cell = (gap - 105) / 10
        pitch = min(42, (h - 50) / n)
        for i, (q, old, new) in enumerate(self.lines):
            y = 46 + (i + 0.5) * pitch
            text(0, y, q, INK, 15, not i)
            for j, (depth, mask, value) in enumerate((old, new)):
                x0 = start + gap * j
                if not i:
                    text(x0, 41, "原分配" if not j else "指定篇数后", BLUE, 14, True)
                radius = min(13, (pitch - 5) / 2)
                for k in range(10):
                    left = x0 + cell * k
                    pos = mask and mask[k]
                    c.create_rectangle(
                        left,
                        y - radius,
                        left + cell - 3,
                        y + radius,
                        outline="",
                        fill=TEAL if pos else "#E6EFF6" if k < depth else PALE,
                    )
                    text(
                        left + (cell - 3) * 0.5,
                        y,
                        str(k + 1),
                        PAPER if pos else BLUE if k < depth else MUTED,
                        14,
                        bool(pos),
                        "center",
                    )
                c.create_line(x0, y + radius, x0 + cell * depth - 3, y + radius, fill=BLUE, width=2)
                label_value = f"{depth} 篇" if value is None else f"{value:.4f}"
                text(x0 + gap - 22, y, label_value, INK, 15, True, "e")
