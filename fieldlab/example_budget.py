"""Six real probe outputs. Explore a fixed bill versus a ceiling without pretending to score quality."""

import tkinter as tk

from .batch_lab import DEPTHS
from .example_batch import Plan, TITLES
from .desktop import block, button, label
from .view import BODY, BLUE, INK, MUTED, PALE, PAPER, RED, RULE, TEAL, TINT, face


class BudgetDesk(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, bg=PAPER)
        self.plan = Plan()
        self.choice = [6] * 6
        self.ceiling = False
        top = block(self, PALE)
        top.pack(fill="x")
        row = block(top, PALE)
        row.pack(fill="x", padx=24, pady=(14, 8))
        self.back = button(row, "‹  返回读者对照", self.place_forget, 14, BLUE, PAPER, True)
        self.back.pack(side="left", padx=(0, 24))
        self.rules = []
        for k, name in enumerate(("正好 36 篇", "最多 36 篇")):
            b = button(row, name, lambda c=bool(k): self.rule(c), 15, INK, PAPER, True)
            b.pack(side="left", padx=(0, 5))
            self.rules.append(b)
        self.solve = button(row, "计算最优分配", self.apply, 15, PAPER, TEAL, True, padx=18)
        self.solve.pack(side="right")
        self.reset = button(row, "恢复均分", lambda: self.pick([6] * 6), 15, BLUE)
        self.reset.pack(side="right", padx=8)
        self.help = label(top, "点每行的数字分配篇数。格内是模型相对只读两篇的预测收益。", 15, BODY)
        self.help.pack(anchor="w", padx=26, pady=(0, 15))
        footer = block(self, PALE)
        footer.pack(fill="x", side="bottom")
        self.message = label(footer, "", 15, TEAL, True)
        self.message.pack(anchor="w", padx=24, pady=(10, 4))
        self.note = label(
            footer,
            "自由提问，未提供相关性标注。只重算预测和输入长度。其他分配没有新增模型打分。",
            13,
            MUTED,
        )
        self.note.pack(anchor="w", padx=24, pady=(0, 12))
        stat = block(self)
        stat.pack(fill="x", padx=25, pady=(14, 10))
        self.balance = label(stat, "", 19, INK, True)
        self.balance.pack(side="left")
        self.payoff = label(stat, "", 16, INK, True)
        self.payoff.pack(side="right")
        self.cells = {}
        self.total = []
        grid = block(self)
        grid.pack(fill="both", expand=True, padx=24, pady=(0, 8))
        grid.columnconfigure(0, weight=3, minsize=220)
        for c in range(1, 7):
            grid.columnconfigure(c, weight=1, minsize=90)
        for j, text in enumerate(["英文题意", *(str(n) + " 篇" for n in DEPTHS), "输入词元"]):
            label(grid, text, 14, MUTED, True).grid(
                column=j, row=0, sticky="w" if not j else "", pady=(1, 10)
            )
        for i, text in enumerate(TITLES):
            r = i * 2 + 1
            block(grid, RULE, height=1).grid(row=r, column=0, columnspan=7, sticky="ew")
            grid.rowconfigure(r + 1, weight=1, minsize=43)
            title = label(grid, f"{i + 1:02}     {text}", 15, INK, True)
            title.grid(row=r + 1, column=0, sticky="w")
            title.bind("<Enter>", lambda e, q=i: self.detail(q))
            for j, n in enumerate(DEPTHS):
                v = self.plan.values[i][j]
                b = button(
                    grid,
                    "0" if not j else f"{v:+.4f}",
                    lambda q=i, k=n: self.choose(q, k),
                    16,
                    BODY,
                    PAPER,
                    padx=0,
                    pady=0,
                )
                b.configure(font=face(16, "normal", "Consolas"))
                b.grid(row=r + 1, column=j + 1, padx=2, pady=3, sticky="nsew")
                b.bind("<Enter>", lambda e, q=i: self.detail(q))
                self.cells[i, n] = b
            tag = label(grid, "", 16, BODY)
            tag.grid(row=r + 1, column=6)
            self.total.append(tag)
        self.draw()

    def detail(self, q):
        self.help.configure(text=self.plan.queries[q])

    def rule(self, ceiling):
        self.ceiling = ceiling
        self.draw()

    def choose(self, q, n):
        self.choice[q] = n
        self.draw()

    def apply(self):
        self.pick(self.plan.best(self.ceiling))

    def pick(self, counts):
        self.choice = list(counts)
        self.draw()

    def draw(self):
        n, tokens, estimate, lengths = self.plan.bill(self.choice)
        for j, b in enumerate(self.rules):
            on = bool(j) == self.ceiling
            b.configure(bg=TEAL if on else PAPER, fg=PAPER if on else BLUE)
        for (i, k), b in self.cells.items():
            chosen = k == self.choice[i]
            b.configure(
                bg=TINT if chosen else PAPER,
                fg=TEAL if chosen else BODY,
                font=face(16, "bold" if chosen else "normal", "Consolas"),
            )
        for item, length in zip(self.total, lengths, strict=True):
            item.configure(text=f"{length:,}")
        feasible = n == 36 or (self.ceiling and n < 36)
        self.balance.configure(text=f"已选 {n} 篇    /    36 篇", fg=INK if feasible else RED)
        self.payoff.configure(
            text=f"{tokens:,} 个输入词元      ·      预测收益合计  {estimate:+.5f}"
        )
        self.help.configure(text="点数字换档位。格内是相对读两篇的预测收益，移到行上可看英文问题。")
        if not feasible:
            message = (
                f"超出 {n - 36} 篇。先在其他问题里省一点。"
                if n > 36
                else (f"还差 {36 - n} 篇。正好用完时，不能把剩余额度留给下一批。")
            )
        elif self.choice == self.plan.record:
            message = "这就是实测的分配。Qwen 先读 12 对，再补 24 对。前级另读 60 对。"
        elif self.ceiling and self.choice == self.plan.best(True):
            message = f"允许剩余时，模型选择少读 {36 - n} 篇。对新计划只估算了成本和收益。"
        else:
            best = self.plan.bill(self.plan.best(self.ceiling))[2]
            message = f"分配可行。当前预测收益总和与最优值相差 {abs(best - estimate):.5f}。"
        self.message.configure(text=message, fg=TEAL if feasible else RED)
