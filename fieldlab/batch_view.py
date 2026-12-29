"""A pauseable, two-stage budget experiment. No third-party dependencies for replay."""

from random import Random
import tkinter as tk

from .batch_lab import FrozenBatch, PhysicalBatch
from .desktop import block, button, label, SAMPLES
from .view import (
    BODY,
    BLUE,
    INK,
    MUTED,
    NAV,
    PALE,
    PAPER,
    RED,
    RULE,
    TEAL,
    TINT,
    Results,
    face,
    rule,
    title,
)


class BatchBoard(tk.Frame):
    def __init__(self, app):
        super().__init__(app.w, bg=PAPER)
        self.app = app
        self.working = self.physical = False
        self.average = 6
        self.trial = None
        self.random = Random(42)
        self.routes = []
        self.main = block(self)
        self.main.pack(fill="both", expand=True)
        self.detail = block(self)
        self.create_input()
        self.create_output()
        self.create_detail()

    def create_input(self):
        band = block(self.main, PALE)
        band.pack(fill="x")
        row = block(band, PALE)
        row.pack(fill="x", padx=28, pady=(14, 9))
        self.modes = {}
        for physical, text in [(False, "用冻结问题重算"), (True, "用本机模型实测")]:
            b = button(row, text, lambda v=physical: self.mode(v), 15, TEAL, PAPER, True)
            b.pack(side="left", padx=(0, 6))
            self.modes[physical] = b
        self.reset_btn = button(row, "随机换一批", self.reset, 14, BLUE)
        self.reset_btn.pack(side="left", padx=12)
        self.averages = {}
        for k in (8, 6, 4):
            b = button(row, str(k) + " 篇", lambda k=k: self.set_average(k), 14, BODY, PAPER)
            b.pack(side="right", padx=2)
            self.averages[k] = b
        label(row, "每题平均", 14, MUTED).pack(side="right", padx=12)
        core = block(band, PALE)
        core.pack(fill="x", padx=28, pady=(0, 14))
        aside = block(core, PALE, width=292, height=135)
        aside.pack(side="right", fill="y", padx=(20, 0))
        aside.pack_propagate(False)
        self.go = button(aside, "先分配预算", self.plan, 16, PAPER, TEAL, True)
        self.go.pack(side="top", fill="x", ipady=3)
        self.reveal_btn = button(aside, "再看结果", self.reveal, 16, PAPER, NAV, True)
        self.reveal_btn.pack(fill="x", pady=(7, 5), ipady=2)
        self.explain = label(aside, "每行一题，输入 2 至 6 行", 13, MUTED)
        self.explain.pack(side="top", anchor="w")
        border = block(core, RULE)
        border.pack(fill="both", expand=True)
        self.box = tk.Text(
            border,
            bg=PAPER,
            fg=INK,
            font=face(15, "normal", "Consolas"),
            height=6,
            wrap="none",
            padx=12,
            pady=6,
            bd=0,
            undo=True,
            insertbackground=TEAL,
            highlightthickness=0,
            selectbackground=TEAL,
            selectforeground=PAPER,
        )
        self.box.pack(fill="both", expand=True, padx=1, pady=1)
        self.box.bind("<<Modified>>", self.modified)
        self.box.bind("<Control-Return>", lambda e: self.plan())
        self.box.bind("<Control-a>", self.select_all)

    def create_output(self):
        footer = block(self.main, PALE, height=39)
        footer.pack(fill="x", side="bottom")
        footer.pack_propagate(False)
        self.foot = label(footer, "", 14, MUTED)
        self.foot.pack(side="left", padx=28)
        bar = block(self.main, height=59)
        bar.pack(fill="x")
        bar.pack_propagate(False)
        self.status = label(bar, "", 17, INK, True)
        self.status.pack(side="left", padx=28)
        self.summary = label(bar, "", 14, TEAL, True)
        self.summary.pack(side="right", padx=28)
        self.chart = tk.Canvas(self.main, bg=PAPER, bd=0, highlightthickness=0)
        self.chart.pack(fill="both", expand=True)
        self.chart.bind("<Configure>", lambda e: self.draw())
        self.chart.bind("<Button-1>", self.open_row)
        self.chart.bind(
            "<Motion>", lambda e: self.chart.configure(cursor="hand2" if self.target(e) else "")
        )
        self.style()
        self.clear()

    def create_detail(self):
        bar = block(self.detail, PALE)
        bar.pack(fill="x")
        button(bar, "‹  返回批次", self.back, 16, BLUE, PALE, True).pack(side="left", padx=18, pady=12)
        self.caption = label(bar, "", 16, INK, True)
        self.caption.pack(side="left", fill="x", expand=True, padx=(0, 22))
        actions = block(self.detail)
        actions.pack(fill="x", padx=28, pady=9)
        self.action_list = block(actions)
        self.action_list.pack(side="left")
        self.cost = label(actions, "", 14, INK, True)
        self.cost.pack(side="right")
        block(self.detail, RULE, height=1).pack(fill="x")
        self.results = Results(self.detail)
        self.results.pack(fill="both", expand=True)

    def select_all(self, e):
        self.box.tag_add("sel", "1.0", "end-1c")
        return "break"

    def ready(self):
        if self.app.mode != "batch":
            return
        if self.physical:
            state = self.app.state
        elif self.app.archive:
            state = f"可选 {len(self.app.archive.flags):,} 题"
        else:
            state = "尚未载入实验记录"
        self.app.status.configure(text=state)
        if (
            not self.physical
            and self.app.archive
            and not self.box.get("1.0", "end-1c").strip()
            and not self.working
        ):
            self.reset()
        self.style()

    def style(self):
        live = self.physical
        for v, b in self.modes.items():
            b.configure(fg=PAPER if v == live else INK, bg=TEAL if v == live else PAPER)
        for k, b in self.averages.items():
            b.configure(
                fg=PAPER if k == self.average else INK,
                bg=TEAL if k == self.average else PAPER,
                state="disabled" if self.working or (live and k != 6) else "normal",
            )
        self.go.configure(
            text="先读两篇，分配预算" if live else "先分配预算",
            state="disabled" if self.working else "normal",
        )
        self.reveal_btn.configure(
            text="按计划继续读" if live else "揭晓实际得失",
            state="normal"
            if self.trial and not self.trial.revealed and not self.working
            else "disabled",
            disabledforeground="#A8BCCB",
        )
        self.reset_btn.configure(text="填入示例" if live else "随机换一批")
        self.explain.configure(
            text="每行一个英文问题，共 2 至 6 行" if live else "每行一个社区/题号，共 2 至 6 行"
        )
        for b in [self.reset_btn, *self.modes.values()]:
            b.configure(state="disabled" if self.working else "normal")
        self.box.configure(state="disabled" if self.working else "normal")

    def mode(self, live):
        if self.working or live == self.physical:
            return
        if live and (
            not self.app.options.root or self.app.options.retrieval_only or self.app.options.baseline
        ):
            self.error("实时分配需载入与分配器一起冻结的前级和 Qwen 模型。")
            return
        self.physical = live
        self.average = 6
        if live:
            self.app.load_if_needed()
        self.reset()
        self.ready()

    def set_average(self, k):
        if not self.working and not self.physical and self.average != k:
            self.average = k
            self.clear()

    def replace(self, lines):
        self.box.delete("1.0", "end")
        self.box.insert("1.0", "\n".join(lines))
        self.box.edit_modified(False)
        self.clear()

    def reset(self):
        if self.working:
            return
        if self.physical:
            self.replace([q for _, q in SAMPLES])
        elif self.app.archive:
            self.replace(self.random.sample(list(self.app.archive.flags), 6))
        else:
            self.replace([])

    def modified(self, e=None):
        if self.box.edit_modified():
            self.box.edit_modified(False)
            if not self.working:
                self.clear()

    def clear(self):
        self.trial = None
        self.status.configure(text="同一批问题，怎么分有限的阅读机会？", fg=INK)
        self.summary.configure(text="")
        self.foot.configure(
            text=(
                "本机前向。先读两篇，再按分配补读。问题没有标注，不计算准确率。"
                if self.physical
                else "只用冻结的预测值重新分配。自选批次不参与正式评测，非六篇预算属于探索。"
            )
        )
        self.style()
        self.draw()

    def error(self, msg):
        self.clear()
        self.status.configure(text=msg[:72], fg=RED)

    def start(self, msg, callback):
        self.working = True
        self.status.configure(text=msg, fg=INK)
        self.summary.configure(text="")
        self.style()
        self.app.start("batch", callback)

    def plan(self):
        if self.working:
            return "break"
        lines = self.box.get("1.0", "end-1c").splitlines()
        self.clear()
        if self.physical:
            if not self.app.engine or self.app.busy:
                self.error("请等模型和当前搜索就绪后再试。")
            else:
                self.start("正在召回候选，每题先读两篇", lambda: PhysicalBatch(self.app.engine, lines))
        elif not self.app.archive:
            self.error("请等待实验记录载入，或确认使用了完整仓库。")
        else:
            self.start("正在按总预算求解", lambda: FrozenBatch(self.app.archive, lines, self.average))
        return "break"

    def reveal(self):
        if self.trial and not self.trial.revealed and not self.working:
            if self.physical and self.app.busy:
                self.status.configure(text="待单题实时搜索完成后可继续。", fg=RED)
                return
            self.start(
                "正在补读获批的候选" if self.physical else "正在查对标注与冻结排序", self.trial.reveal
            )

    def finished(self, trial, err):
        self.working = False
        if err:
            self.error(str(err))
            return
        self.trial = trial
        self.style()
        n = len(trial.keys)
        limit = self.average * n
        if trial.revealed:
            s = trial.summary
            self.status.configure(
                text=f"已读 {s['total']} 篇  /  预算 {limit} 篇     ·     点一行查排序"
            )
            if self.physical:
                self.summary.configure(
                    text=f"Qwen {s['tokens']:,} tokens     ·     前级 {s['front']} 对     ·     两段合计 {s['ms']:,.0f} ms"
                )
                self.foot.configure(
                    text=f"首次 {s['passes'][0]} 对，再读 {s['passes'][1]} 对。耗时不含等待操作的时间。右侧为前级与重排的首篇编号。"
                )
            else:
                u, v = s["scores"]
                self.summary.configure(
                    text=f"均分与自选分配   nDCG@10   {u:.4f} → {v:.4f}    ({v - u:+.4f})"
                )
                a, b = s["tokens"]
                self.foot.configure(
                    text=f"均分与自选分配的 Qwen 输入为 {a:,} 和 {b:,} tokens。分数仅对这 {n} 题取均值，整社区统计请查实验报告。"
                )
        else:
            self.status.configure(text=f"{n} 题   ×   平均 {self.average} 篇     =     {limit} 篇")
            if self.physical:
                self.summary.configure(
                    text=f"实读 {2 * n} 篇    ·    {trial.first_tokens:,} tokens     /     尚未读取剩余 {4 * n} 篇"
                )
            else:
                self.summary.configure(
                    text=f"已分配 {sum(trial.counts.values())} 篇     ·     尚未揭晓实际得失"
                )
            self.foot.configure(
                text="每列是相对读两篇的模型效用估计。绿色是整批联合选择，单题可能放弃自己的最高分。"
            )
        self.draw()

    def draw(self):
        c = self.chart
        c.delete("all")
        self.routes = []
        w, h = c.winfo_width(), c.winfo_height()
        if w < 650 or h < 120:
            return
        t = self.trial
        if not t:
            rule(c, 0, 0, w)
            lines = [
                (
                    "01",
                    "选择一批问题",
                    "可改写上方英文问题。系统先真实检索，再给每题两次阅读机会。"
                    if self.physical
                    else "可以替换任意一行。题号来自实验复盘，支持跨社区组合。",
                ),
                (
                    "02",
                    "观察五种深度的收益",
                    "系统同时考虑整批问题。如果某题多读两篇，就要从别处省下两篇。",
                ),
                (
                    "03",
                    "核对最终账单",
                    "再次点击才会计算未读文档的分数，未授权的文档始终跳过。"
                    if self.physical
                    else "揭晓后看哪几题受益、哪几题受损，也别漏掉输入长度的变化。",
                ),
            ]
            step = min(93, (h - 16) // 3)
            for j, (i, main, txt) in enumerate(lines):
                y = step * (j + 0.5) + 8
                title(c, 30, y, i, 17, TEAL, True, family="Consolas")
                title(c, 84, y, main, 16, INK, True)
                title(c, 308, y, txt, 15, BODY, width=w - 340)
                rule(c, 28, y + step / 2, w - 28)
            return
        cell = min(91, int((w - 435) / 7.5))
        result = 191
        right = w - 28
        end = right - result
        start = end - 5 * cell - 80
        title(c, 28, 20, "问题", 14, MUTED, True)
        for j, k in enumerate((2, 4, 6, 8, 10)):
            title(c, start + (j + 0.5) * cell, 20, f"{k} 篇", 14, MUTED, True, anchor="center")
        title(c, end - 37, 20, "分配", 14, MUTED, True, anchor="center")
        last = (
            ("首篇变化" if t.physical else "均分 / 本批 nDCG")
            if t.revealed
            else ("前两篇分差" if t.physical else "实际得失")
        )
        title(c, right, 20, last, 14, MUTED, True, anchor="e")
        rule(c, 0, 40, w)
        step = min(76, (h - 43) // len(t.keys))
        for i, k in enumerate(t.keys):
            y = 40 + i * step
            cy = y + step / 2
            if t.revealed:
                self.routes.append((y, y + step, k))
            label_text = t.text[k]
            has_id = not t.physical and label_text != k and step >= 51
            title(c, 28, cy - (10 if has_id else 0), label_text, 15, INK, True, width=start - 40)
            if has_id:
                title(c, 28, cy + 12, k, 13, MUTED, family="Consolas")
            for j, v in enumerate(t.values[k]):
                chosen = (2 * j + 2) == t.counts[k]
                left = start + j * cell
                if chosen:
                    c.create_rectangle(
                        left + 1, y + 3, left + cell - 1, y + step - 3, fill=TINT, outline=""
                    )
                title(
                    c,
                    left + cell / 2,
                    cy,
                    f"{v:+.3f}" if j else "0",
                    15,
                    TEAL if chosen else BODY,
                    chosen,
                    anchor="center",
                    family="Consolas",
                )
            title(c, end - 37, cy, f"{t.counts[k]} 篇", 16, TEAL, True, anchor="center")
            if t.revealed:
                a, b = t.actual[k]
                if t.physical:
                    txt = f"#{a} → #{b}" if a != b else f"#{b}  不变"
                    tint = BLUE if a != b else MUTED
                else:
                    txt = f"{a:.3f} → {b:.3f}"
                    tint = TEAL if b > a else (RED if b < a else MUTED)
                title(c, right, cy, txt + "  ›", 14, tint, True, anchor="e")
            elif t.physical:
                a, b = t.visible[k]
                title(c, right, cy, f"{a:+.2f} / {b:+.2f}", 15, BODY, anchor="e", family="Consolas")
            else:
                title(c, right, cy, "待揭晓", 14, MUTED, anchor="e")
            rule(c, 28, y + step, right)

    def target(self, e):
        return next((k for top, bottom, k in self.routes if top <= e.y < bottom), None)

    def open_row(self, e):
        if k := self.target(e):
            self.inspect(k)

    def inspect(self, k):
        info = self.trial.cards[k]
        self.main.pack_forget()
        self.detail.pack(fill="both", expand=True)
        self.caption.configure(text=info["question"])
        for b in self.action_list.winfo_children():
            b.destroy()
        self.actions = {}
        options = [("joint", "初排")]
        if info["cfg"]["front"]:
            options.append(("fixed0", "前级"))
        if not self.physical:
            options.append(("uniform", f"均分 {self.average} 篇"))
        options.append(("session", f"本批 {self.trial.counts[k]} 篇"))
        for stage, name in options:
            b = button(self.action_list, name, lambda s=stage: self.switch(s), 15, BLUE, bold=True)
            b.pack(side="left", padx=(0, 5))
            self.actions[stage] = b
        self.results.open(info, "session")
        self.switch("session")

    def switch(self, stage):
        from .cases import quota, score

        self.results.switch(stage)
        for key, b in self.actions.items():
            b.configure(bg=TEAL if key == stage else PAPER, fg=PAPER if key == stage else BODY)
        info = self.results.info
        count = quota(stage, info["allocation"])
        tokens = sum(info["allocation"]["tokens"][:count])
        bill = f"该阶段用到 {count} 篇    /    {tokens:,} tokens"
        if not self.physical:
            value = score(info["orders"][stage], info["positives"])
            bill += f"    /    nDCG@10  {value:.4f}"
        self.cost.configure(text=bill)

    def back(self):
        self.detail.pack_forget()
        self.main.pack(fill="both", expand=True)
        self.draw()
