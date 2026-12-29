"""Matched temporal regression. All scores are local and individually inspectable."""

import tkinter as tk

from .contrast_data import SEEDS
from .desktop import block, button, label
from .intent import QUESTIONS, RIVAL, SHAPES, TARGET, audit
from .view import BLUE, BODY, INK, MUTED, PALE, PAPER, RED, RULE, TEAL, TINT

NAMES = {
    "base": "Qwen 基座",
    "parent": "原 LoRA",
    "mean": "双问平均",
    "hard": "困难侧加权",
    "mix": "等权回放",
    "grad": "投影梯度",
    "step": "投影实际步长",
}
HELP = {
    "base": "关闭适配器，只用原始读者。",
    "parent": "在 AskUbuntu 上训练，再从这里出发继续学习。",
    "mean": "两问损失直接取均值，不用旧任务梯度更新。",
    "hard": "两问都学，让当前较难的一问获得更多梯度。",
    "mix": "困难侧加权梯度与回放梯度各占一半。",
    "grad": "先移除和回放梯度冲突的分量，再交给 AdamW。",
    "step": "先让 AdamW 提议更新，再投影含权重衰减的参数位移。",
}


def key(method, seed):
    return method if method in ("base", "parent") else f"{method}-{seed}"


class Intent(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, bg=PAPER)
        self.raw, self.info = audit()
        self.form, self.width, self.seed, self.selected = 0, 10, 42, "parent"
        self.controls = {}
        top = block(self, PALE)
        top.pack(fill="x")
        tool = block(top, PALE)
        tool.pack(fill="x", padx=24, pady=(14, 11))
        self.back = button(tool, "‹  读者对照", self.place_forget, 14, BLUE, PAPER, True)
        self.back.pack(side="left", padx=(0, 16))
        self.group(tool, "form", {0: "原问与反问", 1: "互换 1", 2: "互换 2", 3: "互换 3"})
        self.condition = label(tool, "", 14, TEAL, True)
        self.condition.pack(side="right", padx=5)
        self.texts = []
        for side in ("A    保留终端", "B    保留命令"):
            r = block(top, PALE)
            r.pack(fill="x", padx=27, pady=(1, 7))
            label(r, side, 15, BLUE, True).pack(side="left", padx=(0, 21))
            t = label(r, "", 17, INK, True)
            t.pack(side="left")
            self.texts.append(t)
        block(top, PALE, height=5).pack()
        settings = block(self)
        settings.pack(fill="x", padx=26, pady=(9, 7))
        label(settings, "继续训练种子", 14, MUTED).pack(side="left", padx=(0, 6))
        self.group(settings, "seed", {n: str(n) for n in SEEDS})
        label(settings, "每批篇数", 14, MUTED).pack(side="left", padx=(18, 6))
        self.group(settings, "width", {n: str(n) for n in SHAPES})
        self.volume = label(settings, "", 14, MUTED)
        self.volume.pack(side="right", padx=5)
        foot = block(self, PALE)
        foot.pack(side="bottom", fill="x")
        self.focal = label(foot, "", 15, INK, True)
        self.focal.pack(anchor="w", padx=27, pady=(12, 4))
        self.calc = label(foot, "", 15, BLUE)
        self.calc.pack(anchor="w", padx=27, pady=2)
        label(
            foot,
            "只观察指定两篇能否随意图换位。首位另看全部十篇。四档指每批 10、5、2、1 篇。这是故障回放，无独立人工标注。",
            13,
            MUTED,
        ).pack(anchor="w", padx=27, pady=(4, 12))
        line = block(self)
        line.pack(fill="x", padx=27, pady=(3, 6))
        label(
            line,
            "A 问看停止命令的 #130700 领先多少，B 问看关闭终端的 #4004 领先多少。",
            14,
            BODY,
        ).pack(side="left")
        label(line, "点击任意一行核算分差", 14, BLUE).pack(side="right")
        table = block(self)
        table.pack(fill="both", expand=True, padx=23, pady=(0, 9))
        headings = (
            "读者",
            "A 问差值",
            "B 问差值",
            "A 问首位",
            "B 问首位",
            "两边均为正",
            "四档均为正",
        )
        for i, desc in enumerate(headings):
            table.columnconfigure(i, minsize=144 if i == 0 else 107, weight=1)
            label(table, desc, 14, MUTED).grid(row=0, column=i, sticky="w", padx=13, pady=(4, 6))
        block(table, RULE, height=1).grid(row=1, column=0, columnspan=7, sticky="ew")
        self.cells = {}
        for j, method in enumerate(NAMES, 1):
            table.rowconfigure(j * 2, minsize=27, weight=1, uniform="score")
            cells = []
            for i in range(7):
                b = button(
                    table,
                    "",
                    lambda k=method: self.change("selected", k),
                    15,
                    BLUE if i == 0 else BODY,
                    PAPER,
                    i == 0,
                    padx=12,
                    pady=0,
                )
                b.configure(anchor="w", takefocus=int(i == 0))
                b.grid(row=j * 2, column=i, sticky="nsew")
                cells.append(b)
            block(table, RULE, height=1).grid(row=j * 2 + 1, column=0, columnspan=7, sticky="ew")
            self.cells[method] = cells
        self.redraw()

    def group(self, parent, group, options):
        self.controls[group] = buttons = {}
        for val, text in options.items():
            b = button(
                parent,
                text,
                lambda k=val: self.change(group, k),
                14,
                BLUE,
                PALE,
                True,
                padx=11,
                pady=4,
            )
            b.pack(side="left", padx=2)
            buttons[val] = b

    def change(self, group, value):
        setattr(self, group, value)
        self.redraw()

    def redraw(self):
        for group, controls in self.controls.items():
            for k, b in controls.items():
                on = getattr(self, group) == k
                b.configure(
                    fg=PAPER if on else BLUE, bg=TEAL if on else PALE if group != "form" else PAPER
                )
        for line, prompt in zip(self.texts, QUESTIONS[self.form], strict=True):
            line.configure(text=prompt)
        self.condition.configure(
            text="原来出错的检索  /  固定十篇"
            if self.form == 0
            else "只调换两个词  /  分词后词频相同"
        )
        self.volume.configure(text=f"每个模型 20 对   ·   {20 // self.width} 次前向")
        for method, cells in self.cells.items():
            rows = self.info[key(method, self.seed)][self.form]
            r = rows[str(self.width)]
            text = [
                NAMES[method],
                f"{r['a']:+.5f}",
                f"{r['b']:+.5f}",
                *("#" + d for d in r["winners"]),
                "是" if r["passed"] else "否",
                "是" if all(e["passed"] for e in rows.values()) else "否",
            ]
            colors = [
                BLUE,
                TEAL if r["a"] > 0 else RED,
                TEAL if r["b"] > 0 else RED,
                BODY,
                BODY,
                *(TEAL if s == "是" else MUTED for s in text[5:]),
            ]
            for box, value, color in zip(cells, text, colors, strict=True):
                box.configure(text=value, fg=color, bg=TINT if self.selected == method else PAPER)
        run = key(self.selected, self.seed)
        r = self.info[run][self.form][str(self.width)]
        self.focal.configure(
            text=f"{NAMES[self.selected]}    /    {HELP[self.selected]}    较弱一侧 {r['weaker']:+.5f}"
        )
        i, j = (self.raw["ids"].index(d) for d in (TARGET, RIVAL))
        rows = self.raw["scores"][run][str(self.width)]
        a, b = rows[self.form * 2 : self.form * 2 + 2]
        self.calc.configure(
            text=f"A    ({a[i]:+.5f}) − ({a[j]:+.5f})      B    ({b[j]:+.5f}) − ({b[i]:+.5f})"
            f"        方向差 {r['direction']:+.5f}     单篇偏好 {r['bias']:+.5f}"
        )
