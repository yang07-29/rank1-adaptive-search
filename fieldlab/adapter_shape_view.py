"""Examine one fixed query across four GPU batch shapes, entirely offline."""

import tkinter as tk

from .adapter_math import rank
from .adapter_shape_report import load
from .adapter_shapes import INDEX, TARGET, SHAPES
from .adapter_view import inputs
from .desktop import block, button, label
from .io import require
from .view import BLUE, BODY, INK, MUTED, PALE, PAPER, RED, RULE, TEAL, face


def observations(mask):
    require(type(mask) is int and mask in range(256), "Invalid switch")
    ids = inputs()[INDEX]["ids"]
    target = ids.index(TARGET)
    _, scores = load()
    result = []
    for width in SHAPES:
        row = scores[width][mask]
        order = rank(row)
        challenger = next(i for i in order if i != target)
        result.append(
            dict(
                width=width,
                place=order.index(target) + 1,
                other=ids[challenger],
                best=ids[order[0]],
                target_score=row[target],
                other_score=row[challenger],
                gap=row[target] - row[challenger],
            )
        )
    return result


def switched_off(mask):
    names = []
    for j in range(8):
        if not mask & (1 << j):
            i = 7 * (j // 2)
            names.append(f"{i}–{i + 6}" + (" 前馈" if j % 2 else " 注意力"))
    if len(names) > 4:
        return f"关闭 {len(names)} 组    ·    状态 {mask:08b}    ·    低位对应浅层"
    return "关闭 " + "、".join(names) if names else "LoRA 八组全部开启"


class ShapeCheck(tk.Frame):
    """Use the same mask in every row. Back restores it in the intervention editor."""

    def __init__(self, parent):
        super().__init__(parent, bg=PAPER)
        self.owner = parent
        report, _ = load()
        self.report = report
        self.saved = self.mask = 255
        top = block(self, PALE)
        top.pack(fill="x")
        tools = block(top, PALE)
        tools.pack(fill="x", padx=24, pady=(15, 12))
        self.back = button(tools, "‹  回到分组开关", self.close, 14, BLUE, PAPER, True)
        self.back.pack(side="left")
        label(tools, "09   /   停命令，保留终端", 15, BODY, True).pack(
            side="left", padx=16
        )
        self.buttons = {}
        for k, text in ((255, "全开"), (245, "关闭两组"), (None, "进入时的组合")):
            b = button(tools, text, lambda z=k: self.pick(z), 14, BLUE, PAPER, True)
            b.pack(side="right", padx=4)
            self.buttons[k] = b
        prompt = label(top, "同样十篇，改成分批打分，第一名会换吗？", 21, INK, True)
        prompt.pack(anchor="w", padx=25, pady=(2, 6))
        label(
            top,
            "跟踪 #130700「停止一条正在运行的命令」。领先量等于它的读者分差减其余九篇中的最高分差。",
            15,
            BODY,
        ).pack(anchor="w", padx=25, pady=(0, 16))
        footer = block(self, PALE)
        footer.pack(side="bottom", fill="x")
        row = block(footer, PALE)
        row.pack(fill="x", padx=24, pady=(13, 4))
        self.solution = button(row, "看四档都领先的方案  ›", self.choose, 14, BLUE, PAPER, True)
        self.solution.pack(side="right")
        self.index = -1
        joint = report["shared"]
        if joint["masks"]:
            msg = f"四种批次都严格领先，最少关 {joint['removed']} 组，共 {len(joint['masks'])} 种最小方案。"
        else:
            msg = "没有一个开关组合让目标在四种批次下都严格领先。"
            self.solution.configure(state="disabled")
        label(row, msg, 15, INK, True).pack(side="left", pady=3)
        label(
            footer,
            f"256 种组合中，有 {report['switched']} 种换批后出现不同首位。实测回放只解释这一道自由提问，没有标注。",
            13,
            MUTED,
        ).pack(anchor="w", padx=25, pady=(2, 13))
        line = block(self)
        line.pack(fill="x", padx=26, pady=(15, 10))
        self.caption = label(line, "", 15, BLUE, True)
        self.caption.pack(side="left")
        self.wins = label(line, "", 16, TEAL, True)
        self.wins.pack(side="right")
        grid = block(self)
        grid.pack(fill="both", expand=True, padx=24, pady=(4, 12))
        headers = (
            "每批最多",
            "实际批数",
            "目标名次",
            "目标分差",
            "对手分差",
            "领先量",
            "当前第一",
        )
        for j, title in enumerate(headers):
            grid.columnconfigure(j, weight=2 if j in (4, 5, 6) else 1)
            label(grid, title, 14, MUTED, True).grid(row=0, column=j, pady=(0, 10))
        self.rows = []
        for i in range(4):
            pos = 1 + 2 * i
            block(grid, RULE, height=1).grid(
                row=pos, column=0, columnspan=len(headers), sticky="ew"
            )
            grid.rowconfigure(pos + 1, weight=1, minsize=33)
            cells = []
            for j in range(len(headers)):
                cell = label(grid, "", 15, INK)
                if j in (3, 4, 5, 6):
                    cell.configure(
                        font=face(18, "bold" if j in (5, 6) else "normal", "Consolas")
                    )
                cell.grid(row=pos + 1, column=j, padx=5)
                cells.append(cell)
            self.rows.append(cells)
        self.detail = label(self, "", 14, BODY)
        self.detail.pack(anchor="w", padx=25, pady=(0, 16))

    def open(self, mask):
        self.saved = mask
        self.index = -1
        self.pick(mask)
        self.place(x=0, y=0, relwidth=1, relheight=1)
        self.lift()

    def close(self):
        self.owner.pick(self.mask)
        self.place_forget()

    def choose(self):
        masks = self.report["shared"]["masks"]
        self.index = (self.index + 1) % len(masks)
        self.pick(masks[self.index])

    def pick(self, mask):
        self.mask = self.saved if mask is None else mask
        entries = observations(self.mask)
        for key, btn in self.buttons.items():
            active = self.mask == key or (
                key is None
                and self.mask == self.saved
                and self.mask not in self.buttons
            )
            btn.configure(fg=PAPER if active else BLUE, bg=TEAL if active else PAPER)
        self.caption.configure(
            text=f"组合 {self.mask}     /     {switched_off(self.mask)}"
        )
        n = sum(e["gap"] > 0 for e in entries)
        self.wins.configure(text=f"目标严格领先    {n} / 4", fg=TEAL if n == 4 else INK)
        for r, cells in zip(entries, self.rows, strict=True):
            w = r["width"]
            fields = (
                f"{w} 篇",
                f"{10 // w} 批",
                f"第 {r['place']} 名",
                f"{r['target_score']:+.5f}",
                f"{r['other_score']:+.5f}",
                f"{r['gap']:+.6f}",
                "#" + r["best"],
            )
            color = TEAL if r["gap"] > 0 else RED if r["gap"] < 0 else MUTED
            for j, (cell, text) in enumerate(zip(cells, fields, strict=True)):
                cell.configure(text=text, fg=color if j in (5, 6) else INK)
        worst = min(entries, key=lambda r: r["gap"])
        self.detail.configure(
            text=f"最小领先量 {worst['gap']:+.6f}，出现在每批最多 {worst['width']} 篇时。"
            f"这一档的最强对手是 #{worst['other']}。按未舍入的数比较，打平不算领先。"
        )
        masks = self.report["shared"]["masks"]
        if self.mask in masks:
            self.solution.configure(
                text=f"下一组方案    {masks.index(self.mask) + 1} / {len(masks)}   ›"
            )
            self.index = masks.index(self.mask)
        else:
            self.solution.configure(text="看四档都领先的方案  ›")
