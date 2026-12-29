"""Native, keyboard-accessible evidence table shared by live search and the offline replay."""

from functools import lru_cache
import tkinter as tk
from tkinter import font
import webbrowser

from .cases import metadata, observed, position, score, source_link

INK = "#17263A"
NAV = "#162B42"
BODY = "#364857"
MUTED = "#54687A"
PAPER = "#FFFFFF"
BLUE = "#174F80"
TEAL = "#00695D"
TINT = "#ECF5F2"
PALE = "#F4F6F8"
RED = "#A53C26"
RULE = "#DCE3E7"
HAIR = "#E6EAEC"


@lru_cache(maxsize=120)
def face(size=15, weight="normal", family="Microsoft YaHei UI"):
    return font.Font(family=family, size=-size, weight=weight)


def fit(s, px, f):
    if not s or f.measure(s) <= px:
        return s
    lo, hi = 0, len(s)
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if f.measure(s[:mid].rstrip() + "…") <= px:
            lo = mid
        else:
            hi = mid
    return s[:lo].rstrip() + "…"


def wrap(text, px, f, lines):
    out = []
    text = text.strip()
    for i in range(lines):
        if not text:
            break
        t = fit(text, px, f)
        if t == text or i + 1 == lines:
            out.append(t)
            break
        cut = len(t) - 1
        last_space = text.rfind(" ", 0, cut)
        if last_space >= cut * 0.6:
            cut = last_space
        out.append(text[:cut].rstrip())
        text = text[cut:].lstrip()
    return out


def title(
    c, x, y, s, size=15, color=INK, bold=False, width=None, anchor="w", family="Microsoft YaHei UI"
):
    f = face(size, "bold" if bold else "normal", family)
    s = str(s)
    if width:
        s = fit(s, width, f)
    return c.create_text(x, y, text=s, font=f, anchor=anchor, fill=color)


def rule(c, x, y, r, color=RULE):
    c.create_line(x, y, r, y, fill=color)


def delta(before, current):
    if before is None:
        return "新入围", TEAL
    gap = before - current
    if gap == 0:
        return "—", MUTED
    return ("↑ " + str(gap), TEAL) if gap > 0 else ("↓ " + str(-gap), RED)


def value(x):
    return "—" if x is None else f"{x:.4f}"


class Results(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, bg=PAPER)
        self.info, self.stage, self.selected = None, None, None
        self.top = 0
        self.page = 6
        self.canvas = tk.Canvas(self, bg=PAPER, highlightthickness=0, bd=0, takefocus=True)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda e: self.draw())
        self.canvas.bind("<Button-1>", self.click)
        self.canvas.bind("<Motion>", self.motion)
        self.canvas.bind("<MouseWheel>", lambda e: self.wheel(1 if e.delta < 0 else -1))
        self.canvas.bind("<Button-4>", lambda e: self.wheel(-1))
        self.canvas.bind("<Button-5>", lambda e: self.wheel(1))
        for keys, step in [("<Up>", -1), ("<Down>", 1), ("<Prior>", -5), ("<Next>", 5)]:
            self.canvas.bind(keys, lambda e, step=step: self.move(step))
        self.targets = []

    def clear(self):
        self.info = None
        self.draw()

    def open(self, info, stage):
        self.info = info
        self.stage = stage
        self.selected = info["orders"][stage][0]
        self.top = 0
        self.draw()

    @property
    def order(self):
        return self.info["orders"][self.stage]

    def switch(self, stage):
        self.stage = stage
        if self.selected not in self.order:
            self.selected = self.order[0]
        idx = self.order.index(self.selected)
        self.top = 0 if idx < self.page else min(idx - 1, len(self.order) - self.page)
        self.draw()

    def select(self, d):
        if d not in self.order:
            return
        self.selected = d
        i = self.order.index(d)
        self.top = max(0, min(self.top, i))
        if i >= self.top + self.page:
            self.top = i - self.page + 1
        self.draw()

    def move(self, step):
        if self.info:
            k = max(0, min(len(self.order) - 1, self.order.index(self.selected) + step))
            self.select(self.order[k])
        return "break"

    def wheel(self, step):
        if self.info:
            self.top = max(0, min(len(self.order) - self.page, self.top + step))
            self.draw()
        return "break"

    def target(self, e):
        for (x, y, x2, y2), action in self.targets:
            if x <= e.x < x2 and y <= e.y < y2:
                return action
        return None

    def click(self, e):
        self.canvas.focus_set()
        action = self.target(e)
        if action:
            action()

    def motion(self, e):
        self.canvas.configure(cursor="hand2" if self.target(e) else "")

    def draw(self):
        c = self.canvas
        c.delete("all")
        self.targets = []
        width, height = c.winfo_width(), c.winfo_height()
        if width < 500 or height < 190 or self.info is None:
            return
        info = self.info
        live = info["key"] is None
        split = width - max(355, int(width * 0.338))
        c.create_line(split, 0, split, height, fill=RULE)
        x0 = 24
        top = 44
        current = self.stage
        title(c, x0, 21, "排名", 13, MUTED, True)
        title(c, 84, 21, "候选帖子" if live else "候选帖子与标注", 13, MUTED, True)
        paired = "reader_scores" in info
        reference = "base" if paired and current == "lora" else "joint"
        by = "较基座" if reference == "base" else "较初排"
        title(c, split - 134, 21, by, 13, MUTED, True, anchor="center")
        title(c, split - 55, 21, "Qwen", 13, MUTED, True, anchor="center")
        rule(c, 0, top, split)
        self.page = max(3, min(10, (height - top - 39) // 67))
        row_h = (height - top - 39) / self.page
        self.top = min(self.top, len(self.order) - self.page)
        base = info["orders"][reference]
        used = set(observed(info, current))
        for j, d in enumerate(self.order[self.top : self.top + self.page]):
            idx = j + self.top
            y = top + j * row_h
            active = d == self.selected
            if active:
                c.create_rectangle(0, y + 1, split - 1, y + row_h, fill=TINT, outline="")
                c.create_rectangle(0, y + 1, 4, y + row_h, fill=TEAL, outline="")
            rank = idx + 1
            title(
                c,
                x0 + 14,
                y + row_h / 2,
                f"{rank:02d}",
                20,
                TEAL if active else INK,
                True,
                anchor="center",
                family="Consolas",
            )
            title(
                c,
                84,
                y + row_h / 2 - 11,
                info["titles"][d],
                17,
                TEAL if active else INK,
                active,
                width=split - 262,
                family="Segoe UI" if info["titles"][d].isascii() else "Microsoft YaHei UI",
            )
            sign, color = delta(position(base, d), rank)
            title(c, split - 134, y + row_h / 2, sign, 15, color, sign != "—", anchor="center")
            title(
                c,
                split - 55,
                y + row_h / 2,
                "已读" if d in used else "—",
                14,
                TEAL if d in used else MUTED,
                False,
                anchor="center",
            )
            x = 84
            if not live and d in info["positives"]:
                title(c, x, y + row_h / 2 + 14, "标注正例", 13, TEAL, True)
                x += 70
            sub = "#" + d
            if paired and d in used:
                pair = info["reader_scores"]
                sub += f"     基座 {pair['base'][d]:+.3f}    /    LoRA {pair['lora'][d]:+.3f}"
            elif live and info["snippets"].get(d):
                sub += "     " + info["snippets"][d]
            elif not live and not paired:
                old = position(info["orders"]["full_rrf"], d)
                sub += f"     旧召回 {old if old else '未入围'}    ·    初排 {position(base, d) or '未入围'}"
            title(c, x, y + row_h / 2 + 14, sub, 13, MUTED, width=split - x - 179)
            rule(c, 0, y + row_h, split, HAIR)
            self.targets.append(((0, y, split, y + row_h), lambda d=d: self.select(d)))
        title(
            c,
            24,
            height - 19,
            f"第 {self.top + 1}–{self.top + self.page} 条，共 {len(self.order)} 条",
            13,
            MUTED,
        )
        title(c, split - 181, height - 19, "点击查看依据", 13, MUTED, anchor="e")
        for xi, label, step in [(split - 118, "上一页", -1), (split - 47, "下一页", 1)]:
            active = self.top > 0 if step < 0 else self.top + self.page < len(self.order)
            title(c, xi, height - 19, label, 14, BLUE if active else MUTED, active, anchor="center")
            if active:
                self.targets.append(
                    (
                        (xi - 35, height - 35, xi + 35, height),
                        lambda step=step: self.wheel(step * self.page),
                    )
                )
        self.drawer(split, width, height, live)

    def drawer(self, x0, width, h, live):
        c = self.canvas
        info, d, stage = self.info, self.selected, self.stage
        m = metadata(info, stage, d)
        x = x0 + 25
        r = width - 25
        span = r - x
        compact = h < 510
        title(c, x, 21, "排序依据", 14, MUTED, True)
        title(c, r, 21, "查看原帖 ↗", 14, BLUE, True, anchor="e")
        self.targets.append(
            ((r - 116, 0, r + 5, 42), lambda: webbrowser.open(source_link(info["forum"], d)))
        )
        rule(c, x0, 44, width)
        y = 68
        size = 17 if compact else 18
        for line in wrap(info["titles"][d], span, face(size, "bold"), 2 if compact else 3):
            title(c, x, y, line, size, INK, True, width=span)
            y += size + 8
        y += 10
        steps = [("初排", m["initial"])]
        if info["cfg"]["front"] and stage not in ("joint", "full_rrf"):
            steps.append(("前级", m["front"]))
        if "reader_scores" in info:
            steps.extend(
                [
                    ("基座", position(info["orders"]["base"], d)),
                    ("LoRA", position(info["orders"]["lora"], d)),
                ]
            )
        else:
            steps.append(("当前", m["rank"]))
        part = span / len(steps)
        for i, (name, n) in enumerate(steps):
            xpos = x + i * part
            title(c, xpos, y, name, 13, MUTED)
            title(
                c,
                xpos,
                y + 29,
                (f"第 {n} 名" if n else "未入围"),
                20,
                TEAL if i == (1 if stage == "base" else len(steps) - 1) else INK,
                True,
            )
            if i:
                title(c, xpos - 24, y + 29, "→", 18, MUTED, anchor="center")
        y += 55
        rule(c, x, y, r)
        fields = [("BM25 分数", value(m["lexical"])), ("BGE 余弦相似度", value(m["dense"]))]
        if info["cfg"]["front"] and stage not in ("joint", "full_rrf"):
            fields.append(("前级模型分数", value(m["cheap"])))
        if "reader_scores" in info:
            for name, arm in [("基座分差", "base"), ("LoRA 分差", "lora")]:
                fields.append((name, value(info["reader_scores"][arm][d]) if m["read"] else "未读"))
        else:
            fields.append(("Qwen 分差", value(m["margin"]) if m["read"] else "未读"))
        if m["read"]:
            fields.append(("本篇输入", f"{m['tokens']:,} tokens"))
        gap = 26 if compact else 31
        for k, v in fields:
            y += gap
            title(c, x, y, k, 14, BODY)
            title(
                c,
                r,
                y,
                v,
                16,
                INK,
                True,
                anchor="e",
                family="Consolas" if v.isascii() else "Microsoft YaHei UI",
            )
        y += gap - 5
        rule(c, x, y, r)
        y += 24
        if live:
            brief = info.get("brief", False)
            caption = "中文题意   ·   仅供阅读" if brief else "帖子摘录"
            empty = "可打开原帖核对问题描述。" if brief else "这篇帖子只有标题。"
            explanation = info["snippets"].get(d) or empty
        else:
            caption = "标注正例" if m["positive"] else "未标为正例"
            first = next((i for i, k in enumerate(self.order, 1) if k in info["positives"]), None)
            n = score(self.order, info["positives"])
            text = f"首个正例在第 {first} 名" if first else "前 20 名没有标注正例"
            explanation = f"{text}，nDCG@10 为 {n:.4f}。"
            explanation += info["guide"].get("note", "未标注不等于已证实不相关。")
        if y + 37 < h:
            title(c, x, y, caption, 14, TEAL if m["positive"] else MUTED, True)
            y += 24
            for line in wrap(explanation, span, face(14), max(1, int((h - y - 8) / 22) + 1)):
                if y < h - 8:
                    title(c, x, y, line, 14, BODY, width=span)
                y += 22
