"""Offline SCIDOCS explorer. The slider interpolates archived scores, never judgments."""

from fractions import Fraction
from bisect import bisect_left, bisect_right
import tkinter as tk

from .desktop import block, button, entry, label, dropdown
from .view import (
    INK,
    BLUE,
    BODY,
    MUTED,
    PAPER,
    TEAL,
    TINT,
    PALE,
    RULE,
    RED,
    title,
    rule,
    delta,
    fit,
    face,
)
from .weight_path import Library


def pct(t):
    return f"{100 * float(t):.2f}%"


class Papers(tk.Frame):
    def __init__(self, master, folder):
        super().__init__(master, bg=PAPER)
        self.lib = Library(folder)
        if all(
            (folder / k).is_file()
            for k in ("judgments.json.gz", "metrics.json", "assignments.json.gz")
        ):
            self.lib.attach()
        self.query, self.donor, self.t = None, None, Fraction(0)
        self.matches = []
        self.hit = []
        self.short = {}
        self.track = None
        self.range = "notes" if self.lib.guide else "first"
        self.pos = 0
        self.pattern = tk.StringVar(self)
        self.loan = tk.StringVar(self)
        top = block(self, PALE, height=56)
        top.pack(fill="x")
        top.pack_propagate(False)
        label(top, "论文引用", 16, INK, True).pack(side="left", padx=(25, 13))
        groups = {"all": "全部论文", "first": "第一名改变"}
        if self.lib.guide:
            groups = {"notes": "中文选例", **groups}
        if self.lib.labels:
            groups.update(gain="指标提高", loss="指标下降")
        self.choose = dropdown(top, groups, self.range, self.filter)
        self.choose.pack(side="left", padx=(0, 10))
        surround = block(top, RULE)
        surround.pack(side="left", fill="x", expand=True, padx=(0, 9))
        self.box = entry(surround, self.pattern, 15)
        self.box.configure(width=10)
        self.box.pack(fill="x", expand=True, padx=1, pady=1, ipadx=7, ipady=5)
        self.box.bind("<Return>", lambda _: self.search())
        self.go = button(top, "查编号或题意", self.search, 15, PAPER, TEAL, True, 13, 6)
        self.go.pack(side="left")
        self.reset = button(top, "重置", self.clear, 14, BLUE, PALE)
        self.reset.pack(side="left", padx=4)
        self.back = button(top, "‹ 上一篇", lambda: self.cycle(-1), 14, BLUE, PAPER)
        self.back.pack(side="left")
        self.count = label(top, "", 14, BODY)
        self.count.pack(side="left", padx=10)
        self.forward = button(top, "下一篇 ›", lambda: self.cycle(1), 14, BLUE, PAPER)
        self.forward.pack(side="left", padx=(0, 24))
        meta = block(self, height=62)
        meta.pack(fill="x")
        meta.pack_propagate(False)
        self.topic = label(meta, "", 20, INK, True)
        self.topic.pack(side="left", fill="x", expand=True, padx=(25, 6))
        self.topic.bind("<Configure>", lambda _: self.resize_topic())
        self.bill = label(meta, "", 14, MUTED)
        self.bill.pack(side="right", padx=(10, 25))
        motion = block(self, height=47)
        motion.pack(fill="x")
        motion.pack_propagate(False)
        self.left = button(motion, "静态", lambda: self.set_t(0), 15, BLUE, PALE, True, 13, 6)
        self.left.pack(side="left", padx=(25, 3))
        self.bar = tk.Canvas(
            motion,
            height=40,
            width=120,
            bg=PAPER,
            highlightthickness=0,
            bd=0,
            cursor="hand2",
            takefocus=True,
        )
        self.bar.pack(side="left", fill="x", expand=True, padx=6)
        self.bar.bind("<Button-1>", self.slide)
        self.bar.bind("<B1-Motion>", self.slide)
        self.bar.bind("<Configure>", self.repaint)
        self.bar.bind("<Left>", lambda _: self.step(-1))
        self.bar.bind("<Right>", lambda _: self.step(1))
        self.right = button(motion, "本题动态", self.own, 15, BLUE, PALE, True, 13, 6)
        self.right.pack(side="left")
        self.prev = button(motion, "‹ 上一变动", lambda: self.step(-1), 14, BLUE, PAPER)
        self.prev.pack(side="left", padx=(8, 0))
        self.next = button(motion, "下一变动 ›", lambda: self.step(1), 14, BLUE, PAPER)
        self.next.pack(side="left", padx=(0, 10))
        sep = block(motion, RULE)
        sep.pack(side="left")
        self.borrow_field = entry(sep, self.loan, 14)
        self.borrow_field.configure(width=10)
        self.borrow_field.pack(padx=1, pady=1, ipadx=6, ipady=5)
        self.borrow_field.bind("<Return>", lambda _: self.borrow())
        self.lend = button(motion, "借用权重", self.borrow, 14, BLUE, PALE, True, 9, 6)
        self.lend.pack(side="left", padx=(6, 25))
        self.info = label(self, "", 14, MUTED)
        self.info.pack(fill="x", padx=25, pady=(5, 10))
        self.foot = label(self, "", 13, MUTED, bg=PALE)
        self.foot.configure(padx=24)
        self.foot.pack(side="bottom", fill="x", ipady=9)
        self.main = tk.Canvas(self, bg=PAPER, highlightthickness=0, bd=0, takefocus=True)
        self.main.pack(fill="both", expand=True)
        self.main.bind("<Configure>", self.repaint)
        self.main.bind("<Button-1>", self.pick)
        self.filter(self.range)

    def resize_topic(self):
        if self.query is None:
            return
        q = self.query
        name = self.lib.guide.get(q, {}).get("topic", "")
        text = (name + "    /    " + q[:8]) if name else "SCIDOCS    /    查询 " + q[:12]
        self.topic.configure(
            text=fit(text, max(50, self.topic.winfo_width() - 3), face(20, "bold"))
        )

    def clear(self):
        self.pattern.set("")
        self.choose.choose("notes" if self.lib.guide else "first")

    def search(self):
        self.choose.choose("all")

    def filter(self, k):
        self.range = k
        keys = self.lib.find(self.pattern.get())
        lib = self.lib
        if k == "notes":
            valid = set(keys)
            keys = [q for q in lib.guide if q in valid]
        if k == "first":
            keys = [
                q
                for q in keys
                if lib.records[q]["rankings"]["static"][0]
                != lib.records[q]["rankings"]["context"][0]
            ]
        if k in ("gain", "loss"):
            sign = 1 if k == "gain" else -1
            keys = [
                q for q in keys if sign * (lib.diag[q]["context"] - lib.diag[q]["static"]) > 1e-12
            ]
        self.matches = keys
        self.pos = 0
        if not keys:
            self.count.configure(text="0 / 0")
            self.info.configure(
                text="没有匹配的编号或中文选例。下方保留上一次选择，可以重置再查。", fg=RED
            )
            return
        self.cycle(0)

    def cycle(self, d):
        if not self.matches:
            return
        self.pos = (self.pos + d) % len(self.matches)
        self.query = self.matches[self.pos]
        q = self.query
        self.count.configure(text=f"{self.pos + 1} / {len(self.matches)}")
        self.bill.configure(
            text=f"候选 20 篇     Qwen 实读 10 篇     {sum(self.lib.records[q]['lengths']):,} 词元"
        )
        record = self.lib.records[q]
        rank = [{d: i + 1 for i, d in enumerate(record[k])} for k in ("sparse", "dense")]
        self.short = {
            d: f"{d[:8]}      词项 {rank[0].get(d, '—')}    语义 {rank[1].get(d, '—')}"
            for d in record["orders"]["rrf"]
        }
        self.loan.set(self.lib.keys[(self.lib.keys.index(q) + 1) % len(self.lib.keys)][:9])
        self.switch(q, 0)
        self.resize_topic()

    def switch(self, donor, t):
        self.donor = donor
        self.path = p = self.lib.trace(self.query, donor)
        self.stops = p.steps(10)
        a, b = p.order(0), p.order(1)
        self.doc_a = a[0]
        self.doc_b = b[0] if a[0] != b[0] else next((d for i, d in enumerate(b) if d != a[i]), b[1])
        if self.doc_b == self.doc_a:
            self.doc_b = b[1]
        self.set_t(t)

    def own(self):
        if self.donor != self.query:
            self.switch(self.query, 1)
        else:
            self.set_t(1)

    def borrow(self):
        key = self.loan.get().strip()
        matches = self.lib.find(key)
        if len(matches) != 1:
            self.info.configure(
                text="请在右边输入能唯一确定另一题的论文编号，可以只填前几位。", fg=RED
            )
            return
        self.switch(matches[0], 1)

    def step(self, d):
        j = bisect_left(self.stops, self.t) - 1 if d < 0 else bisect_right(self.stops, self.t)
        self.set_t(self.stops[max(0, min(j, len(self.stops) - 1))])

    def set_t(self, t):
        self.t = Fraction(t)
        self.order = self.path.order(t)
        q = self.query
        for b, active in [
            (self.left, t == 0),
            (self.right, t == 1 and self.donor == q),
            (self.lend, t == 1 and self.donor != q),
        ]:
            b.configure(bg=TEAL if active else PALE, fg=PAPER if active else BLUE)
        self.prev.configure(state="disabled" if not t else "normal")
        self.next.configure(state="disabled" if t == 1 else "normal")
        end = "本题动态" if self.donor == q else "借用 " + self.donor[:9]
        self.info.configure(
            text=f"静态 → {end}    {pct(t)}       拖动看前十换位，点击结果对比打分。右侧可填另一题的编号。",
            fg=MUTED,
        )
        self.repaint()

    def slide(self, event):
        if self.track:
            x0, x1 = self.track
            self.bar.focus_set()
            self.set_t(Fraction(min(x1, max(x0, event.x)) - x0, x1 - x0))

    def pick(self, e):
        for x, y, r, b, d in self.hit:
            if x <= e.x < r and y <= e.y < b:
                if d != self.doc_a:
                    self.doc_b = d
                else:
                    self.doc_a, self.doc_b = self.doc_b, d
                self.repaint()
                return

    def repaint(self, _=None):
        if not self.query:
            return
        self.bar.delete("all")
        x0, x1 = 10, self.bar.winfo_width() - 10
        if x1 > x0:
            self.track = x0, x1
            self.bar.create_line(x0, 20, x1, 20, fill=RULE, width=4)
            for t in self.path.events:
                x = x0 + float(t) * (x1 - x0)
                self.bar.create_line(x, 12, x, 28, fill=MUTED, width=1)
            x = x0 + float(self.t) * (x1 - x0)
            self.bar.create_line(x0, 20, x, 20, fill=TEAL, width=4)
            self.bar.create_oval(x - 7, 13, x + 7, 27, outline=TEAL, fill=PAPER, width=3)
        c = self.main
        w, h = c.winfo_width(), c.winfo_height()
        if w < 600 or h < 200:
            return
        c.delete("all")
        left, right = 25, round(w * 0.58)
        q = self.query
        row = self.lib.records[q]
        static = self.path.order(0)
        notes = self.lib.guide.get(q, {}).get("docs", {})
        rel = self.lib.labels[q] if self.lib.labels is not None else {}
        if self.lib.labels is not None:
            val = self.lib.value(q, self.order)
            old = self.lib.diag[q]["static"]
            tag = "nDCG@10     " + f"{old:.4f} → {val:.4f}"
            impact = TEAL if val - old > 1e-12 else RED if old - val > 1e-12 else BODY
            diag = self.lib.diag[q]
            result = self.lib.report
            contrast = result["comparisons"]["context_static"]
            low, high = contrast["interval"]
            self.foot.configure(
                text=(
                    f"本题静态 {old:.4f}    动态 {diag['context']:.4f}    随机改配 {diag['reassignment']:.4f}"
                    f"       全部 {result['queries']:,} 题    动态 − 静态 {contrast['delta']:+.5f}"
                    f"    95% 区间 [{low:+.5f}, {high:+.5f}]    仅按引用标注计算"
                )
            )
        else:
            tag, impact = "未接入引用标注", MUTED
            self.foot.configure(
                text="目前只展示名次与权重。没有引用标注，不能凭换位判断哪组结果更好。"
            )
        title(c, left, 16, "当前前十", 17, INK, True)
        title(c, right, 16, tag, 16, impact, True, anchor="e")
        xcol = [left + 4, left + 55, right - 194, right - 104, right - 8]
        for i, (x, heading) in enumerate(
            zip(xcol, ["名次", "论文题意或两路名次", "读者", "比静态", "引用"])
        ):
            title(c, x, 49, heading, 13, MUTED, anchor="w" if i < 2 else "e")
        rule(c, left, 66, right)
        dy = (h - 72) / 10
        self.hit = []
        for i, d in enumerate(self.order[:10]):
            y0, y1 = 66 + dy * i, 66 + dy * (i + 1)
            y = (y0 + y1) / 2
            self.hit.append((left, y0, right, y1, d))
            mark = "A" if d == self.doc_a else "B" if d == self.doc_b else ""
            if mark:
                c.create_rectangle(
                    left, y0, right, y1, outline="", fill=PALE if mark == "A" else TINT
                )
            style = TEAL if mark == "B" else BLUE if mark else BODY
            size = 15 if w > 1110 and dy >= 31 else 14
            movement, tone = delta(static.index(d) + 1, i + 1)
            name = notes.get(d, self.short[d])
            title(c, xcol[0], y, str(i + 1), size, style, bool(mark))
            if mark:
                title(c, xcol[0] + 28, y, mark, size - 1, style, True)
            title(c, xcol[1], y, name, size, style, bool(mark), width=xcol[2] - xcol[1] - 60)
            title(c, xcol[2], y, "实读" if d in row["called"] else "估计", size, MUTED, anchor="e")
            title(c, xcol[3], y, movement, size, tone, anchor="e")
            title(
                c,
                xcol[4],
                y,
                "有" if d in rel else "—",
                size,
                TEAL if d in rel else MUTED,
                d in rel,
                anchor="e",
            )
            rule(c, left, y1, right)
        self.graph(c, right + 40, w - 25, h, notes)

    def graph(self, c, left, right, h, notes):
        a = self.lib.records[self.query]["weights"]["static"]
        b = self.lib.records[self.donor]["weights"]["context"]
        end = "本题动态" if self.donor == self.query else "借用权重"
        title(c, left, 16, "三项检索系数", 17, INK, True)
        cols = [left + 0.46 * (right - left), left + 0.73 * (right - left), right - 4]
        for x, s in zip(cols, ["静态", "当前", end]):
            title(c, x, 49, s, 13, MUTED, anchor="e")
        rule(c, left, 66, right)
        scale = min(32, max(23, int((h - 238) / 3)))
        for i, (x, y, name) in enumerate(zip(a, b, ["BM25", "BGE", "RRF"])):
            cy = 66 + (i + 0.5) * scale
            title(c, left, cy, name, 15, BODY)
            for j, (pos, val) in enumerate(zip(cols, [x, x + (y - x) * float(self.t), y])):
                title(c, pos, cy, f"{val:.4f}", 15, TEAL if j == 1 else BODY, j == 1, anchor="e")
        cy = 66 + 3 * scale
        rule(c, left, cy, right)
        pa, pb = self.doc_a, self.doc_b
        ia, ib = (self.path.ids.index(d) for d in [pa, pb])
        vals = [(self.path.start[i], self.path.end[i]) for i in [ia, ib]]
        gap0, gap1 = [u - v for u, v in zip(*vals)]
        cross = gap0 / (gap0 - gap1) if gap0 != gap1 else None
        first = cy + 22
        same = "区间内无交点" if gap0 != 0 else "全段同分"
        subtitle = "交点 " + pct(cross) if cross is not None and 0 <= cross <= 1 else same
        title(c, left, first, "两篇的融合得分", 16, INK, True)
        title(c, right, first, subtitle, 14, MUTED, anchor="e")
        for i, (key, d, col) in enumerate([("A", pa, BLUE), ("B", pb, TEAL)]):
            y = first + 27 + 24 * i
            title(c, left, y, key, 14, col, True)
            title(c, left + 23, y, notes.get(d, self.short[d]), 14, col, width=right - left - 113)
            val = float(
                self.path.start[self.path.ids.index(d)]
                + self.t * self.path.slope[self.path.ids.index(d)]
            )
            title(c, right, y, f"{val:.5f}", 14, col, True, anchor="e")
        top, bottom = first + 76, h - 29
        lo = min(min(pair) for pair in vals)
        hi = max(max(pair) for pair in vals)
        den = hi - lo or Fraction(1)

        def ycoord(value):
            return bottom - 6 - (bottom - top - 12) * float((value - lo) / den)

        xcur = left + float(self.t) * (right - left)
        for y in [top, bottom]:
            rule(c, left, y, right)
        c.create_line(xcur, top, xcur, bottom, fill=MUTED, dash=(3, 3))
        for i, ((u, v), color) in enumerate(zip(vals, [BLUE, TEAL])):
            c.create_line(
                left,
                ycoord(u),
                right,
                ycoord(v),
                width=2,
                fill=color,
                dash=(5, 3) if i == 0 else (),
            )
            y = ycoord(u + self.t * (v - u))
            c.create_oval(
                xcur - 4,
                y - 4,
                xcur + 4,
                y + 4,
                outline=color,
                fill=PAPER if i == 0 else color,
                width=2,
            )
        title(c, left, h - 13, "静态", 13, MUTED)
        title(c, right, h - 13, end, 13, MUTED, anchor="e")
        title(c, (left + right) / 2, h - 13, "端点间线性插值", 13, MUTED, anchor="center")
