"""Interactive optimizer-step audit. Run with python -S -m fieldlab.step_view."""

import tkinter as tk

from .contrast_data import SEEDS
from .desktop import block, button, configure_windows, dropdown, label
from .step_trace import load
from .view import BODY, BLUE, INK, MUTED, NAV, PALE, PAPER, RED, RULE, TEAL, TINT, face

NAMES = dict(
    mean="双问平均",
    hard="困难侧加权",
    mix="等权回放",
    grad="投影梯度",
    step="投影位移",
    guard="写回后再检查",
)
LABELS = dict(
    gradient="两个梯度冲突",
    proposal="AdamW 提议为正",
    stored="初次存回为正",
    final="最终点积为正",
    counted="超过正向计数线",
    band="超过原投影误差线",
    changed="额外改变过参数",
)
EXPLAIN = dict(
    gradient="新梯度与旧梯度内积小于零。此时还没有调用优化器。",
    proposal="AdamW 提议与回放梯度内积为正。还未投影位移。",
    stored="初次存回 FP32 后，位移与回放梯度内积为正。此时还未补偿。",
    final="最终位移与回放梯度内积为正，即本批旧损失的一阶项为正。",
    counted="最终点积大于 1e-10 + 1e-6 × 旧梯度范数 × 提议范数。",
    band="只查做过投影的提议，核对最终绝对值。灰线表示不适用。",
    changed="初次存回仍朝上，额外修正改变了后续训练参数。",
)
EVENTS = dict(
    adam="原样保留提议", projection="普通投影已通过", search="进一步搜索", fallback="退回先前参数"
)
SCENES = {"grad": "梯度合格之后", "step": "末三步的误差", "guard": "第一次额外写回"}


def number(x):
    if x == 0:
        return "0"
    return f"{x:+.5g}".replace("-", "−")


def lines(s):
    r = s.row
    a = "梯度内积为负，原方向冲突。" if r["gradient_dot"] < 0 else "原始梯度没有负内积冲突。"
    if s.arm == "guard":
        n = r["guard"]
        return (
            f"{EVENTS[n['mode']]}。额外试探 {n['extra']} 次，调整 {n['changed']:,} 个坐标。",
            f"初次写回 {number(r['stored'])}，最终 {number(n['dot'])}。下一步使用最终结果，AdamW 的矩不回滚。",
            "同种子的两条训练一旦分开，当前的参数与梯度就可能不同。需要同一状态对照时，查看原投影的旁路。",
        )
    if s.arm == "step":
        model = "经过投影" if r["proposal"] > 0 else "保留提议"
        if r["proposal"] > 0:
            outcome = "超出" if s.event("band") else "未超出"
            first = f"{model}，写回绝对值 {number(abs(s.final))}，{outcome}原投影误差线 {number(s.band)}。"
        else:
            first = "提议本来可行，未做位移投影。原投影误差线不适用。"
        if s.replay:
            v = s.replay
            decomposition = f"投影后 {number(v['projected'])}　 加回参数 {number(v['addition'])}　 重新作差 {number(v['subtraction'])}"
            n = v["shadow"]
            tail = f"同一步的旁路试算　{EVENTS[n['mode']]}，实际点积 {number(n['dot'])}。这个值没有交给原训练的下一步。"
            return first, decomposition, tail
        return first, "按日志核对实际存回值。未载入逐张量一致的旁路记录。", a
    if s.arm == "grad":
        ok = r["adjusted_dot"] >= -1e-6 * r["g_norm"] * r["m_norm"] - 1e-12
        check = "通过" if ok else "未通过"
        return (
            f"梯度投影{check}原容差检查。{a}",
            "输入梯度先裁剪，AdamW 再结合历史动量、逐坐标缩放与权重衰减，形成实际提议。",
            "提议与回放梯度的点积若为正，按当前批的线性近似，旧损失会增加。真正的旧任务表现另测。",
        )
    note = {
        "mean": "两侧损失等权。回放只用来观察，不传给优化器。",
        "hard": "困难一侧分到更高的损失权重。回放只用于诊断。",
        "mix": "新旧梯度先各取一半，再做裁剪。混合方向不保证回放损失总会减少。",
    }
    return (
        note[s.arm],
        a,
        "标记数取决于你选择的观察量。单步回放记录无法单独说明最终检索质量。",
    )


class Inspector(tk.Frame):
    def __init__(self, parent, history):
        super().__init__(parent, bg=PAPER)
        self.history = history
        self.seed, self.arm, self.step, self.metric = 42, "grad", 18, "counted"
        self.pack(fill="both", expand=True)
        head = block(self, NAV)
        head.pack(fill="x")
        label(head, "Rank1     /     训练诊断", 17, PAPER, True).pack(side="left", padx=22, pady=12)
        size = sum(map(len, history.rows.values()))
        label(head, f"Qwen2.5  ·  LoRA      {size:,} 步实测      只读回放", 14, "#D1E0ED").pack(
            side="right", padx=22
        )
        nav = block(self, PALE)
        nav.pack(fill="x")
        label(nav, "训练种子", 14, MUTED).pack(side="left", padx=(22, 7), pady=13)
        self.seeds = {}
        for s in SEEDS:
            b = button(nav, str(s), lambda s=s: self.select(seed=s), bg=PAPER, bold=True)
            b.pack(side="left", padx=2)
            self.seeds[s] = b
        label(nav, "观察", 14, MUTED).pack(side="left", padx=(26, 8))
        self.menu = dropdown(nav, LABELS, self.metric, self.change)
        self.menu.pack(side="left")
        self.scene = {}
        for m, title in reversed(list(SCENES.items())):
            if m in history.arms:
                b = button(nav, title, lambda m=m: self.jump(m), 14, BLUE, bg=PAPER, padx=8)
                b.pack(side="right", padx=4)
                self.scene[m] = b
        self.note = label(self, "", 14, BODY)
        self.note.pack(fill="x", padx=22, pady=(10, 3))
        self.canvas = tk.Canvas(
            self, bg=PAPER, bd=0, highlightthickness=0, height=186, cursor="crosshair"
        )
        self.canvas.pack(fill="both", expand=True, padx=22)
        self.canvas.bind("<Configure>", self.chart)
        self.canvas.bind("<Button-1>", self.pick)
        self.canvas.bind("<B1-Motion>", self.pick)
        ctr = block(self, PALE)
        ctr.pack(fill="x")
        self.title = label(ctr, "", 17, INK, True)
        self.title.pack(side="left", padx=22, pady=9)
        self.next = button(ctr, "下一处标记  ›", lambda: self.event(1), 14, BLUE, PAPER, True)
        self.prev = button(ctr, "‹  上一处", lambda: self.event(-1), 14, BLUE, PAPER, True)
        self.next.pack(side="right", padx=(4, 20))
        self.prev.pack(side="right", padx=(0, 4))
        label(ctr, "可跨种子查找", 13, MUTED).pack(side="right", padx=12)
        table = block(self)
        table.pack(fill="x", padx=22, pady=(9, 4))
        self.values = []
        self.columns = {}
        columns = ("gradient", None, "proposal", "stored", "final")
        for j, key in enumerate(
            (
                "原梯度 · 旧梯度",
                "送入裁剪前 · 旧梯度",
                "AdamW 提议 · 旧梯度",
                "初次写回 · 旧梯度",
                "最终位移 · 旧梯度",
            )
        ):
            table.columnconfigure(j, weight=1, uniform="cols")
            mode = columns[j]
            if mode:
                title = button(
                    table,
                    key + "  ↓",
                    lambda m=mode: self.menu.choose(m),
                    14,
                    BLUE,
                    PAPER,
                    padx=0,
                    pady=0,
                )
                title.configure(anchor="w")
                self.columns[mode] = title
            else:
                title = label(table, key, 14, MUTED)
            title.grid(row=0, column=j, sticky="ew", pady=2)
            v = label(table, "", 18, INK, True)
            v.grid(row=1, column=j, sticky="ew", pady=2)
            self.values.append(v)
        self.loss = label(self, "", 14, BODY)
        self.loss.pack(fill="x", padx=22, pady=(3, 11))
        block(self, RULE, height=1).pack(fill="x", padx=22)
        self.details = []
        for i in range(3):
            note = label(self, "", 15 if i == 0 else 14, TEAL if i == 0 else BODY, i == 0)
            note.pack(fill="x", padx=22, pady=(10 if i == 0 else 4, 2))
            self.details.append(note)
        label(
            self,
            "点蓝色列名切换统计口径。左右键逐步查看，上下键更换方法。梯度投影看非负，位移检查看非正。",
            13,
            MUTED,
        ).pack(fill="x", padx=22, pady=(9, 12))
        for k in ("Left", "Right", "Up", "Down"):
            parent.bind("<" + k + ">", self.arrow)
        self.select()

    def arrow(self, e):
        methods = self.history.arms
        if e.keysym in ("Left", "Right"):
            self.select(step=max(1, min(120, self.step + (1 if e.keysym == "Right" else -1))))
        else:
            i = (methods.index(self.arm) + (1 if e.keysym == "Down" else -1)) % len(methods)
            self.select(arm=methods[i])

    def jump(self, arm):
        key = {"grad": "counted", "step": "band", "guard": "changed"}[arm]
        self.menu.choose(key)
        i = {"grad": 18, "step": 118}.get(arm)
        if i is None:
            i = self.history.details[42]["first_guard"] or 1
        self.select(arm=arm, seed=42, step=i)

    def change(self, k):
        self.metric = k
        self.select()

    def event(self, direction):
        t = self.history.next(self.arm, self.seed, self.metric, self.step, direction)
        if t:
            self.select(seed=t.seed, step=t.index)

    def select(self, arm=None, seed=None, step=None):
        s = self.history.state(arm or self.arm, seed or self.seed, step or self.step)
        self.arm, self.seed, self.step = s.arm, s.seed, s.index
        for key, b in self.seeds.items():
            b.configure(bg=TEAL if key == s.seed else PAPER, fg=PAPER if key == s.seed else BLUE)
        self.title.configure(
            text=f"{NAMES[s.arm]}    /    第 {s.index} 步    ·    已读 {s.row['seen']:,} 组新样本"
        )
        counts = self.history.counts(s.arm, self.metric)
        if counts is None:
            suffix = "当前方法不适用"
        else:
            n, total, parts = counts
            entries = "   ".join(f"种子 {k} 计 {v}" for k, v in zip(SEEDS, parts, strict=True))
            suffix = f"{NAMES[s.arm]}合计 {n}/{total}     {entries}"
        self.note.configure(text=f"{EXPLAIN[self.metric]}    {suffix}")
        for name, b in self.columns.items():
            b.configure(bg=TINT if name == self.metric else PAPER)
        for b in (self.next, self.prev):
            state = self.history.next(self.arm, self.seed, self.metric, self.step)
            b.configure(state="normal" if state else "disabled")
        r = s.row
        vals = [r[f] for f in ("gradient_dot", "adjusted_dot", "proposal", "stored")] + [s.final]
        for j, (v, x) in enumerate(zip(self.values, vals, strict=True)):
            risk = x < 0 if j < 2 else x > 0
            v.configure(text=number(x), fg=RED if risk else INK)
        self.loss.configure(
            text=f"学习率  {r['lr']:.5g}       新任务损失  {r['task']['loss']:.5f}       回放损失  {r['replay']['loss']:.5f}       裁剪前梯度范数  {r['before_clip']:.4f}       正向计数线  {s.threshold:.3g}"
        )
        for lab, title in zip(self.details, lines(s), strict=True):
            lab.configure(text=title)
        self.details[0].configure(fg=RED if s.event("band") else TEAL)
        self.chart()

    def chart(self, *_):
        c = self.canvas
        w, h = c.winfo_width(), c.winfo_height()
        if w < 200 or h < 65:
            return
        c.delete("all")
        start = 139
        dx = (w - start - 94) / 120
        top = 29
        dy = (h - top - 13) / len(self.history.arms)
        self.where = (start, dx, top, dy)

        def text(x, y, t, color=MUTED, anchor="w", heavy=False, size=14):
            c.create_text(
                x,
                y,
                text=t,
                fill=color,
                anchor=anchor,
                font=face(size, "bold" if heavy else "normal"),
            )

        text(0, 13, "方法  /  训练步")
        text(w - 4, 13, "标记数", anchor="e")
        for j in (1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120):
            text(start + (j - 0.5) * dx, 13, str(j), MUTED, "center", False, 13)
        for i, m in enumerate(self.history.arms):
            y = top + (i + 0.5) * dy
            values = self.history.events(m, self.seed, self.metric)
            selected = m == self.arm
            if selected:
                c.create_rectangle(0, y - dy * 0.5, w, y + dy * 0.5, fill=TINT, width=0)
            text(3, y, NAMES[m], TEAL if selected else BODY, heavy=selected)
            if values is None:
                c.create_line(start, y, start + dx * 120, y, fill=RULE)
                text(w - 4, y, "—", anchor="e")
            else:
                items = set(values)
                for k in range(1, 121):
                    x = start + (k - 1) * dx
                    color = RED if self.metric != "changed" else TEAL
                    c.create_rectangle(
                        x,
                        y - dy * 0.28,
                        x + dx - (2.2 if k % 10 == 0 else 0.9),
                        y + dy * 0.28,
                        width=0,
                        fill=color if k in items else "#DDE6ED",
                    )
                text(w - 4, y, f"{len(items)} / 120", INK, "e", selected)
            x = start + dx * (self.step - 1)
            if selected:
                c.create_rectangle(
                    x - 1.2, y - dy * 0.39, x + dx + 0.2, y + dy * 0.39, width=2, outline=NAV
                )
        c.create_line(x + dx / 2, top - 1, x + dx / 2, h - 9, fill=NAV, dash=(2, 3))

    def pick(self, e):
        x, dx, top, dy = self.where
        index = int((e.y - top) // dy)
        if not 0 <= index < len(self.history.arms):
            return
        step = max(1, min(120, int((e.x - x) // dx) + 1)) if e.x >= x else self.step
        self.select(self.history.arms[index], step=step)


def main():
    history = load()
    configure_windows()
    w = tk.Tk()
    w.title("Rank1   /   从梯度到参数")
    w.minsize(1010, 625)
    w.geometry(f"{min(1300, w.winfo_screenwidth() - 55)}x{min(765, w.winfo_screenheight() - 85)}")
    Inspector(w, history)
    w.mainloop()


if __name__ == "__main__":
    main()
