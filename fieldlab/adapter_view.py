"""Inspect the actual ten-way outputs of all 256 component settings per free query."""

from functools import lru_cache
import tkinter as tk

from .adapter_math import focus, rank
from .adapter_report import load
from .desktop import block, button, label, dropdown
from .examples import FILE
from .io import read, require
from .view import BLUE, BODY, INK, MUTED, PALE, PAPER, RED, RULE, TEAL, face

NAMES = [
    "端口占用",
    "远程任务保活",
    "寻找大文件",
    "当前 Shell",
    "多文件检索",
    "已删文件恢复",
    "保序去重",
    "文件行数",
    "停命令，保留终端",
    "只列子目录",
    "公网地址",
    "目录总大小",
]


@lru_cache(maxsize=1)
def inputs():
    return read(FILE.with_name("session.json"))["queries"]


def state(index, mask):
    require(0 <= index < 12 and 0 <= mask < 256, "No such intervention")
    record = inputs()[index]
    overview, raw = load()
    case = overview["cases"][index]
    matrix = raw["rows"][index]["scores"]
    a, b = focus(record)
    order = rank(matrix[mask])

    def diff(k):
        return matrix[k][a] - matrix[k][b]

    return dict(
        query=record["query"],
        first=record["ids"][order[0]],
        selected=[
            (record["ids"][i], order.index(i) + 1, matrix[mask][i]) for i in (a, b)
        ],
        value=diff(mask),
        start=diff(0),
        end=diff(255),
        changed=[diff(mask | (1 << j)) - diff(mask & ~(1 << j)) for j in range(8)],
        average=[x["mean"] for x in case["factors"]],
        positive=[x["positive"] for x in case["factors"]],
        negative=[x["negative"] for x in case["factors"]],
    )


class Components(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, bg=PAPER)
        self.index, self.mask = 0, 255
        self.names = {
            k: v
            for sample in read(FILE)["samples"].values()
            for k, v in sample["topics"].items()
        }
        top = block(self, PALE)
        top.pack(fill="x")
        row = block(top, PALE)
        row.pack(fill="x", padx=24, pady=(14, 10))
        self.back = button(
            row, "‹  返回读者对照", self.place_forget, 14, BLUE, PAPER, True
        )
        self.back.pack(side="left", padx=(0, 14))
        labels = {i: f"{i + 1:02}    {title}" for i, title in enumerate(NAMES)}
        self.menu = dropdown(row, labels, 0, self.select)
        self.menu.pack(side="left", ipady=1)
        self.stress = self.shape_button = None
        if all(
            (FILE.parent / name).is_file()
            for name in ("shapes.json.gz", "shape-report.json")
        ):
            self.shape_button = button(
                row, "比较批大小  ›", self.sensitivity, 14, BLUE, PAPER, True
            )
        self.controls = {}
        for value, name in [
            (255, "全开"),
            (0, "全关"),
            (170, "只开前馈"),
            (85, "只开注意力"),
        ]:
            b = button(
                row, name, lambda z=value: self.pick(z), 14, BLUE, PAPER, True, padx=13
            )
            b.pack(side="right", padx=3)
            self.controls[value] = b
        self.prompt = label(top, "", 18, INK, True)
        self.prompt.pack(anchor="w", padx=27, pady=(0, 15))
        footer = block(self, PALE)
        footer.pack(fill="x", side="bottom")
        self.hint = label(footer, "", 14, BODY)
        self.hint.pack(anchor="w", padx=25, pady=(10, 4))
        label(
            footer,
            "八组共 256 种实测组合，离线切换。只改变 LoRA 增量，保留基座。数值表示偏向哪篇，不代表准确率。",
            13,
            MUTED,
        ).pack(anchor="w", padx=25, pady=(0, 12))
        base = block(self)
        base.pack(expand=True, fill="both")
        base.columnconfigure(0, weight=2, minsize=358)
        base.columnconfigure(2, weight=3, minsize=615)
        base.rowconfigure(0, weight=1)
        left = block(base)
        left.grid(row=0, column=0, sticky="nsew", padx=24, pady=18)
        block(base, RULE, width=1).grid(row=0, column=1, sticky="ns")
        grid = block(base)
        grid.grid(row=0, column=2, sticky="nsew", padx=23, pady=(16, 12))
        for i in range(5):
            grid.columnconfigure(i, weight=1)
        for j, text in enumerate(
            ("解码层", "分支", "LoRA 开关", "当前开减关", "Shapley 值")
        ):
            label(grid, text, 14, MUTED, True).grid(row=0, column=j, pady=(0, 9))
        self.toggles, self.marginals, self.contributions = [], [], []
        for i in range(8):
            a = 7 * (i // 2)
            r = 2 * i + 1
            block(grid, RULE, height=1).grid(row=r, column=0, columnspan=5, sticky="ew")
            grid.rowconfigure(r + 1, weight=1, minsize=32)
            label(grid, f"{a} – {a + 6}", 15, INK).grid(row=r + 1, column=0)
            label(grid, "前馈" if i % 2 else "注意力", 15, INK).grid(
                row=r + 1, column=1
            )
            b = button(
                grid,
                "",
                lambda j=i: self.toggle(j),
                14,
                BLUE,
                PAPER,
                True,
                padx=0,
                pady=2,
            )
            b.pack_propagate(False)
            b.configure(width=7)
            b.grid(row=r + 1, column=2)
            b.bind("<Enter>", lambda e, j=i: self.explain(j))
            b.bind("<Leave>", lambda e: self.explain(None))
            self.toggles.append(b)
            for j, dest in enumerate((self.marginals, self.contributions), 3):
                number = label(grid, "", 17, BODY)
                number.configure(font=face(17, "normal", "Consolas"))
                number.grid(row=r + 1, column=j)
                dest.append(number)
        left.columnconfigure(0, weight=1)
        self.badge = label(left, "", 14, MUTED, True)
        self.badge.grid(row=0, column=0, sticky="w")
        self.diff = label(left, "", 24, INK, True)
        self.diff.grid(row=1, column=0, sticky="w", pady=(5, 3))
        self.bounds = label(left, "", 13, BODY)
        self.bounds.grid(row=2, column=0, sticky="w")
        self.chosen = []
        for i in range(3):
            r = 3 + 3 * i
            left.rowconfigure(r, weight=1, minsize=10)
            block(left, RULE, height=1).grid(row=r, column=0, sticky="ew")
            name = label(left, "", 16, INK, True)
            name.grid(row=r + 1, column=0, sticky="w")
            value = label(left, "", 14, MUTED)
            value.grid(row=r + 2, column=0, sticky="w", pady=(3, 2))
            self.chosen.append((name, value))
        self.draw()

    def sensitivity(self):
        if self.index != 8:
            return
        if self.stress is None:
            from .adapter_shape_view import ShapeCheck

            self.stress = ShapeCheck(self)
        self.stress.open(self.mask)

    def select(self, i):
        self.index = i
        self.draw()

    def pick(self, mask):
        self.mask = mask
        self.draw()

    def toggle(self, j):
        self.pick(self.mask ^ (1 << j))
        self.explain(j)

    def explain(self, j):
        if j is None:
            tip = "当前列只改变本行。右列按所有加入次序取平均。正值偏向甲，负值偏向乙。"
        else:
            a, b = self.s["positive"][j], self.s["negative"][j]
            tip = (
                f"其他七组有 128 种组合。打开这一组，{a} 种使甲更占优，{b} 种使乙更占优，"
                f"{128 - a - b} 种没有改变分差。"
            )
        self.hint.configure(text=tip)

    def draw(self):
        if self.shape_button is not None:
            if self.index == 8:
                self.shape_button.pack(side="left", padx=12)
            else:
                self.shape_button.pack_forget()
        s = self.s = state(self.index, self.mask)
        self.prompt.configure(text=s["query"])
        self.badge.configure(
            text=f"开启 {self.mask.bit_count()} / 8 组      ·      组合编号 {self.mask}"
        )
        self.diff.configure(text=f"甲 − 乙     {s['value']:+.4f}")
        self.bounds.configure(text=f"全关 {s['start']:+.4f}       全开 {s['end']:+.4f}")
        for i, (doc, pos, val) in enumerate(s["selected"]):
            name, number = self.chosen[i]
            title = self.names.get(doc, "帖子 " + doc)
            name.configure(text=("甲" if not i else "乙") + "    " + title)
            number.configure(text=f"#{doc}       第 {pos} 名       分差 {val:+.4f}")
        name, number = self.chosen[-1]
        name.configure(text="当前第一名     #" + s["first"], fg=TEAL)
        number.configure(text=self.names.get(s["first"], "十篇共同候选中的最高分"))
        for k, b in self.controls.items():
            b.configure(
                fg=PAPER if self.mask == k else BLUE,
                bg=TEAL if self.mask == k else PAPER,
            )
        for j, b in enumerate(self.toggles):
            on = self.mask & (1 << j)
            b.configure(
                text="已开" if on else "已关",
                fg=PAPER if on else MUTED,
                bg=TEAL if on else PALE,
            )
            for values, tags in (
                (s["changed"], self.marginals),
                (s["average"], self.contributions),
            ):
                item = values[j]
                tags[j].configure(
                    text=f"{item:+.4f}",
                    fg=TEAL if item > 0 else RED if item < 0 else MUTED,
                )
        self.explain(None)
