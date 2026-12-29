"""Interactive replay without private text, models, optional dependencies or ground truth."""

import tkinter as tk

from .desktop import block, button, label
from .examples import FILE, load, with_weight
from .view import Results, BLUE, BODY, INK, MUTED, PALE, PAPER, RULE, TEAL


class Examples(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, bg=PAPER)
        self.samples = load()
        self.arm = "base"
        self.weight = None
        self.key = None
        self.questions, self.arms, self.weights = {}, {}, {}
        top = block(self, PALE, height=124)
        top.pack(fill="x")
        top.pack_propagate(False)
        line = block(top, PALE)
        line.pack(fill="x", padx=24, pady=(16, 10))
        for val, name in [("port", "查端口对应的进程"), ("stop", "停命令，保留终端")]:
            b = button(line, name, lambda k=val: self.switch(k), 15, BODY, PAPER, True, padx=13)
            b.pack(side="left", padx=(0, 6))
            self.questions[val] = b
        self.desk = None
        self.budget_button = button(line, "手动分配 36 篇  ›", self.budget, 15, BLUE, PAPER, True)
        self.budget_button.pack(side="left", padx=(15, 0))
        self.reader_lab = None
        if (FILE.parent / "attribution.json").is_file() and (
            FILE.parent / "subsets.json.gz"
        ).is_file():
            self.component_button = button(
                line, "分组开关 LoRA  ›", self.components, 15, BLUE, PAPER, True
            )
            self.component_button.pack(side="left", padx=(7, 0))
        self.regression = None
        if (FILE.parent / "intent.json.gz").is_file():
            self.regression_button = button(
                line, "调换动作对象  ›", self.regress, 15, BLUE, PAPER, True
            )
            self.regression_button.pack(side="left", padx=(7, 0))
        label(line, "自由提问   /   无人工标注", 14, MUTED).pack(side="right")
        self.prompt = label(top, "", 19, INK, True)
        self.prompt.pack(fill="x", padx=27, pady=4)
        foot = block(self, PALE, height=35)
        foot.pack(side="bottom", fill="x")
        foot.pack_propagate(False)
        self.cost = label(foot, "", 13, MUTED)
        self.cost.pack(side="right", padx=21)
        self.description = label(foot, "", 13, MUTED)
        self.description.pack(side="left", padx=24)
        bar = block(self, height=55)
        bar.pack(fill="x")
        bar.pack_propagate(False)
        for i, (a, name) in enumerate([("base", "Qwen 基座"), ("lora", "Qwen + LoRA")]):
            b = button(bar, name, lambda a=a: self.read(a), 14, BODY, PAPER, True)
            b.pack(side="left", padx=(24 if not i else 3, 4))
            self.arms[a] = b
        label(bar, "排序方式", 14, MUTED).pack(side="left", padx=(26, 9))
        for w, name in [
            (None, "只比分差"),
            (0, "前级"),
            (0.25, "读者 25%"),
            (0.5, "50%"),
            (0.75, "75%"),
            (1, "100%"),
        ]:
            b = button(bar, name, lambda w=w: self.blend(w), 14, BLUE, PAPER, True, padx=9)
            b.pack(side="left", padx=2)
            self.weights[w] = b
        block(self, RULE, height=1).pack(fill="x")
        self.results = Results(self)
        self.results.pack(fill="both", expand=True)
        self.switch("port")

    def regress(self):
        if self.regression is None:
            from .intent_view import Intent

            self.regression = Intent(self)
        self.regression.place(x=0, y=0, relwidth=1, relheight=1)
        self.regression.lift()

    def components(self):
        if self.reader_lab is None:
            from .adapter_view import Components

            self.reader_lab = Components(self)
        self.reader_lab.menu.choose(0 if self.key == "port" else 8)
        self.reader_lab.pick(255 if self.arm == "lora" else 0)
        self.reader_lab.place(x=0, y=0, relwidth=1, relheight=1)
        self.reader_lab.lift()

    def budget(self):
        if self.desk is None:
            from .example_budget import BudgetDesk

            self.desk = BudgetDesk(self)
        self.desk.place(x=0, y=0, relwidth=1, relheight=1)
        self.desk.lift()

    @staticmethod
    def light(group, selected):
        for key, b in group.items():
            b.configure(
                fg=PAPER if key == selected else BLUE,
                bg=TEAL if key == selected else PAPER,
            )

    def switch(self, key):
        self.key = key
        self.prompt.configure(text=self.samples[key][0]["question"])
        self.light(self.questions, key)
        self.draw(reset=True)

    def read(self, arm):
        self.arm = arm
        self.draw()

    def blend(self, weight):
        self.weight = weight
        self.draw()

    def draw(self, reset=False):
        previous = None if reset else self.results.selected
        self.light(self.arms, self.arm)
        self.light(self.weights, self.weight)
        original, pair = self.samples[self.key]
        n = sum(original["allocation"]["tokens"])
        self.cost.configure(text=f"实测    前级 10 对   ·   两个模型各 10 对，{n:,} tokens")
        if self.weight is None:
            self.description.configure(
                text="按读者分差排序，同分保留初排顺序。切换后跟随选中的同一篇。"
            )
            self.results.open(pair, self.arm)
        else:
            info = with_weight(original, pair, self.arm, self.weight)
            self.description.configure(text="按名次折扣混合。百分比是读者权重，同分保留前级顺序。")
            self.results.open(info, "fixed10" if self.weight else "fixed0")
        if previous:
            self.results.select(previous)
