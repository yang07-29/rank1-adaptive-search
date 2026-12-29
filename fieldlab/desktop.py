"""Native search and rank replay. The replay runs without third-party packages or models."""

import argparse
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
import sys
import tkinter as tk

from .audit import DEFAULT
from .cases import Archive, FILTERS, NAMES, STAGES, live, quota, score
from .io import GROUPS
from . import reader_pair
from .view import (
    BODY,
    BLUE,
    INK,
    MUTED,
    NAV,
    PALE,
    PAPER,
    RULE,
    TEAL,
    TINT,
    Results,
    face,
)

SAMPLES = [
    ("停止命令", "How do I stop a command without killing my terminal?"),
    ("端口占用", "Which process is listening on port 8080?"),
    ("保留原序去重", "How to remove duplicate lines without changing their order?"),
    ("远程任务保活", "How do I keep a program running after I close my SSH session?"),
    ("查看大文件", "How can I find the biggest files in a directory on Linux?"),
]
LIVE_NAMES = {
    "joint": "初排",
    "fixed0": "前级重排",
    "fixed6": "Qwen 读 6 篇",
    "fixed10": "Qwen 读 10 篇",
}


def configure_windows():
    if sys.platform == "win32":
        import ctypes

        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except OSError:
            ctypes.windll.user32.SetProcessDPIAware()


def block(parent, bg=PAPER, **kw):
    return tk.Frame(parent, bg=bg, bd=0, highlightthickness=0, **kw)


def label(parent, text, size=15, color=INK, bold=False, bg=None, **kw):
    return tk.Label(
        parent,
        text=text,
        font=face(size, "bold" if bold else "normal"),
        fg=color,
        bg=bg or parent.cget("bg"),
        anchor="w",
        padx=0,
        pady=0,
        bd=0,
        **kw,
    )


def button(parent, text, cmd, size=15, fg=BLUE, bg=None, bold=False, padx=10, pady=5):
    return tk.Button(
        parent,
        text=text,
        command=cmd,
        font=face(size, "bold" if bold else "normal"),
        bd=0,
        relief="flat",
        overrelief="flat",
        highlightthickness=0,
        activebackground=TINT,
        activeforeground=TEAL,
        cursor="hand2",
        padx=padx,
        pady=pady,
        bg=bg or parent.cget("bg"),
        fg=fg,
        disabledforeground=MUTED,
    )


def dropdown(parent, options, initial, onpick):
    b = tk.Menubutton(
        parent,
        fg=INK,
        bg=PAPER,
        font=face(15),
        relief="flat",
        activebackground=TINT,
        cursor="hand2",
        padx=10,
        pady=3,
        bd=0,
        anchor="w",
        takefocus=True,
    )
    m = tk.Menu(
        b,
        tearoff=False,
        bd=1,
        font=face(15),
        bg=PAPER,
        fg=INK,
        activebackground=TEAL,
        activeforeground=PAPER,
    )

    def choose(k):
        b.configure(text=options[k] + "  ▾")
        onpick(k)

    for k, v in options.items():
        m.add_command(label=v, command=lambda k=k: choose(k))
    b.configure(menu=m, text=options[initial] + "  ▾")
    b.choose = choose
    return b


def entry(parent, text, size):
    e = tk.Entry(
        parent,
        textvariable=text,
        bg=PAPER,
        fg=INK,
        insertbackground=INK,
        selectbackground=TEAL,
        selectforeground=PAPER,
        font=face(size),
        relief="flat",
        bd=0,
    )
    return e


def create_search(options):
    if options.portable:
        from .laptop import LaptopSearch as Search
    else:
        from .runtime import Search

    initial = options.retrieval_only or options.portable
    engine = Search(options.root, options.device, initial, options.folder, options.backend).open(
        options.forum
    )
    if options.portable:
        from .portable import attach

        attach(engine, baseline=options.baseline)
    return engine


class Studio:
    def __init__(self, w, options, *, loader=create_search):
        self.w, self.options = w, options
        self.archive = self.engine = None
        self.queue = Queue()
        self.busy = False
        self.archive_id = 0
        self.live_result = None
        self.comparing = None
        self.exchange = None
        self.case_result = None
        self.pending = None
        self.budget = 0 if options.retrieval_only else 10
        self.matches = []
        self.casepos = 0
        self.mode = "live" if options.root and not options.replay else "replay"
        self.papers = None
        self.paper_folder = options.folder.parent / "26-scholar"
        self.examples = None
        if getattr(options, "examples", False) or (
            not options.root
            and not options.replay
            and not (options.folder / "cases.json.gz").is_file()
        ):
            self.mode = "examples"
        if getattr(options, "papers", False):
            self.mode = "papers"
        self.query = tk.StringVar(value=SAMPLES[0][1] if options.forum == "unix" else "")
        self.pattern = tk.StringVar()
        self.kind = "curated"
        self.forum = None
        self.state = "尚未加载"
        self.live_error = self.archive_error = ""
        w.title("Rank1  ·  重复问题检索")
        w.configure(bg=PAPER)
        w.geometry(
            f"{min(1360, w.winfo_screenwidth() - 40)}x{min(820, w.winfo_screenheight() - 85)}"
        )
        w.minsize(1030, 650)
        self.make_header()
        self.make_controls()
        self.make_body()
        from .batch_view import BatchBoard

        self.board = BatchBoard(self)
        self.query.trace_add("write", self.invalidate)
        self.mode_to(self.mode)
        w.bind("<Control-l>", lambda e: self.focus())
        w.bind("<Control-Left>", lambda e: self.cycle(-1))
        w.bind("<Control-Right>", lambda e: self.cycle(1))
        w.bind("<Escape>", lambda e: self.exit_exchange())
        w.protocol("WM_DELETE_WINDOW", self.close)
        self.dead = False
        if (options.folder / "cases.json.gz").is_file():
            self.start("archive", lambda: Archive(options.folder, options.root))
        else:
            self.archive_error = "未找到冻结回放文件，请使用包含 reports/25-fields 的完整仓库。"
        if self.mode == "live":
            self.state = "正在加载本地索引与模型"
            self.start("engine", lambda: loader(options))
        self.loader = loader
        self.show()
        self.poll()

    def close(self):
        if self.dead:
            return
        self.dead = True
        self.w.after_cancel(self.poll_handle)
        face.cache_clear()
        self.w.destroy()

    def start(self, kind, fn, tag=None):
        def runner():
            try:
                data = fn()
                self.queue.put((kind, tag, data, None))
            except Exception as ex:
                self.queue.put((kind, tag, None, ex))

        Thread(target=runner, daemon=True).start()

    def poll(self):
        if self.dead:
            return
        while True:
            try:
                k, tag, result, err = self.queue.get_nowait()
            except Empty:
                break
            if k == "batch":
                self.board.finished(result, err)
                continue
            if k == "pair":
                self.busy = False
                self.state = "本机模型已就绪"
                if tag is self.live_result:
                    if err:
                        self.live_error = f"原始读者对照未完成。{type(err).__name__}"
                        print(f"pair: {type(err).__name__}: {err}", file=sys.stderr, flush=True)
                    else:
                        tag["paired"] = result
                        if self.mode == "live":
                            self.comparing = tag
                if self.mode in ("batch", "live"):
                    self.show()
                continue
            if k == "case" and tag != self.archive_id:
                continue
            if err:
                print(f"{k}: {type(err).__name__}: {err}", file=sys.stderr, flush=True)
                msg = f"{type(err).__name__}  ·  {str(err)[:135]}"
                if k in ("engine", "result"):
                    self.busy = False
                    self.live_error = msg
                    self.state = "本地模型不可用" if k == "engine" else "可重新搜索"
                else:
                    self.archive_error = msg
                self.show()
                continue
            if k == "archive":
                self.archive = result
                if self.kind == "curated" and not self.archive.guides:
                    self.kind_button.choose("all")
                else:
                    self.filter()
            elif k == "case":
                self.case_result = result
            elif k == "engine":
                self.engine = result
                self.state = "本机模型已就绪"
                if self.pending and self.mode == "live":
                    q, n = self.pending
                    self.pending = None
                    self.submit(q, n)
            elif k == "result":
                self.busy = False
                if getattr(self.options, "brief", False):
                    from .examples import describe

                    result = describe(result)
                self.live_result = result
                self.state = "本机模型已就绪"
            if self.mode == "batch":
                self.board.ready()
            elif (self.mode == "live") == (k in ("engine", "result")):
                self.show()
        self.poll_handle = self.w.after(60, self.poll)

    def make_header(self):
        bar = block(self.w, NAV, height=64)
        bar.pack(fill="x")
        bar.pack_propagate(False)
        tk.Label(bar, text="Rank1", fg=PAPER, bg=NAV, font=face(28, "bold", "Georgia"), bd=0).pack(
            side="left", padx=(27, 14)
        )
        label(bar, "重复问题检索", 15, "#C6D5DF").pack(side="left", padx=(0, 33))
        self.tabs = {}
        search = ("live", "实时搜索") if self.options.root else ("examples", "读者对照")
        menus = [search, ("replay", "实验复盘"), ("batch", "批次实验")]
        if not self.options.root and (self.paper_folder / "weight-features.json.gz").is_file():
            menus.append(("papers", "论文检索"))
        for k, txt in menus:
            b = button(bar, txt, lambda k=k: self.mode_to(k), 16, PAPER, NAV, True, padx=18, pady=8)
            b.pack(side="left", padx=2)
            self.tabs[k] = b
        self.pair_btn = button(
            bar, "对照 LoRA", self.compare, 15, PAPER, TEAL, True, padx=14, pady=7
        )
        self.status = label(bar, "", 14, "#D9E4EA")
        self.status.pack(side="right", padx=27)
        self.page = block(self.w)
        self.controls = block(self.page, PALE, height=124)
        self.controls.pack(fill="x")
        self.controls.pack_propagate(False)

    def make_controls(self):
        search = block(self.controls, PALE)
        self.search_frame = search
        box = block(search, RULE, height=46)
        box.pack(fill="x", padx=28, pady=(19, 9))
        box.pack_propagate(False)
        self.submit_btn = button(box, "搜索", self.submit, 17, PAPER, TEAL, True, padx=29)
        self.submit_btn.pack(side="right", fill="y")
        frame = block(box)
        frame.pack(expand=True, fill="both", padx=(1, 0), pady=1)
        self.search_box = entry(frame, self.query, 18)
        self.search_box.pack(side="left", fill="both", expand=True, padx=15)
        self.search_box.bind("<Return>", lambda e: self.submit())
        line = block(search, PALE)
        line.pack(fill="x", padx=28)
        if self.options.forum == "unix":
            label(line, "试试", 14, MUTED).pack(side="left", padx=(0, 7))
            self.samples = []
            for text, q in SAMPLES:
                b = button(line, text, lambda q=q: self.sample(q), 14, BLUE, padx=9)
                b.pack(side="left")
                self.samples.append(b)
        self.budgets = {}
        if not self.options.retrieval_only:
            for v in (10, 6, 0):
                b = button(line, str(v) + " 篇", lambda v=v: self.set_budget(v), 14, INK, padx=12)
                b.pack(side="right", padx=2)
                self.budgets[v] = b
            self.set_budget(self.budget)
            label(line, "Qwen 预算", 14, MUTED).pack(side="right", padx=8)
        else:
            label(line, "仅运行检索与融合", 14, MUTED).pack(side="right", padx=4)
        cases = block(self.controls, PALE)
        self.case_frame = cases
        top = block(cases, PALE)
        top.pack(fill="x", padx=28, pady=(18, 13))
        sites = {None: "全部社区", **{g: g for g in GROUPS}}
        self.site_button = dropdown(top, sites, None, self.change_site)
        self.site_button.pack(side="left", pady=1, ipady=3)
        self.kind_button = dropdown(top, FILTERS, "curated", self.change_kind)
        self.kind_button.pack(side="left", padx=9, ipady=3)
        self.next_btn = button(top, "下一题  ›", lambda: self.cycle(1), 15, BLUE, PAPER, True)
        self.next_btn.pack(side="right", padx=(6, 0))
        self.prev_btn = button(top, "‹  上一题", lambda: self.cycle(-1), 15, BLUE, PAPER, True)
        self.prev_btn.pack(side="right")
        self.counter = label(top, "", 14, MUTED)
        self.counter.pack(side="right", padx=13)
        self.find_btn = button(top, "查找", self.find, 15, PAPER, TEAL, True, padx=20)
        self.find_btn.pack(side="right")
        find = block(top, PAPER)
        find.pack(fill="both", expand=True)
        self.find_box = entry(find, self.pattern, 15)
        self.find_box.pack(fill="both", expand=True, padx=10, pady=2)
        self.find_box.bind("<Return>", lambda e: self.find())
        self.find_box.bind("<Escape>", lambda e: self.reset())
        line = block(cases, PALE)
        line.pack(fill="x", padx=28)
        self.exchange_button = button(
            line, "交换阅读预算", self.enter_exchange, 14, BLUE, PAPER, True, 10, 3
        )
        self.key_label = label(line, "", 14, TEAL, True)
        self.key_label.pack(side="right", padx=(12, 0))
        self.question = label(line, "", 18, INK, True)
        self.question.pack(side="left", fill="x", expand=True)
        self.question.bind("<Configure>", lambda e: self.refresh_title())

    def make_body(self):
        self.foot = block(self.page, PALE, height=35)
        self.foot.pack(side="bottom", fill="x")
        self.foot.pack_propagate(False)
        self.foot_left = label(self.foot, "", 13, MUTED)
        self.foot_left.pack(side="left", padx=24)
        self.foot_right = label(self.foot, "", 13, MUTED)
        self.foot_right.pack(side="right", padx=24)
        self.toolbar = block(self.page, height=55)
        self.toolbar.pack(fill="x")
        self.toolbar.pack_propagate(False)
        block(self.page, RULE, height=1).pack(fill="x")
        self.blank = block(self.page)
        self.blank_main = label(self.blank, "", 23, INK, True)
        self.blank_main.pack(pady=(100, 13))
        self.note = label(self.blank, "", 15, MUTED, wraplength=850, justify="center")
        self.note.pack()
        self.toggle = button(
            self.blank, "打开实验复盘", lambda: self.mode_to("replay"), 15, TEAL, PAPER, True
        )
        self.results = Results(self.page)

    def focus(self):
        self.exit_exchange()
        if self.mode == "papers":
            self.papers.box.focus_set()
            self.papers.box.select_range(0, "end")
            return "break"
        if self.mode == "examples":
            self.examples.results.canvas.focus_set()
            return "break"
        if self.mode == "batch":
            self.board.box.focus_set()
            return "break"
        w = self.search_box if self.mode == "live" else self.find_box
        w.focus_set()
        w.select_range(0, "end")
        return "break"

    def mode_to(self, k):
        self.exit_exchange()
        self.pair_btn.pack_forget()
        self.comparing = None
        self.mode = k
        for key, b in self.tabs.items():
            b.configure(bg="#304961" if k == key else NAV, fg=PAPER if k == key else "#C5D2DD")
        if self.papers is not None:
            self.papers.pack_forget()
        if k == "papers":
            from .paper_view import Papers

            self.page.pack_forget()
            self.board.pack_forget()
            if self.examples is not None:
                self.examples.pack_forget()
            if self.papers is None:
                self.papers = Papers(self.w, self.paper_folder)
            self.papers.pack(fill="both", expand=True)
            self.status.configure(text="SCIDOCS    /    离线重排")
            return
        if k == "examples":
            self.page.pack_forget()
            self.board.pack_forget()
            if self.examples is None:
                from .example_view import Examples

                self.examples = Examples(self.w)
            self.examples.pack(fill="both", expand=True)
            self.status.configure(text="本地记录    /    不调用模型")
            return
        if self.examples is not None:
            self.examples.pack_forget()
        if k == "batch":
            self.page.pack_forget()
            self.board.pack(fill="both", expand=True)
            self.board.ready()
            return
        self.board.pack_forget()
        self.page.pack(fill="both", expand=True)
        self.search_frame.pack_forget()
        self.case_frame.pack_forget()
        if k == "live" and hasattr(self, "loader"):
            self.load_if_needed()
            if self.engine and self.pending and not self.busy:
                queued, self.pending = self.pending, None
                self.submit(*queued)
        (self.search_frame if k == "live" else self.case_frame).pack(fill="both", expand=True)
        self.show()

    def load_if_needed(self):
        if self.options.root and self.state == "尚未加载":
            self.state = "正在加载本地索引与模型"
            self.start("engine", lambda: self.loader(self.options))

    def invalidate(self, *_):
        if self.busy or self.state == "本地模型不可用":
            return
        self.pending = None
        if self.live_result is not None or self.live_error:
            self.live_error = ""
            self.live_result = None
            self.comparing = None
            if self.mode == "live":
                self.show()

    def set_budget(self, n):
        if self.busy:
            return
        if n != self.budget:
            self.invalidate()
        self.budget = n
        for v, b in self.budgets.items():
            b.configure(bg=TEAL if n == v else PAPER, fg=PAPER if n == v else INK)

    def sample(self, q):
        if self.busy:
            return
        self.query.set(q)
        self.search_box.focus_set()
        self.search_box.icursor("end")
        self.submit()

    def submit(self, q=None, n=None):
        if self.busy or self.mode != "live" or not self.options.root:
            return
        if self.board.working:
            self.live_error = "批次实验正在运行，请稍后再试。"
            self.show()
            return
        q = (q if q is not None else self.query.get()).strip()
        if n is None:
            n = self.budget
        if not q or len(q) > 300:
            self.live_error = "请用 1 到 300 个字符描述你要找的英文问题。"
            self.show()
            return
        self.live_error = ""
        if self.engine is None:
            if self.state == "本地模型不可用":
                self.live_error = "模型加载失败。请检查私有目录和运行环境。"
            else:
                self.pending = (q, n)
            self.show()
            return
        self.busy = True
        self.state = "正在检索与重排"
        self.comparing = None
        cache = hasattr(self.engine, "disable_reader_adapter") and n == 10
        self.start("result", lambda: live(self.engine, q, n, retain_inputs=cache))
        self.show()

    def change_kind(self, k):
        self.kind = k
        self.filter()

    def change_site(self, k):
        self.forum = k
        self.filter()

    def reset(self):
        self.pattern.set("")
        self.filter()

    def find(self):
        if self.pattern.get().strip() and self.kind == "curated":
            self.kind_button.choose("all")
        else:
            self.filter()

    def filter(self):
        if not self.archive:
            return
        self.archive_error = ""
        self.matches = self.archive.choose(self.kind, self.forum, self.pattern.get())
        self.casepos = 0
        self.refresh_case()

    def cycle(self, direction):
        self.exit_exchange()
        if self.mode == "papers":
            self.papers.cycle(direction)
            return "break"
        if self.mode == "replay" and self.matches:
            self.casepos = (self.casepos + direction) % len(self.matches)
            self.refresh_case()
        return "break"

    def refresh_case(self):
        self.exit_exchange()
        if self.comparing is self.case_result:
            self.comparing = None
        self.archive_id += 1
        self.case_result = None
        n = len(self.matches)
        self.counter.configure(text=f"{self.casepos + 1:,} / {n:,}" if n else "0 条")
        if n:
            key = self.matches[self.casepos]
            self.start("case", lambda: self.archive.get(key), self.archive_id)
        if self.mode == "replay":
            self.show()

    def refresh_title(self):
        from .view import fit

        if self.mode == "replay":
            text = self.case_result["question"] if self.case_result else ""
            self.question.configure(
                text=fit(text, max(150, self.question.winfo_width() - 8), face(18, "bold"))
            )

    def empty(self, head, text, allow=False):
        self.results.pack_forget()
        self.blank.pack(expand=True, fill="both")
        self.blank_main.configure(text=head)
        self.note.configure(text=text)
        self.toggle.pack_forget()
        if allow:
            self.toggle.pack(pady=20)

    def choose(self, k):
        if self.results.stage != k:
            self.results.switch(k)
        for name, b in self.stage_buttons.items():
            b.configure(fg=PAPER if k == name else BODY, bg=TEAL if k == name else PAPER)
        self.bill(k)

    def enter_exchange(self):
        if self.mode != "replay" or not self.case_result or self.exchange is not None:
            return
        if getattr(self.archive, "exchanges", None) is None:
            return
        from .exchange_view import Experiment

        self.exchange = Experiment(self)

    def exit_exchange(self):
        if self.exchange is not None:
            self.exchange.frame.destroy()
            self.exchange = None
            self.exchange_button.focus_set()
            return "break"

    def compare(self):
        """Only a live ten-pair result may request one additional base-model pass."""
        self.exit_exchange()
        if self.mode == "batch":
            return
        info = self.live_result if self.mode == "live" else self.case_result
        if not info or info["cfg"]["reader"] != reader_pair.TUNED:
            return
        if self.comparing is info:
            self.comparing = None
        elif "paired" in info:
            self.comparing = info
        elif info["key"]:
            info["paired"] = reader_pair.archived(self.archive, info)
            self.comparing = info
        elif "reader_inputs" in info and not self.busy and not self.board.working:
            self.busy = True
            self.state = "正在计算同一批文档的基座分数"
            self.start("pair", lambda: reader_pair.physical(self.engine, info), info)
        elif self.board.working:
            self.foot_left.configure(text="批次实验正在运行，结束后再对照基座。")
            return
        self.show()

    def bill(self, k):
        info = self.results.info
        n = quota(k, info["allocation"])
        tokens = sum(info["allocation"]["tokens"][:n])
        if k in reader_pair.HEADINGS:
            extra = (
                f"nDCG@10  {score(info['orders'][k], info['positives']):.4f}"
                if info["key"]
                else f"基座另用 {info['extra_ms']:.0f} ms"
            )
            self.cost.configure(text=f"每路 10 篇   ·   每路 {tokens:,} tokens   ·   {extra}")
        elif info["key"]:
            m = score(info["orders"][k], info["positives"])
            self.cost.configure(
                text=f"Qwen 读 {n} 篇     ·     {tokens:,} tokens     ·     nDCG@10  {m:.4f}"
            )
        else:
            t = info["costs"]
            self.cost.configure(
                text=f"本次实测    {t['reader_pairs']} 篇     ·     {t['reader_tokens']:,} tokens     ·     {t['total_ms']:.0f} ms"
            )

    def show(self):
        if self.mode in ("examples", "papers"):
            return
        self.exchange_button.pack_forget()
        self.pair_btn.pack_forget()
        if self.mode == "batch":
            self.board.ready()
            return
        state = "disabled" if self.busy else "normal"
        self.search_box.configure(state=state)
        for b in list(self.budgets.values()) + getattr(self, "samples", []):
            b.configure(state=state)
        for b in self.toolbar.winfo_children():
            b.destroy()
        live_mode = self.mode == "live"
        self.submit_btn.configure(
            text="搜索中" if self.busy else "搜索",
            state="disabled" if self.busy or not self.options.root else "normal",
        )
        if live_mode:
            if self.options.root:
                name = self.options.forum
                amount = f"{len(self.engine.data.ids):,} 篇" if self.engine else self.state
                self.status.configure(text=f"{name}    /    {amount}")
            else:
                self.status.configure(text="未连接私有模型")
            self.foot_left.configure(text="输入英文问题，按 Enter 搜索。Ctrl + L 返回搜索框。")
            self.foot_right.configure(text="单题现场计算   ·   没有人工标签")
            if not self.options.root:
                self.empty(
                    "实时搜索需要本地语料和模型",
                    "当前仓库可以直接回放冻结的实验。准备本地索引后，用 --root 指定工作目录。",
                    True,
                )
                return
            if self.live_error:
                self.empty("这次搜索未完成", self.live_error, True)
                return
            if not self.engine:
                msg = (
                    "准备完成后自动执行这次搜索。"
                    if self.pending
                    else "可以先输入英文问题，也可以在实验复盘中查看已评分的样本。"
                )
                self.empty("正在加载本地模型", msg, True)
                return
            if self.busy:
                self.empty(self.state, "检索、分词和模型推理都在本机执行。")
                return
            if self.live_result is None:
                self.empty("找一篇问过同一件事的旧帖", "按 Enter 搜索，或选择上方的示例问题。")
                return
            info = self.live_result
            stages = list(info["orders"])
            if not info["cfg"]["front"] and len(stages) >= 2:
                stages.remove("fixed0")
            selected = stages[-1]
            t = info["costs"]
            model = info["cfg"]["reader"] or "仅检索"
            self.foot_left.configure(
                text=f"现场前向   ·   {model}    /    检索 {t['retrieve_ms']:.0f} ms    前级与准备 {t['prepare_ms']:.0f} ms    读者 {t['read_ms']:.0f} ms"
            )
            self.foot_right.configure(text=f"前级 {t['front_pairs']} 对   ·   自由提问，无人工标注")
            names = LIVE_NAMES
        else:
            self.status.configure(
                text=f"离线回放    /    {len(self.archive.flags):,} 题"
                if self.archive
                else "实验记录"
            )
            self.foot_left.configure(
                text="支持社区 / 题号或关键词。Ctrl + ← / → 切换问题，Esc 清空查找。"
            )
            self.foot_right.configure(text="已冻结的排序   ·   不调用模型")
            self.key_label.configure(text=self.case_result["key"] if self.case_result else "")
            self.refresh_title()
            if self.archive_error:
                self.empty("无法打开实验记录", self.archive_error)
                return
            if not self.archive or (self.matches and not self.case_result):
                self.empty("正在读取冻结记录", "按社区加载该题的候选、模型分数、正例和预算分配。")
                return
            if not self.matches:
                self.empty(
                    "没有符合条件的问题",
                    "切换为全部问题或清空搜索条件。公开版可按社区/题号或精选案例的中文主题查找。",
                )
                return
            info = self.case_result
            if getattr(self.archive, "exchanges", None) is not None and self.comparing is None:
                self.exchange_button.pack(side="right", before=self.key_label, padx=(12, 0))
            names = NAMES
            stages = list(STAGES)
            stages.insert(stages.index("token_cap"), "decision_dp")
            if not info["cfg"]["front"]:
                stages.remove("fixed0")
            selected = info["guide"].get("stage") if self.kind == "curated" else None
            if selected not in stages:
                selected = {
                    "gain": "probe6",
                    "loss": "probe6",
                    "better": "decision_dp",
                    "worse": "decision_dp",
                    "demote": "fixed10",
                    "promote": "fixed10",
                }.get(self.kind, "joint")
            n = len(info["positives"])
            front = info["cfg"]["front"] or "无额外模型"
            self.foot_left.configure(
                text=f"已标 {n} 篇正例    /    前级 {front}    /    读者 {info['cfg']['reader']}"
            )
        if info["cfg"]["reader"] == reader_pair.TUNED and (info["key"] or "reader_inputs" in info):
            caption = "同文档对照" if info["key"] or "paired" in info else "对照基座  +10 篇"
            if self.comparing is info:
                caption = "返回检索"
                info = info["paired"]
                names = reader_pair.HEADINGS
                stages = list(names)
                selected = "base"
                self.foot_left.configure(
                    text="只按 Qwen 分差排序    /    同一组十篇，不混入前级分数"
                )
                self.foot_right.configure(
                    text="冻结记录   ·   无新调用"
                    if info["key"]
                    else "本次前级 10 对   ·   读者共 20 对   ·   无人工标注"
                )
            self.pair_btn.configure(text=caption)
            self.pair_btn.pack(side="left", padx=13)
        self.blank.pack_forget()
        self.results.pack(fill="both", expand=True)
        self.results.open(info, selected)
        self.stage_buttons = {}
        self.cost = label(self.toolbar, "", 14, INK, True)
        self.cost.pack(side="right", padx=24)
        for i, k in enumerate(stages):
            b = button(
                self.toolbar, names[k], lambda k=k: self.choose(k), 14, BODY, bold=True, padx=8
            )
            b.pack(side="left", padx=(24 if i == 0 else 1, 1))
            self.stage_buttons[k] = b
        self.choose(selected)


def options(args=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root", type=Path, help="Private search workspace. Omit to browse the public study."
    )
    p.add_argument("--folder", type=Path, default=DEFAULT)
    p.add_argument("--forum", choices=GROUPS, default="unix")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--backend", choices=["exact", "flat", "hnsw"], default="exact")
    p.add_argument(
        "--replay",
        action="store_true",
        help="Open the replay first. No models load until requested.",
    )
    choice = p.add_mutually_exclusive_group()
    choice.add_argument("--retrieval-only", action="store_true")
    choice.add_argument("--portable", action="store_true")
    p.add_argument(
        "--baseline",
        action="store_true",
        help="Use the original full-text Qwen with portable weights.",
    )
    p.add_argument(
        "--papers", action="store_true", help="Explore the static-to-dynamic SCIDOCS score paths"
    )
    p.add_argument("--examples", action="store_true", help="Open the two free-query replays first")
    p.add_argument(
        "--brief",
        action="store_true",
        help="Show editorial topic notes instead of post text in live Unix search",
    )
    a = p.parse_args(args)
    if a.papers and (
        a.root
        or a.replay
        or a.examples
        or not (a.folder.parent / "26-scholar" / "weight-features.json.gz").is_file()
    ):
        p.error(
            "--papers needs the offline SCIDOCS features and cannot be combined with another starting view"
        )
    if a.examples and (a.root or a.replay):
        p.error("--examples is a standalone replay without --root or --replay")
    if a.brief and (not a.root or a.forum != "unix"):
        p.error("--brief requires --root and --forum unix")
    if a.baseline and not a.portable:
        p.error("--baseline requires --portable")
    if a.portable and a.device != "cuda":
        p.error("--portable requires --device cuda")
    return a


def main():
    args = options()
    configure_windows()
    root = tk.Tk()
    Studio(root, args)
    root.mainloop()


if __name__ == "__main__":
    main()
