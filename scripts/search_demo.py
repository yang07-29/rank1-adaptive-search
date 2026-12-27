"""A local searchable viewer for verified FiQA rankings. Run with PySide6 installed."""
import csv
import json
from pathlib import Path
import sys
from PySide6.QtCore import Qt, QRectF, QPointF
from PySide6.QtGui import QFont, QFontDatabase, QColor, QFontMetricsF, QPainter, QPen
from PySide6.QtWidgets import QApplication, QLineEdit, QWidget
from evaluate import digest, read_json
from explain_ranking import ledger, contrast

ROOT = Path(__file__).resolve().parents[1]
W, H = 1440, 736
INK, GRAY, BLUE, RED = "#202932", "#52616c", "#164d91", "#a43d20"
BG, LIGHT, LINE = "#ffffff", "#f4f6f7", "#d7dee4"
MODES = ["initial", "blend@20", "learned@20"]
TITLES = ["混合初排", "等权融合", "学习排序"]
FUSION = {
    "original": ("原始权重", "沿用原排序器的三项检索权重。"),
    "anchor": ("语义混合", "保留一半原检索权重，另一半分给 BGE。"),
    "static": ("静态校准", "用金融域标注学一组权重，所有查询共用。"),
    "context": ("逐题校准", "根据两路召回的重合度、分差等调整权重。"),
}


def fusion_runs(root, recs):
    """Load completed, matched runs without importing the training stack."""
    runs = {}
    for key, source in (("fresh", "fresh_fp32"), ("archive", "archived_bf16")):
        folder = root / key
        if not (folder/"metrics.json").is_file():
            continue
        report = read_json(folder/"metrics.json")
        pred, table = folder/"predictions.jsonl", folder/"per_query.csv"
        if (report["source"] != source or digest(pred) != report["predictions_sha256"]
                or digest(table) != report["per_query_sha256"]):
            raise ValueError(f"Mismatched fusion report: {key}")
        with pred.open(encoding="utf8") as f:
            rows = {row["qid"]: row for row in map(json.loads, f)}
        with table.open(encoding="utf8") as f:
            scores = {(r["qid"], r["system"]): r for r in csv.DictReader(f)}
        if rows.keys() != recs.keys() or report["queries"] != len(recs):
            raise ValueError(f"Missing fusion queries: {key}")
        if any(report["systems"][k]["qwen_pairs"] != 10*len(rows) for k in FUSION):
            raise ValueError(f"Unequal fusion budget: {key}")
        for q, row in rows.items():
            ids = recs[q][0]["initial"]
            called = set(row["called"])
            if len(row["called"]) != 10 or len(called) != 10 or not called <= set(ids):
                raise ValueError(f"Invalid Qwen budget: {key}/{q}")
            if "fresh" in runs and called != set(runs["fresh"][0][q]["called"]):
                raise ValueError(f"Different Qwen inputs: {q}")
            for method in FUSION:
                order = row["order"][method]
                if sorted(order) != sorted(ids) or scores[q, method]["first_doc"] != order[0]:
                    raise ValueError(f"Inconsistent fusion ranking: {key}/{q}/{method}")
        runs[key] = rows, scores, report["systems"]
    return runs


def setup_fonts():
    folder = Path("C:/Windows/Fonts")
    if folder.exists():
        for f in ("msyh.ttc","msyhbd.ttc","georgiab.ttf","segoeui.ttf","segoeuib.ttf","consola.ttf"):
            QFontDatabase.addApplicationFont(str(folder/f))
    global CN
    CN = next((s for s in ["Microsoft YaHei","PingFang SC","Noto Sans CJK SC","Source Han Sans SC"]
               if s in QFontDatabase.families()), QApplication.font().family())


def face(n, bold=False, family=None):
    f = QFont(family or CN)
    f.setPixelSize(round(n))
    f.setBold(bold)
    f.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    return f


class Search(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Rank1   /   FiQA2018")
        self.setMinimumSize(950, 505)
        self.resize(1310, 670)
        self.setMouseTracking(True)
        self.data = ledger(ROOT/"reports")
        self.recs = self.data[0]
        self.topics = json.loads((ROOT/"docs/fiqa-topics.json").read_text("utf8"))
        self.pos = json.loads((ROOT/"reports/11-pairwise/fiqa/positions.json").read_text())
        self.gate = json.loads((ROOT/"reports/13-query-gate/evaluation.json").read_text())["budgets"]
        self.timer = json.loads((ROOT/"reports/14-batches/timing.json").read_text())
        self.stats = json.loads((ROOT/"reports/14-batches/summary.json").read_text())
        self.fusion = fusion_runs(ROOT/"reports/23-fusion", self.recs)
        self.run = next(iter(self.fusion), None)
        self.method = "anchor"
        self.input = QLineEdit(self)
        self.input.setPlaceholderText("输入案例关键词或查询编号")
        self.input.setFrame(False)
        self.input.setClearButtonEnabled(True)
        self.input.setStyleSheet("QLineEdit {background:#fff; color:#192534; padding:0; border:0;}")
        self.input.returnPressed.connect(self.search)
        self.input.textEdited.connect(self.filter)
        self.regions = {}
        self.hover = None
        self.suggest = False
        self.notice = ""
        self.mode, self.tab, self.budget = 0, 0, 2
        self.choose("6800")
        self.picker()
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setFocus()

    def picker(self):
        self.input.clear()
        self.input.setFocus()
        self.filter()

    def choose(self, q):
        self.q, self.start, self.tab, self.mode = q, 0, 0, 0
        self.suggest = False
        self.notice = ""
        self.input.setText(self.topics.get(q, {}).get("title", q))
        self.input.clearFocus()
        self.selected = self.positive()
        self.update()

    def positive(self):
        order, rel, _ = self.recs[self.q]
        return next((d for d in order["learned@20"] if d in rel), None)

    def change(self, mode):
        self.mode, self.start = mode, 0
        self.selected = self.positive()
        self.update()

    def view(self, tab):
        if tab == 3:
            self.input.setText(self.topics.get(self.q, {}).get("title", self.q))
            self.input.clearFocus()
        self.suggest, self.tab = False, tab
        self.update()

    def matches(self):
        query = self.input.text().strip().lower()
        if query in self.recs:
            return [query]
        if query.isdigit():
            return [q for q in sorted(self.recs) if q.startswith(query)][:6]
        return [q for q in ["6800","4968",*sorted(set(self.topics)-{"6800","4968"})]
                if q in self.topics and all(k in (self.topics[q]["title"]+" "+self.topics[q]["tags"]).lower()
                                            for k in query.split())]

    def filter(self):
        self.suggest = True
        self.update()

    def search(self):
        matches = self.matches()
        if matches:
            self.choose(matches[0])
        else:
            self.suggest = True
            self.update()

    def select_doc(self, d):
        self.selected = d
        self.update()

    def locate(self):
        if self.positive():
            self.start = min(16, self.order.index(self.positive()))
            self.selected = self.positive()
            self.update()

    def resizeEvent(self, ev):
        self.s = min(self.width()/W, self.height()/H)
        self.dx = int((self.width()-W*self.s)/2)
        self.input.setGeometry(self.dx+round(266*self.s), round(21*self.s), round(590*self.s), round(42*self.s))
        self.input.setFont(face(19*self.s))
        super().resizeEvent(ev)

    def at(self, p):
        x, y = (p.x()-self.dx)/self.s, p.y()/self.s
        return next((k for k,(rect, _) in reversed(list(self.regions.items())) if rect.contains(x,y)), None)

    def mouseMoveEvent(self, ev):
        self.hover = self.at(ev.position())
        self.setCursor(Qt.CursorShape.PointingHandCursor if self.hover else Qt.CursorShape.ArrowCursor)
        self.update()

    def mousePressEvent(self, ev):
        key = self.at(ev.position())
        self.suggest = False
        if key:
            self.regions[key][1]()
        self.update()

    def wheelEvent(self, ev):
        if self.tab == 0:
            self.page(-2 if ev.angleDelta().y() > 0 else 2)

    def page(self, by):
        self.start = max(0,min(16,self.start+by))
        self.update()

    def click(self, name, x,y,w,h, func):
        self.regions[name] = (QRectF(x,y,w,h), func)

    def text(self, x,y,s,n=18,c=INK,b=False,align="left",family=None,limit=None):
        f = face(n,b,family)
        met = QFontMetricsF(f)
        s = str(s)
        if limit:
            s = met.elidedText(s,Qt.TextElideMode.ElideRight,int(limit))
        width = met.horizontalAdvance(s)
        if align == "right":
            x -= width
        elif align == "center":
            x -= width/2
        self.p.setFont(f)
        self.p.setPen(QColor(c))
        self.p.drawText(QPointF(x,y),s)

    def box(self,x,y,w,h,c):
        self.p.fillRect(QRectF(x,y,w,h),QColor(c))

    def line(self,x,y,u,v,c=LINE,w=1):
        self.p.setPen(QPen(QColor(c),w))
        self.p.drawLine(QPointF(x,y),QPointF(u,v))

    def paintEvent(self, ev):
        p = self.p = QPainter(self)
        try:
            p.fillRect(self.rect(),QColor(BG))
            p.translate(self.dx,0)
            p.scale(self.s,self.s)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            self.regions = {}
            self.header()
            if self.suggest:
                self.list_choices()
            elif self.tab==0:
                self.results()
            elif self.tab==1:
                self.measures()
            elif self.tab==2:
                self.timings()
            else:
                self.same_budget()
        finally:
            p.end()

    def header(self):
        t = self.text
        t(44,55,"Rank1",34,INK,True,family="Georgia")
        t(170,51,"FiQA",20,GRAY,True,family="Segoe UI")
        self.box(244,15,641,54,"#9cabb8")
        self.box(245,16,640,52,BG)
        self.box(877,15,102,54,BLUE)
        t(928,49,"检索",20,BG,True,"center")
        self.click("search",877,15,102,54,self.search)
        for j,s in enumerate(("查案例", "调用预算", "性能实测", "同预算")):
            x = 1045 + j*105
            t(x,50,s,18,BLUE if j==self.tab else GRAY,j==self.tab,"center")
            if self.tab == j:
                self.box(x-42,81,84,3,BLUE)
            self.click(f"tab{j}",x-52,10,104,72,lambda j=j:self.view(j))
        self.line(0,85,W,85)
        self.line(44,694,1396,694)
        t(45,720,"FiQA2018    /    离线评分回放     ·     648 条查询可按编号检索，6 条支持中文主题检索",15,GRAY)
        t(1394,720,"实验记录     /     Qwen2.5-1.5B  LoRA",15,GRAY,False,"right")

    def show_fusion(self, *, q=None, run=None, method=None):
        if q:
            self.choose(q)
        self.run = run or self.run
        self.method = method or self.method
        self.view(3)

    def same_budget(self):
        t = self.text
        if not self.fusion:
            t(44,144,"未找到同预算实验记录",28,INK,True)
            return
        rows, scores, systems = self.fusion[self.run]
        q = self.q
        row = rows[q]
        initial, rel, _ = self.recs[q]
        base = row["order"]["original"]
        d = self.selected or base[0]
        old_rank = base.index(d)+1
        t(44,144,"Qwen 读同样的 10 篇，换权重后排名怎么变？",29,INK,True)
        for x,key,label in [(1130,"fresh","FP32 重跑"), (1318,"archive","BF16 存档")]:
            active = key==self.run
            color = BLUE if active else GRAY if key in self.fusion else "#a2acb6"
            t(x,140,label,19,color,active,"center")
            if active:
                self.box(x-55,152,110,3,BLUE)
            if key in self.fusion:
                self.click("fusion-"+key,x-78,103,156,56,lambda k=key:self.show_fusion(run=k))
        label = "标注相关" if d in rel else "未标注为相关"
        read = "Qwen 已评分" if d in row["called"] else "Qwen 未读，使用学生模型估计"
        t(44,195,f"查询  {q}      /      文档  {d}      ·      {label}      ·      {read}",19,GRAY)
        t(1054,195,"快捷案例",17,GRAY)
        for x,qid in [(1213,"10039"),(1340,"1948")]:
            t(x,195,qid,20,BLUE,qid==q,"center")
            self.click("case"+qid,x-55,161,110,48,lambda k=qid:self.show_fusion(q=k))

        t(61,256,"选择融合方法",17,GRAY)
        for x,label in [(444,f"{len(rows)} 题均分"),(597,"本题得分"),(755,"文档名次"),(886,"升降")]:
            t(x,256,label,17,GRAY,False,"right")
        self.line(44,271,906,271)
        for i,(key,(label,_)) in enumerate(FUSION.items()):
            y = 272+i*57
            name = "policy-"+key
            active = self.method==key
            rank = row["order"][key].index(d)+1
            delta = old_rank-rank
            if active or self.hover==name:
                self.box(44,y,862,56,"#eef4fb" if active else LIGHT)
            if active:
                self.box(44,y,3,56,BLUE)
            t(61,y+36,label,19,BLUE,active)
            t(163,y+36,key,17,GRAY,family="Consolas")
            t(444,y+36,f"{systems[key]['ndcg@10']:.5f}",20,INK,active,"right","Consolas")
            t(597,y+36,f"{float(scores[q,key]['ndcg@10']):.5f}",20,INK,active,"right","Consolas")
            t(755,y+36,rank,21,INK,active,"right","Consolas")
            change = f"升 {delta}" if delta>0 else f"降 {-delta}" if delta<0 else "—"
            t(886,y+36,change,18,"#176849" if delta>0 else RED if delta<0 else GRAY,True,"right")
            self.line(44,y+56,906,y+56)
            self.click(name,44,y,862,56,lambda k=key:self.show_fusion(method=k))

        label, note = FUSION[self.method]
        weights = row["weights"][self.method]
        ranks = [*self.pos[q][d],initial["initial"].index(d)+1]
        t(956,256,label+"    /    检索权重占比",19,INK,True)
        t(1395,256,"原始名次",17,GRAY,False,"right")
        self.line(955,271,1396,271)
        for i,signal in enumerate(("BM25","BGE","RRF")):
            y = 308+i*52
            share = weights[i]/sum(weights)
            t(956,y,signal,18,INK,True)
            self.box(1033,y-13,161,10,LIGHT)
            self.box(1033,y-13,161*share,10,BLUE)
            t(1277,y,f"{share:.1%}",18,INK,False,"right","Consolas")
            t(1395,y,ranks[i] or "未进前百",17,GRAY,False,"right")
        t(956,457,note,17,INK)
        t(956,490,"三项权重之和不变，Qwen 两项系数也不变。",17,GRAY)

        t(44,554,"点击原始名次，跟踪对应文档",19,INK,True)
        t(1395,554,"绿色下划线表示标注相关",16,"#176849",False,"right")
        for i,doc in enumerate(base):
            x = 44+i*68
            name = "track"+str(i+1)
            self.box(x,573,60,46,BLUE if doc==d else "#e4edf8" if self.hover==name else LIGHT)
            t(x+30,603,i+1,20,BG if doc==d else INK,doc==d,"center","Consolas")
            if doc in rel:
                self.box(x,623,60,4,"#176849")
            self.click(name,x,573,60,54,lambda doc=doc:self.select_doc(doc))
        t(44,667,"得分为整榜 nDCG@10，升降相对原始权重。静态校准和逐题校准额外使用了 FiQA 训练集与开发集标注。",17,GRAY)

    def list_choices(self):
        qs = self.matches()
        self.text(244,162,"选择一个问题" if qs else "没有匹配的问题",28,INK,True)
        self.text(244,206,"试试输入「新股」「汇率」「低价股」或查询编号，按回车打开第一条结果。",18,GRAY)
        self.line(244,234,979,234)
        self.text(1046,272,"关于这些问题",19,INK,True)
        for i,s in enumerate(["从 FiQA2018 选取六个案例。","中文概述取自历史问答，","仅用于分析检索结果。","","其余问题可通过编号查询","候选名次和模型评分。"]):
            self.text(1046,318+i*34,s,17,GRAY)
        if not qs:
            self.text(265,273,"查看全部案例",20,BLUE)
            self.click("reset",243,235,300,62,self.picker)
        for i,q in enumerate(qs):
            yy=235+i*62
            key="opt"+q
            if self.hover==key or i==0:
                self.box(245,yy,733,61,"#eef4fb")
            self.text(264,yy+39,q,18,GRAY,family="Consolas")
            self.text(354,yy+39,self.topics.get(q,{}).get("title","查看该查询的 20 篇候选"),20,BLUE,limit=610)
            self.text(948,yy+39,"→",19,BLUE,False,"right")
            self.line(244,yy+61,979,yy+61)
            self.click(key,245,yy,732,61,lambda q=q:self.choose(q))

    def results(self):
        t = self.text
        q = self.q
        topic = self.topics.get(q,{})
        order, rel, metrics = self.recs[q]
        key = MODES[self.mode]
        self.order = order[key]
        t(44,144,topic.get("title","查看候选排名"),30,INK,True)
        t(1220,140,"查询编号   "+q,18,GRAY,False,"right")
        t(1394,140,"切换问题",18,BLUE,True,"right")
        self.click("switch",1270,100,135,58,self.picker)
        for j,name in enumerate(TITLES):
            x=44+j*146
            t(x,201,name,20,BLUE if self.mode==j else GRAY,j==self.mode)
            if self.mode==j:
                self.box(x,215,81,3,BLUE)
            self.click("mode"+str(j),x-8,170,120,49,lambda j=j:self.change(j))
        t(539,200,"nDCG@10   %.4f"%metrics[key]["ndcg@10"],18,GRAY)
        t(823,200,f"{self.start+1}–{self.start+4} / 20",16,GRAY,False,"right")
        for label,step,xx,k in [("‹",-4,852,"prev"),("›",4,893,"next")]:
            t(xx,201,label,29,BLUE if 0<=self.start+step<=16 else "#a6b1bd",True,"center","Segoe UI")
            self.click(k,xx-17,165,36,52,lambda step=step:self.page(step))
        self.line(44,219,915,219)
        for i,d in enumerate(self.order[self.start:self.start+4]):
            yy=220+i*116
            title,desc = topic.get("docs",{}).get(d,("候选文档 "+d,
                   "BM25 名次 %s　　BGE 名次 %s　　Qwen 分类名次 %s"%(
                       self.pos[q][d][0] or "未进前百",self.pos[q][d][1] or "未进前百",order["rerank@20"].index(d)+1)))
            if d==self.selected or self.hover == "doc"+str(i):
                self.box(44,yy,872,115,"#f0f5fb" if d==self.selected else "#f6f7f8")
            t(66,yy+41,self.start+i+1,24,GRAY,False,"left","Segoe UI")
            t(113,yy+38,title,22,BLUE,True,limit=630)
            t(893,yy+37,"标注相关" if d in rel else "文档  "+d,16,"#176849" if d in rel else GRAY,d in rel,"right")
            f = QFontMetricsF(face(17))
            n = len(desc)
            while n>0 and f.horizontalAdvance(desc[:n])>780:
                n-=1
            if n<len(desc) and len(desc)-n<8:
                n-=8
            t(113,yy+71,desc[:n],17,GRAY)
            t(113,yy+97,desc[n:],17,GRAY,limit=774)
            self.line(44,yy+115,915,yy+115)
            self.click("doc"+str(i),44,yy,872,115,lambda d=d:self.select_doc(d))
        self.line(948,183,948,660)
        pos = self.positive()
        selected = self.selected or self.order[0]
        if pos and selected!=pos:
            self.compare(pos,selected)
        else:
            self.inspect_doc(selected, pos)

    def inspect_doc(self,d,pos):
        t=self.text
        q=self.q
        order=self.recs[q][0]
        t(988,201,"标注回答" if pos else "候选详情",20,INK,True)
        t(1394,201,"文档  "+d,16,GRAY,False,"right")
        title=self.topics.get(q,{}).get("docs",{}).get(d,[f"候选文档 {d}"])[0]
        t(988,256,title,21,INK,True,limit=411)
        for i,key in enumerate(MODES):
            x=990+i*144
            color=BLUE if i==self.mode else GRAY
            t(x,325,str(order[key].index(d)+1),43,color,i==self.mode,"left","Segoe UI")
            t(x,359,TITLES[i],17,color)
        self.line(988,385,1396,385)
        a,b=self.pos[q][d]
        rows=[("关键词检索   BM25",f"第 {a} 名" if a else "未进前 100"),
              ("语义检索   BGE",f"第 {b} 名" if b else "未进前 100"),
              ("分类器   Qwen",f"第 {order['rerank@20'].index(d)+1} 名"),
              ("分类概率",f"{self.data[1][q][d][4]:.4f}")]
        for i,(k,v) in enumerate(rows):
            t(988,428+44*i,k,18,GRAY)
            t(1393,428+44*i,v,19,INK,True,"right")
        self.line(988,591,1396,591)
        if pos:
            t(988,629,"定位标注回答  →",18,BLUE,True)
            self.click("locate",980,595,239,54,self.locate)
            t(988,666,"点击另一篇文档，比较五项排序分差。",16,GRAY)
        else:
            t(988,629,"这 20 篇没有标注正例。",18,GRAY)

    def compare(self,a,b):
        t=self.text
        _,_,parts,gap=contrast(self.data,self.q,a,b)
        t(988,201,"学习排序的分差",20,INK,True)
        t(1394,201,"返回详情",17,BLUE,False,"right")
        self.click("back",1288,165,115,52,lambda:self.select_doc(a))
        t(988,256,f"标注 {a}  −  当前 {b}",20,GRAY)
        t(988,320,f"{gap:+.4f}",43,BLUE if gap>=0 else RED,True,family="Segoe UI")
        t(988,361,"向左为标注回答失分，向右为得分。",17,GRAY)
        self.line(1200,393,1200,621,"#9eabb5")
        for i,(k,v) in enumerate(zip(["BM25","BGE","混合名次","分类名次","分类概率"],parts.values())):
            y=416+i*46
            t(988,y+5,k,18,INK)
            dx=89*v/max(1.0,max(map(abs,parts.values())))
            self.box(1200+min(0,dx),y-10,abs(dx),12,BLUE if v>0 else RED)
            t(1393,y+5,f"{v:+.4f}",19,INK,False,"right","Consolas")
        t(988,666,"五项合计为模型分差，不代表因果贡献。",16,GRAY)

    def measures(self):
        t=self.text
        t(44,151,"哪些问题值得调用 Qwen？",32,INK,True)
        t(44,197,"FiQA2018 的 648 条查询，每条有 20 篇候选。选择预算，比较不同的分配方法。",20,GRAY)
        t(44,263,"调用比例",21,INK,True)
        for i,b in enumerate(self.gate):
            x=245+i*139
            c=BLUE if i==self.budget else GRAY
            t(x,263,f"{b['percent']}%",22,c,i==self.budget,"center")
            if i==self.budget:
                self.box(x-41,281,82,4,BLUE)
            self.click(f"budget{i}",x-66,217,130,69,lambda i=i:setattr(self,"budget",i))
        b=self.gate[self.budget]
        self.line(44,287,1395,287)
        t(44,339,"分配方法",18,GRAY)
        t(830,339,"平均 nDCG@10",18,GRAY,False,"right")
        for i,(name,key) in enumerate([("均匀随机的期望","random_expected"),("优先处理检索分歧","disagreement"),("预测重排收益","ridge")]):
            y=404+i*74
            v=b["ndcg@10"][key]
            t(44,y,name,21,INK,i==2)
            self.box(285,y-15,390,8,"#dce2e6")
            self.box(285,y-15,(v-.37)/.06*390,8,BLUE if i==2 else "#8194a5")
            t(830,y+1,f"{v:.5f}",26,BLUE if i==2 else INK,True,"right","Segoe UI")
        t(284,604,"0.37",16,GRAY)
        t(675,604,"0.43",16,GRAY,False,"right")
        self.line(906,322,906,622)
        t(966,350,"计划交给 Qwen 打分",20,GRAY)
        t(966,418,f"{b['qwen_pairs']:,} / 12,960",42,BLUE,True,family="Segoe UI")
        t(966,458,f"{b['qwen_queries']} 条查询，每条 20 篇文档",19,INK)
        t(966,532,"全量调用得分",18,GRAY)
        t(1386,532,"0.42085",21,INK,True,"right")
        t(966,581,"仅用检索特征",18,GRAY)
        t(1386,581,"0.38485",21,INK,True,"right")
        t(44,659,"离线模拟固定配额。分配时只读取检索名次。调用减少的比例不能直接换算成响应时间。",18,GRAY)

    def timings(self):
        t=self.text
        t(44,151,"同一批文档，改变组批顺序",32,INK,True)
        t(44,198,"单张 A100 80GB，BF16，每批 16 对。比较原始顺序与在 160 对输入内按长度排序。",20,GRAY)
        t(44,266,"四轮打分耗时（秒）",20,INK,True)
        t(936,266,"实验范围",20,INK,True)
        self.line(44,285,1395,285)
        for i,label in enumerate(["第 1 轮","第 2 轮","第 3 轮","第 4 轮","中位数"]):
            t(282+133*i,337,label,18,GRAY,False,"right")
        for i,k in enumerate(["original","bucketed"]):
            a=self.timer["arms"][k]
            y=405+80*i
            t(44,y,["原始顺序","按长度组批"][i],21,INK,True)
            for j,x in enumerate(a["seconds"]+[a["median_seconds"]]):
                t(282+133*j,y,f"{x:.3f}",24,BLUE if i else INK, j==4,"right","Segoe UI")
        self.line(44,519,818,519)
        t(44,573,"补齐后的位置总数",19,GRAY)
        t(814,574,"714,064    →    344,592",22,INK,True,"right")
        self.line(875,312,875,618)
        for i,(s,v) in enumerate([("查询数","48"),("文档对","960"),("打分吞吐比",f"{self.stats['scoring_speedup']:.2f} 倍"),
                                  ("首位发生变化",f"{self.stats['changed_first']} 条"),("平均 nDCG@10","0.40853 → 0.40725")]):
            t(935,340+i*62,s,19,GRAY)
            t(1390,340+i*62,v,21,RED if i==3 else INK,True,"right")
        t(44,659,"计时含组批、模型前向与结果还原。未计入加载、分词、召回和排队。每种顺序各预热两批。",18,GRAY)


if __name__=="__main__":
    app = QApplication(sys.argv)
    setup_fonts()
    w = Search()
    w.show()
    sys.exit(app.exec())
