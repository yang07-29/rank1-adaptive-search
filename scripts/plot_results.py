"""Generate the four project figures from archived rankings and paired comparisons.

Python + Matplotlib. Use --proof DIR for additional SVG/PDF and 600 dpi TIFFs.
"""
import argparse
import csv
import json
from pathlib import Path
from collections import Counter

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager
from matplotlib.path import Path as Shape
from matplotlib.patches import PathPatch, Rectangle

mpl.rcParams.update({"font.family": "sans-serif", "svg.fonttype": "none", "pdf.fonttype": 42,
                     "axes.spines.right": False, "axes.spines.top": False, "legend.frameon": False,
                     "font.size": 8, "axes.linewidth": .8, "svg.hashsalt":"Rank1"})
FONTS = {f.name for f in font_manager.fontManager.ttflist}
CN = next((s for s in ("Microsoft YaHei","Source Han Sans SC","PingFang SC","Noto Sans CJK SC",
                      "WenQuanYi Zen Hei") if s in FONTS), None)
LATIN = next(f for f in ("Arial","Liberation Sans","DejaVu Sans") if f in FONTS)
INK, MUTED, LIGHT = "#15283a","#495f72","#dce3e9"
BLUE, TEAL, RED = "#1855a0", "#087762", "#bc502d"
W = 1120


def page(h):
    if CN is None:
        raise RuntimeError("Install Noto Sans CJK SC or a supported Simplified Chinese font")
    fig = plt.figure(figsize=(W/144, h/144), facecolor="white")
    a = fig.add_axes([0,0,1,1], xlim=(0,W), ylim=(h,0))
    a.set_axis_off()
    return fig,a


def txt(a,x,y,s,size=20,col=INK,ha="left",bold=False):
    a.text(x,y,str(s),fontsize=size/2,family=LATIN if str(s).isascii() else CN, ha=ha, va="center",
           color=col, weight="bold" if bold else "normal",zorder=10)


def line(a,x,y,X,Y,color=LIGHT,w=1.3,style="-"):
    a.plot([x,X],[y,Y],color=color,lw=w/2,linestyle=style,solid_capstyle="butt",zorder=3)


def ribbon(a,x0,x1,y0,y1,height,fill):
    bend=(x1-x0)*.46
    points=[(x0,y0),(x0+bend,y0),(x1-bend,y1),(x1,y1),(x1,y1+height),
            (x1-bend,y1+height),(x0+bend,y0+height),(x0,y0+height),(x0,y0)]
    codes=[1,4,4,4,2,4,4,4,79]
    a.add_patch(PathPatch(Shape(points,codes),fc=fill,ec="none",zorder=2))


def flow(root):
    data = {}
    names = ("initial","blend@20","learned@20")
    with (root/"06-fiqa-rrf-bf16/eval/per_query.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            if row["system"] in names:
                r = int(row["first_rank"] or 21)
                item = data.setdefault(row["qid"],{})
                assert row["system"] not in item
                item[row["system"]] = (0 if r==1 else 1 if r<=10 else 2 if r<=20 else 3)
    assert len(data)==648 and all(len(q)==3 for q in data.values())
    paths=[tuple(item[n] for n in names) for item in data.values()]
    assert all(3 not in p or p==(3,3,3) for p in paths)
    counts=[Counter(p[i] for p in paths) for i in range(3)]
    up=sum(p[0]!=0 and p[2]==0 for p in paths)
    down=sum(p[0]==0 and p[2]!=0 for p in paths)
    fig,a=page(615)
    txt(a,31,40,f"重排后，首位命中的查询净增 {up-down} 条",32,bold=True)
    txt(a,1085,42,"FiQA2018    /    648 条查询",20,MUTED,"right")
    txt(a,32,85,"看每题最靠前的相关文档落在哪一档。带越宽，查询越多。",20,MUTED)
    for x,s,c in [(723,"上升","#40a28e"),(855,"下降","#e2875d"),(982,"留在同档","#ced9e4")]:
        a.add_patch(Rectangle((x,76),26,16,fc=c))
        txt(a,x+37,84,s,18,MUTED)
    line(a,32,114,1086,114)
    stages = (218,622,1026)
    edges=[]
    scale=.595
    for i,name in enumerate(["混合初排","两路等权","学习排序"]):
        cx=stages[i]
        txt(a,cx,151,name,22,INK,"center",True)
        ys=[184]
        for j in (0,1):
            ys.append(ys[-1]+counts[i][j]*scale+28)
        edges.append(ys)
    for i in range(2):
        blocks=Counter((p[i],p[i+1]) for p in paths)
        for direction in (0,1,-1):
            for j in range(3):
                for k in range(3):
                    if (k>j)-(k<j)!=direction or blocks[j,k]==0:
                        continue
                    y0=edges[i][j]+scale*sum(blocks[j,t] for t in range(k))
                    y1=edges[i+1][k]+scale*sum(blocks[t,k] for t in range(j))
                    fill=("#dce8f2","#e6ecf1","#e6ecf1")[j] if k==j else (
                          "#40a28e" if k<j else "#e2875d")
                    ribbon(a,stages[i]+38,stages[i+1]-38,y0,y1,scale*blocks[j,k],fill)
        for j in (0,1):
            n=blocks[0,0] if j==0 else blocks[1,1]
            ymid=(edges[i][j]+edges[i+1][j]+scale*(blocks[j,0]+blocks[0,j] if j else 0)+scale*n)/2
            txt(a,(stages[i]+stages[i+1])/2,ymid,f"{n} 条保持首位" if not j else f"{n} 条仍在第 2–10 名",18,MUTED,"center")
    for i,cx in enumerate(stages):
        for j,label in enumerate(("首位","第 2–10 名","第 11–20 名")):
            y=edges[i][j]
            n=counts[i][j]
            mid=y+n*scale/2
            for dx in [-38,38]:
                if i==0 and dx<0 or i==2 and dx>0:
                    continue
                line(a,cx+dx,y,cx+dx,y+n*scale,BLUE if j==0 else "#69859e",6)
            if not i:
                txt(a,32,mid,label,20,INK if not j else MUTED,bold=not j)
            txt(a,cx,mid,n,33 if j==0 else 25,BLUE if j==0 else INK,"center",True)
    line(a,32,537,1086,537)
    txt(a,32,572,f"从初排到学习排序，{up} 条升至第一，{down} 条失去第一。",20,INK,bold=True)
    txt(a,1085,572,f"图外还有 {counts[0][3]} 条，前 20 篇均无标注相关文档。",19,MUTED,"right")
    return fig


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def gains(root):
    weight=read(root/"12-weight-control/fiqa.json")
    w=weight["fitted_minus_equal"]
    summary=read(root/"06-fiqa-rrf-bf16/eval/summary.json")
    r=summary["comparisons"]["learned@20"]
    rows=[("混合初排 RRF",summary["systems"]["initial"]["ndcg@10"],r["delta_ndcg@10"],*r["ci95"])]
    for label,tag in [("仅拟合检索特征","retrieval"),("两路名次等权","blend")]:
        entry=read(root/f"10-fiqa-transfer/learned-vs-{tag}/comparison.json")
        assert entry["n_queries"]==648
        m=entry["metrics"]["ndcg@10"]
        rows.append((label,m["before"],m["delta"],*m["ci95"]))
    rows.append(("相同五项特征等权",weight["five_equal"],w["delta_ndcg@10"],*w["ci95"]))
    goal=weight["five_fitted"]
    assert all(abs(v+delta-goal)<1e-12 for _,v,delta,_,_ in rows)
    fig,a=page(534)
    txt(a,31,39,"固定五项特征后，学习权重提升了多少？",31,bold=True)
    txt(a,1085,41,f"FiQA2018    /    nDCG@10   {goal:.4f}",21,BLUE,"right",True)
    txt(a,31,83,"点表示学习排序减去对照的平均分差，横线表示 95% 配对置信区间。",20,MUTED)
    line(a,32,111,1085,111)
    for x,s,align in [(32,"对照方法","left"),(318,"对照得分","right"),(379,"nDCG@10 增益","left"),(1084,"平均差","right")]:
        txt(a,x,145,s,19,MUTED,align,True)
    def xp(v):
        return 382+v*7520
    for t in (0,2,4,6):
        x=xp(t/100)
        line(a,x,174,x,425,"#8197a9" if t==0 else LIGHT,1.6 if not t else 1.2)
        txt(a,x,448,f"{t/100:.2f}" if t else "0",18,MUTED,"center")
    for i,(label,v,delta,lo,hi) in enumerate(rows):
        y=199+i*68
        color=TEAL if i==3 else BLUE
        txt(a,32,y,label,21,INK,bold=(i==3))
        txt(a,318,y,f"{v:.4f}",22,INK,"right")
        line(a,xp(lo),y,xp(hi),y,color,4)
        for s in (lo,hi):
            line(a,xp(s),y-7,xp(s),y+7,color,2.6)
        a.scatter([xp(delta)],[y],s=76,marker='D' if i==3 else 'o',facecolor=color,edgecolor="white",linewidth=.8,zorder=5)
        txt(a,1084,y,f"{delta:+.5f}",22,color,"right",True)
    line(a,32,473,1086,473)
    txt(a,32,502,"五项等权已达 0.4169，单独学习权重再提升 0.00397。",19,INK,bold=True)
    txt(a,1085,502,"648 条查询  /  5,000 次配对重采样",18,MUTED,"right")
    return fig


def budgets(root):
    fixed=read(root/"17-partial/metrics.json")
    gate=read(root/"13-query-gate/evaluation.json")["budgets"]
    half=fixed["comparisons"]["distill_k10:disagreement_half"]
    assert half["wins"]+half["losses"]+half["ties"]==648
    fig,a=page(575)
    txt(a,31,39,"相同的评分预算，怎样分给 648 条查询？",30,bold=True)
    txt(a,1085,41,"FiQA2018   /   nDCG@10",20,MUTED,"right")
    txt(a,31,86,"蓝点为每题读相同篇数，橙方块为按检索分歧选出一部分题读满 20 篇。",20,MUTED)
    line(a,32,115,1085,115)
    for x,s,align,c in [(32,"预算","left",MUTED),(203,"评分对数","right",MUTED),
                        (827,"固定篇数","right",BLUE),(956,"按题分配","right",RED),(1085,"差值","right",MUTED)]:
        txt(a,x,145,s,19,c,align,True)
    def xp(v):
        return 259+(v-.38)*10080
    for tick in [38,39,40,41,42]:
        x=xp(tick/100)
        line(a,x,174,x,414)
        txt(a,x,145,f"{tick/100:.2f}",18,MUTED,"center")
    for i,row in enumerate(gate):
        y=195+i*50
        k=i*5
        v=fixed["systems"][f"distill_k{k}"]["ndcg@10"]
        b=row["ndcg@10"]["disagreement"]
        assert row["qwen_pairs"]==648*k
        if k==10:
            a.add_patch(Rectangle((23,y-23),1075,46,fc="#eaf2fb",ec="none",zorder=0))
            assert abs(v-b-half["delta_ndcg@10"])<1e-12
        for x,s,align,c in [(32,f"{row['percent']}%","left",INK),(203,f"{k*648:,}","right",INK),
                            (827,f"{v:.5f}","right",BLUE),(956,f"{b:.5f}","right",RED),
                            (1085,f"{v-b:+.5f}" if abs(v-b)>1e-8 else "0.00000","right",INK)]:
            txt(a,x,y,s,22,c,align,k==10)
        line(a,xp(b),y+6,xp(v),y-6,"#89a1b4",3.5)
        for score,dy,col,marker in [(b,6,RED,"s"),(v,-6,BLUE,"o")]:
            a.scatter([xp(score)],[y+dy],s=41,marker=marker,fc=col,ec="white",lw=.65,zorder=5)
    line(a,32,431,1085,431)
    lo,hi=half["ci95"]
    txt(a,31,469,"预算减半时，固定篇数的胜场更多，但平均得分略低。",23,INK,bold=True)
    txt(a,1085,469,f"{half['wins']} 胜    {half['ties']} 平    {half['losses']} 负",21,INK,"right",True)
    txt(a,31,512,f"平均差的 95% 配对区间为 [{lo:.5f}, {hi:+.5f}]，无法确认哪种分配更优。",19,MUTED)
    txt(a,31,545,"零预算时，固定篇数方案仍用学生模型估计全部分数。按题分配方案只用检索特征。",18,MUTED)
    return fig




def swings(root):
    field="delta:distill_k10:disagreement_half"
    with (root/"17-partial/per_query.csv").open(encoding="utf8") as f:
        rows=[(float(r[field]),r["qid"]) for r in csv.DictReader(f) if r["system"]=="distill_k10"]
    assert len({q for v,q in rows})==len(rows)==648
    gains=sorted([(v,q) for v,q in rows if v>1e-12],reverse=True)
    losses=sorted([(v,q) for v,q in rows if v< -1e-12],reverse=True)
    g=sum(v for v,q in gains)
    l=sum(v for v,q in losses)
    fig,a=page(562)
    txt(a,31,39,f"多赢 {len(gains)-len(losses)} 题，为什么平均分反而低了？",31,INK,bold=True)
    txt(a,1085,41,"FiQA2018    /    6,480 个评分对",20,MUTED,"right")
    txt(a,31,85,f"每条竖线代表一题，按 nDCG@10 分差排序。省略 {len(rows)-len(gains)-len(losses)} 条持平查询。",20,MUTED)
    line(a,32,114,1085,114)
    x0,x1=116,1084
    w=(x1-x0)/(len(gains)+len(losses))
    zero,scale=307,218
    for tick in (.6,.3,0,-.3,-.6):
        y=zero-tick*scale
        line(a,x0-8,y,x1,y,"#8197a9" if not tick else LIGHT,1.5 if not tick else 1)
        txt(a,78,y,f"{tick:+.1f}" if tick else "0",18,MUTED,"right")
    for i,(value,qid) in enumerate(gains+losses):
        x=x0+i*w+w/2
        a.add_patch(Rectangle((x-w*.42,zero),w*.84,-value*scale,fc=TEAL if value>0 else RED,ec="none",zorder=4))
    txt(a,200,153,"每题读十篇更好",20,TEAL,bold=True)
    txt(a,200,204,f"{len(gains)} 题   ·   平均 +{g/len(gains):.4f}",22,TEAL,bold=True)
    txt(a,880,355,"按分歧选整题更好",20,RED,"right",True)
    txt(a,880,408,f"{len(losses)} 题   ·   平均 {l/len(losses):.4f}",22,RED,"right",True)
    txt(a,117,413,f"净差   ({g:.4f} − {abs(l):.4f}) / {len(rows)}  =  {(g+l)/len(rows):.5f}",21,INK,bold=True)
    line(a,32,468,1085,468)
    txt(a,31,508,"单题最大增益",18,MUTED)
    txt(a,175,508,f"#{gains[0][1]}    {gains[0][0]:+.4f}",23,TEAL,bold=True)
    txt(a,596,508,"单题最大损失",18,MUTED)
    txt(a,740,508,f"#{losses[-1][1]}  /  #{losses[-2][1]}    {losses[-1][0]:.4f}",23,RED,bold=True)
    return fig


if __name__=="__main__":
    from matplotlib.backends.backend_pdf import PdfPages
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports",type=Path,default=Path("reports"))
    parser.add_argument("--out",type=Path,default=Path("docs"))
    parser.add_argument("--proof",type=Path)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    if args.proof:
        args.proof.mkdir(exist_ok=True,parents=True)
        book=PdfPages(args.proof/"rank-results.pdf",metadata={"CreationDate":None,"Title":"Rank1 / FiQA2018"})
    for label,draw in [("rank-flow",flow),("rank-gains",gains),("rank-budget",budgets),("rank-swings",swings)]:
        fig=draw(args.reports)
        fig.savefig(args.out/(label+".png"),dpi=360)
        if args.proof:
            fig.savefig(args.proof/(label+".tif"),dpi=600,pil_kwargs={"compression":"tiff_lzw"})
            fig.savefig(args.proof/(label+".svg"),metadata={"Date":None})
            book.savefig(fig)
        plt.close(fig)
    if args.proof:
        book.close()
