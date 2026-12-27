"""Capture the actual Qt search window as a silent subtitled screencast."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from search_demo import Search, face, setup_fonts

FPS = 24
SECONDS = 64
CAPTIONS = [
    (0,"先搜 IPO，看看哪篇回答能帮到这位海外投资者。"),
    (5,"数据集标注的回答排第 14，翻完前十条也找不到。"),
    (10,"给初排和 Qwen 各一票，这篇回答升到了第 6。"),
    (15,"换成学出来的权重，同样 20 篇里，它排到了第一。"),
    (20,"换个问题。没有新消息，低价股为什么还会大涨大跌？"),
    (25,"这次等权融合已经排对了，学习排序反而把它放到了第三。"),
    (30,"点开第一名。标注回答和它相比，主要输在 BGE 的名次。"),
    (35,"再看第二名。前三项都占优，拉开差距的是分类器。"),
    (40,"如果每个问题都用 Qwen，就要给 12,960 对输入打分。"),
    (45,"只处理一半问题，按预测收益来选，得分从 0.42085 降到 0.41097。"),
    (49,"同样的预算，随机选约为 0.40285，按检索分歧选还略高于预测法。"),
    (53,"再测实际耗时。把长度接近的输入放进同一批，减少补齐。"),
    (58,"打分中位耗时从 14.12 秒降到 7.05 秒。48 个问题里，3 个换了第一名。"),
]

# Mouse clicks and text entry are dispatched through the same handlers as user input.
EVENTS = [(0.8,"field"),(1.2,"+I"),(1.43,"+P"),(1.62,"+O"),(2.65,"opt6800"),
          (5.4,"locate"),(10.5,"mode1"),(11.8,"locate"),(15.35,"mode2"),
          (20.2,"switch"),(20.92,"+低"),(21.18,"+价"),(21.42,"+股"),(22.55,"opt4968"),
          (24.5,"mode1"),(27.2,"mode2"),(30.4,"doc0"),(35.25,"doc1"),
          (40.12,"tab1"),(40.91,"budget4"),(45.14,"budget2"),(53.12,"tab2")]


def capture(out=None, preview=None):
    app = QApplication.instance() or QApplication(sys.argv[:1])
    setup_fonts()
    w = Search()
    w.resize(1920,982)
    w.show()
    app.processEvents()
    if preview:
        preview.mkdir(exist_ok=True, parents=True)
    proc = None
    if out:
        proc = subprocess.Popen(["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pix_fmt","bgra",
                "-s","1920x1080","-r",str(FPS),"-i","pipe:0","-an","-c:v","libx264","-preset",
                "veryfast","-threads","5","-crf","16","-pix_fmt","yuv420p","-movflags","+faststart",str(out)],
                 stdin=subprocess.PIPE)
    def position(action):
        if action=="field":
            return QPoint(446,57)
        rect = w.regions[action][0]
        return QPoint(round((rect.center().x()+min(rect.width()*.29,69))*w.s+w.dx),
                      round((rect.center().y()+min(12,rect.height()*.26))*w.s))

    base = w.grab().toImage()
    pointer = QPoint(245,86)
    remaining = EVENTS.copy()
    last_click = -1
    frame = QImage(1920,1080,QImage.Format.Format_RGB32)
    tip = QPainterPath(QPointF(0,0))
    for x,y in [(1,31),(9,23),(16,37),(22,34),(15,20),(27,20),(0,0)]:
        tip.lineTo(x,y)
    snapshots = {0,2,4,7,13,18,21,23,26,29,33,38,43,47,51,56,61}
    last = None
    try:
        for i in range(SECONDS*FPS):
            time = i/FPS
            while remaining and remaining[0][0] <= time:
                _, key = remaining.pop(0)
                if key.startswith("+"):
                    w.input.insert(key[1:])
                    w.input.textEdited.emit(w.input.text())
                elif key=="field":
                    pointer=position(key)
                    QTest.mouseClick(w.input,Qt.LeftButton,pos=w.input.mapFromParent(pointer))
                else:
                    pointer=position(key)
                    QTest.mouseClick(w,Qt.LeftButton,pos=pointer)
                    last_click=time
                app.processEvents()
                base=w.grab().toImage()
                if key.startswith("opt"):
                    assert w.q==key[3:]
                if key=="locate":
                    assert w.start==[13,5][w.mode]
                if key in ("doc0","doc1"):
                    assert w.selected==w.order[int(key[-1])]
            shot = preview and time in snapshots
            if not shot and not proc:
                continue
            x,y=pointer.x(),pointer.y()
            if remaining and not remaining[0][1].startswith("+"):
                dt=remaining[0][0]-time
                if dt<.58:
                    u=1-dt/.58
                    a=u*u*(3-2*u)
                    pt=position(remaining[0][1])
                    x,y=x+(pt.x()-x)*a,y+(pt.y()-y)*a-11*a*(1-a)*4
            caption = next(s for start,s in reversed(CAPTIONS) if start <= time)
            clicking = time-last_click<0.12
            state=(x,y,clicking,caption,base.cacheKey())
            if last!=state:
                p=QPainter(frame)
                p.drawImage(0,0,base)
                p.fillRect(0,982,1920,98,QColor("#19222b"))
                p.setPen(QColor("white"))
                p.setFont(face(36))
                assert p.fontMetrics().horizontalAdvance(caption)<1850
                p.drawText(0,982,1920,96,Qt.AlignmentFlag.AlignCenter,caption)
                p.setRenderHint(QPainter.Antialiasing)
                p.translate(x,y)
                if clicking:
                    p.scale(.8,.8)
                p.setPen(QPen(QColor("#ffffff"),2.5))
                p.setBrush(QColor("#191c22"))
                p.drawPath(tip)
                p.end()
                last=state
            if shot:
                frame.scaledToWidth(1080,Qt.SmoothTransformation).save(str(preview/f"{int(time):02d}.png"))
            if proc:
                proc.stdin.write(frame.constBits())
        assert (w.q,w.tab,w.budget)==("4968",2,2)
    finally:
        if proc:
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("ffmpeg could not encode the recording")
        w.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--preview",type=Path)
    args=parser.parse_args()
    if not (args.out or args.preview):
        parser.error("Supply --out demo.mp4 or --preview frames")
    capture(args.out,args.preview)
