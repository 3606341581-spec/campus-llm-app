"""Draw five-fold mean cross-entropy with only the standard library."""
import csv
import json
from pathlib import Path
from statistics import mean

out = Path(__file__).resolve().parent
cfg = json.loads((out/"summary.json").read_text())["selected"]
with (out/"loss.csv").open() as f:
    rows = [r for r in csv.DictReader(f) if float(r["l2"])==cfg["l2"]]
epochs = sorted({int(r["epochs"]) for r in rows})
rates = sorted({float(r["lr"]) for r in rows})

svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="620" viewBox="0 0 1200 620">',
       '<rect width="1200" height="620" fill="#f7f9fc"/>',
       '<g font-family="Microsoft YaHei, sans-serif">']


def label(x,y,msg,size=17,color="#253753",anchor="start"):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}">{msg}</text>')


def line(x1,y1,x2,y2,color,width=1):
    svg.append(f'<path d="M{x1} {y1} L{x2} {y2}" stroke="{color}" stroke-width="{width}"/>')


label(44,55,"逻辑回归  /  交叉熵随训练轮数的变化",31)
label(45,94,f'按正文分组 · 五折均值 · L2 = {cfg["l2"]} · 竖线标出选定轮数',18)
colors = ["#976000","#4758b0","#007b70"]
for i,lr in enumerate(rates):
    x = 725+i*150
    line(x,87,x+32,87,colors[i],4)
    label(x+42,93,f"lr {lr}",17)
for panel,field in enumerate(["train_ce","valid_ce"]):
    left = 82+panel*580
    label(left,159,["训练集","验证集"][panel],23)
    for j in range(6):
        y = 520-j*66
        line(left,y,left+485,y,"#d6dfea")
        label(left-12,y+6,f"{0.3*j:.1f}",16,anchor="end")
    for e in [0,50,100,200,300,400]:
        x = left+485*e/400
        label(x,548,e,16,anchor="middle")
    v = left+485*cfg["epochs"]/400
    line(v,190,v,520,"#8895aa",2)
    label(left+242,586,"训练轮数",17,anchor="middle")
    for lr,color in zip(rates,colors):
        points = []
        for e in epochs:
            values = [float(r[field]) for r in rows if float(r["lr"])==lr and int(r["epochs"])==e]
            assert len(values)==5 and 0<=mean(values)<=1.5
            points.append(f"{left+485*e/400:.2f},{520-220*mean(values):.2f}")
            if lr==cfg["lr"] and e in (50,150,400):
                print(field,e,round(mean(values),5))
        svg.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="3.5" stroke-linejoin="round"/>')
svg.append("</g></svg>")
(out/"curve.svg").write_text("\n".join(svg),encoding="utf-8")
