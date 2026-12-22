"""Plot recorded updates and five-seed averages without extra dependencies."""
import csv
import json
from pathlib import Path

out = Path(__file__).resolve().parent
summary = json.loads((out/"summary.json").read_text())
best = summary["representative"]


def read(file):
    with (out/file).open() as f:
        return list(csv.DictReader(f))


grid = [r for r in read("grid.csv") if int(r["limit"]) == best["limit"]]
path = [float(r["inertia"]) for r in read("history.csv")
        if int(r["k"])==best["k"] and int(r["seed"])==best["seed"]]
svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="650" viewBox="0 0 1280 650">',
       '<rect width="1280" height="650" fill="#f5f8fc"/>',
       '<g font-family="Microsoft YaHei, sans-serif">']
ink,teal,blue = "#16334a","#00776e","#4162b0"


def text(x,y,value,size=18,color=ink,anchor="start"):
    svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" text-anchor="{anchor}">{value}</text>')


def line(x,y,end,ey,color="#cedae5",width=1):
    svg.append(f'<path d="M{x} {y} L{end} {ey}" stroke="{color}" stroke-width="{width}"/>')


text(46,58,"K-Means  /  分组数量与收敛过程",34)
text(46,98,"320 位用户 · 60 条帖子 · 每位用户的交互向量按 L2 范数归一化",19)
text(1220,55,"DAY 07",20,teal,"end")
for x in [40,650]:
    svg.append(f'<rect x="{x}" y="130" width="590" height="445" rx="14" fill="white"/>')
text(68,178,"平均轮廓系数",24)
text(68,211,f'每个 k 取五次均值，迭代上限 {best["limit"]} 轮',17)
text(678,178,"簇内平方和（SSE）",24)
text(678,211,f'k = {best["k"]}，随机种子 {best["seed"]}，仅绘制实际更新',17)
for i in range(5):
    y = 506-i*63
    line(114,y,605,y)
    line(730,y,1200,y)
    text(104,y+5,f"{i*0.04:.2f}",15,ink,"end")
    text(719,y+5,200+10*i,15,ink,"end")
for i,r in enumerate(grid):
    v = float(r["mean_sil"])
    x = 150+i*70
    y = 506-v*252/0.16
    color = teal if int(r["k"])==best["k"] else "#7189bc"
    svg.append(f'<rect x="{x-22}" y="{y}" width="44" height="{506-y}" fill="{color}" rx="4"/>')
    text(x,y-9,f"{v:.3f}",15,ink,"middle")
    text(x,536,"k="+r["k"],16,ink,"middle")
points = [(740+i*450/(len(path)-1),506-(v-200)*6.3) for i,v in enumerate(path)]
for a,b in zip(points,points[1:]):
    line(*a,*b,blue,3)
for i,(x,y) in enumerate(points):
    svg.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{blue}"/>')
    text(x,y-14,f"{path[i]:.2f}",15,ink,"middle")
    text(x,536,f"{i+1} 轮",16,ink,"middle")
text(46,618,"第 5 轮后分组仍有变化，第 7 轮更新后稳定。迭代上限决定最多算几轮，算法可以提前停止。",19,teal)
(out/"curves.svg").write_text("\n".join(svg+["</g></svg>"]),encoding="utf-8")
print("Saved curves.svg")
