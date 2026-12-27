"""Generate the offline figure from the measured summary."""
import csv
from pathlib import Path

out = Path(__file__).resolve().parent
with (out/"summary.csv").open(encoding="utf-8") as f:
    results = {r["model"]:r for r in csv.DictReader(f)}
svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="650" viewBox="0 0 1280 650">',
       '<rect width="1280" height="650" fill="#f5f8fc"/>',
       '<g font-family="Microsoft YaHei, sans-serif">']


def text(x,y,s,size=18,color="#193552",anchor="start"):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}">{s}</text>')


text(42,56,"推荐效果  /  准确性、多样性与新颖性",33)
text(42,99,"五次划分的平均值    ·    320 名用户    ·    每人推荐 10 条    ·    每列从零开始，刻度不同",18)
text(1230,55,"DAY 12",20,"#00776e","end")
svg.append('<rect x="36" y="135" width="1208" height="400" rx="16" fill="white"/>')
cols = [("p10","P@10",0.25),("categories","每份列表的类别数",5),
        ("ild","异类帖子对占比",1),("novelty_bits","新颖性（比特）",2.5)]
for j,(key,title,scale) in enumerate(cols):
    x = 228+j*253
    text(x,184,title,19)
    for i,(name,caption) in enumerate([("ItemKNN","ItemKNN"),("Rerank","ItemKNN 重排"),
            ("MF","MF"),("SocialMF","SocialMF"),("Popularity","全站热门")]):
        y = 237+i*62
        value = float(results[name][key])
        color = ["#3361b4","#007c71","#76889c","#76889c","#76889c"][i]
        if j==0:
            text(55,y+6,caption,19)
        for width,c in [(160,"#ebeff5"),(160*value/scale,color)]:
            svg.append(f'<rect x="{x}" y="{y-9}" width="{width:.2f}" height="18" rx="4" fill="{c}"/>')
        label = f"{value:.2%}" if j in (0,2) else f"{value:.3f}"
        text(x+232,y+6,label,17,"#193552","end")
a,b = results["ItemKNN"],results["Rerank"]
diff = lambda k: float(b[k])-float(a[k])
text(44,594,f'重排后每份列表平均多 {diff("categories"):.2f} 类，异类帖子对占比提高 {100*diff("ild"):.2f} 个百分点，P@10 下降 {-100*diff("p10"):.2f} 个百分点。',21,"#006958")
(out/"comparison.svg").write_text("\n".join(svg+["</g></svg>"]),encoding="utf-8")
print("Saved comparison.svg")
