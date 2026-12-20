# 第 5 天 | 算法修复与回归验证

修复前提交 5801006。Python 3.14.8、NumPy 2.5.5，使用原始 data。before.json 和 after.json 保存相同脚本在修改前后的输出。grid 每行依次为 k、轮廓系数、簇内平方和。

## 代码走查

| 文件 | 怎样发现 | 修复及验证 |
|---|---|---|
| ml/supervised.py | 逻辑回归偏置用平均梯度，权重却用总和。复制全部样本后，首步权重从 0.5 变为 1。 | 用平均交叉熵，权重数据项除以样本数 n，L2 项不变。两次首步权重均为 0.25。 |
| ml/cluster.py | 旧标签全为 0，首轮全分到第 0 簇时直接停止。 | 旧标签初始化为 -1。输入 0、2、10，k=1，中心从 0 改为均值 4，平方和由 104 改为 56。 |
| ml/cluster.py | 计算轮廓系数和平方和时各训练一次。 | 每个 k 复用同一轮结果。测试两个 k 时调用次数由 4 减为 2。 |
| ml/recommend.py | SocialMF 把自己减好友的加权差加到自己身上，增大差异。 | 改为减去该项。在无交互、无 L2 的双用户样例中，起始距离 0.13447012，原更新后 0.13608860，修复后 0.13286132。 |
| ml/recommend.py | 检查 ItemKNN 两列 [1,1] 和 [1,0] 及零列。 | 余弦为 0.70710678，与手算一致。对角线及零列相似度为 0。保留现有实现。 |

## 同一数据划分下的对照

| 指标 | 修复前 | 修复后 |
|---|---:|---:|
| 逻辑回归 Accuracy | 0.8311 | 0.9111 |
| 逻辑回归 Macro-F1 | 0.8235 | 0.8999 |
| 最优 k 与轮廓系数 | 2 / 0.143228 | 2 / 0.143228 |
| SocialMF P@10 | 0.142188 | 0.195000 |
| SocialMF R@10 | 0.469072 | 0.643299 |
| 冷启动 P@10 | 0.0100 | 0.0300 |

分类沿用第 1 天按行切分，种子 7，测试比例 25%，学习率 0.5，L2 为 0.01，400 轮。第 3 天已确认训练和测试正文重叠，分数只用于同条件对照。聚类种子 42，原候选 k 全部大于 1，六组结果保持一致。

推荐按用户留出，切分与初始化种子 42，16 维、40 轮、社交强度 0.6。关闭社交项时，脚本验证得分矩阵与 MF 一致，P@10 为 0.178125，冷启动为 0.02。训练交互少于 3 次的 20 人共 200 个推荐位，修复前命中 2 条，修复后 6 条。此单次结果仍低于第 1 天 ItemKNN 的 0.045。后续需要多种子复核，不能直接推断各次划分都会改善。

## 复跑

在项目根目录使用 PowerShell。默认执行断言并打印当前结果，不写入 reports。

~~~powershell
Set-Location 'D:\人工智能作业\campus-llm-app'
.\.venv\Scripts\python.exe -B experiments/day5/verify.py
~~~

要复现旧版，可用 Git 将旧代码与数据导出到临时文件夹，再用同一脚本执行。--baseline 只跳过针对修复结果的断言，实际版本由当前目录下的 ml 决定。

~~~powershell
$root = (Get-Location).Path
$tmp = New-Item -ItemType Directory (Join-Path $env:TEMP ([guid]::NewGuid().ToString()))
git archive --format=zip --output="$tmp/base.zip" 5801006 ml data
Expand-Archive -LiteralPath "$tmp/base.zip" -DestinationPath "$tmp/base"
Push-Location "$tmp/base"
try { & "$root/.venv/Scripts/python.exe" -B "$root/experiments/day5/verify.py" --baseline } finally { Pop-Location }
~~~

[数据说明书](DATA.md)
