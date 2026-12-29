# 第 14 天　合并前复现记录

Git 命令行未能直接登录私有仓库。本次用本地 Git 克隆建立独立副本，核对 GitHub 版本后，在 main 627e4e4 上试合并 algorithm 14e9d5c，未提交或推送。两个分支合计有 77 次非合并提交，按作者名统计分别为 45 和 32 次。提交数不用于推算贡献比例。

## 从仓库根目录复现

合并后使用包含双方代码的副本。新建环境的目录名可自选。以下命令适用于 Windows PowerShell。

~~~powershell
py -3.14 -m venv .venv14
$p = '.\.venv14\Scripts\python.exe'
& $p -m pip install -r requirements.txt numpy==2.6.0 fastapi==0.170.1 starlette==1.11.2 uvicorn==0.58.0 httpx==0.29.0
& $p -m pip check
$env:LLM_BACKEND = 'mock'
& $p -B -m unittest discover -s tests
& $p -B scripts/check_day05.py --strict
& $p -B scripts/bench_day11.py --verify
& $p -B experiments/day14/verify.py
~~~

本次使用 Python 3.14.8。原项目环境缺少 TestClient 所需的客户端库，单装 requirements.txt 不含该测试依赖。新环境的 httpx 兼容方式可用，有弃用提示。测试中模拟的 HTTP 503 会产生资源清理警告。

## 本次结果

- 31 项离线单元测试通过，pip check 未发现依赖冲突。主页和演示页通过 TestClient 请求均返回 200。未验证在线模型及录屏文件。
- 严格检查覆盖 320 名用户，返回 3079 条推荐。已读重复、数量异常、重复项、未知编号与缓存不一致均为零。
- 6400 组响应的摘要与 docs/day11-performance.md 的记录相符。摘要为 01ac179015983d81cab7ae957ccff5c7950f4f46311db6cd4b3bc3dd5ba14416。
- [复现脚本](verify.py) 在临时目录重跑第 6 至 12 天的八个脚本。原始控制台结果见 [results.txt](results.txt)。检查 14 项关键数值与记录数，耗时随机器负载波动，不要求逐次相等。
- [答辩练习](defense.md) 列出八个问题及可供核验的文件。第 13 天的 PDF 和 PPT 为算法分册。小组提交前需确认总报告、贡献比例、完整答辩页与 3 至 5 分钟演示视频。
