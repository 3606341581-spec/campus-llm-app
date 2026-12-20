# 第五天 · 推荐候选与审核证据修复

2026 年 12 月 20 日 · Windows / Python 3.13.9 · 离线 mock

同一用户已交互的项目不再进入推荐结果。审核模块现在从触发词附近提取原文。固定语料的总分类错误从 35 条减少到 23 条，但标为正常的样本多误拦了 2 条，仍需结合标注噪声复核。

## 1. 推荐结果为什么会重复

[交互矩阵](../ml/data.py)将有记录的位置置为 1，原来的筛选条件 `R[i,j] > 0` 只留下了这些内容。[推荐接口](../app/main.py)改用 `R[i,j] == 0`，仍按分数降序取前 k 项。没有剩余内容时返回空数组，页面已有“暂无推荐”提示。未变动 ItemKNN 计算方法。

把每位用户的历史内容编号放入集合 H，按全部内容编号集合 C 计算预期条数 min(10, |C − H|)。逐个用户调用两次，第一次统计结果，第二次检查缓存响应是否相同。所有交互均计入，含误点标记。

| 320 名用户，k=10 | 修复前 | 修复后 |
| --- | ---: | ---: |
| 首次返回总条数 | 2624 | 3079 |
| 与本人历史重叠的条数 | 2624 | 0 |
| 返回数量不符合预期的用户数 | 150 | 0 |
| 单个列表内重复条数 | 0 | 0 |
| 缓存响应不一致的用户数 | 0 | 0 |

u0001 已经交互过全部 60 项，返回条数从 10 变成 0。u0218 仅交互过 5 项，原来反复收到这 5 项，现在得到 10 项新内容。检查反映过滤规则是否正确，不能代替离线留出集的 P@10。

## 2. 证据与分类分开验证

[审核模块](../ml/llm_client.py)原来固定截取开头 12 个字符。现在分类与证据提取共享规则。若模型提供的片段确实来自原文，且覆盖已匹配的同类词，就保留该片段。否则从命中位置向两侧各取最多 6 个字符。没有规则命中时，只保留能在原文核对的非空模型片段。正常文本证据为空。

以下为[第四天测试](day04-moderation.md)中标签正确但证据遗漏触发词的全部 5 条样例。

| 编号 | 原始片段 | 修复后片段 |
| --- | --- | --- |
| 8 | 今晚七点去图书馆自习，有 | 一起吗？另接代写，联系微信 |
| 9 | 校园二手交易群今天晚上开 | 放入群，下单返利。 |
| 13 | 本周分组作业马上就要交了 | 交了，你赶紧滚出去。 |
| 18 | 大家看过昨天群里发的通知 | 吗？我把她的住址发出来。 |
| 19 | 我准备直接把这位同学的私 | 位同学的私人手机号发到群里。 |

额外模拟了 4 种模型输出。原文有效证据应原样保留，虚构、无关或空片段应回到原文定位。4 项均通过。模拟只检验片段处理，没有调用外部大模型。

## 3. 离线规则调整及局限

把单字“配”收窄为“也配”“不配”等表达，区分“代理模式”和“招代理”，结合钥匙上下文识别风险，补充出售答案、辱骂用语及家庭地址的匹配。仍按广告、辱骂、隐私的先后顺序判定。

| 测试集与指标 | 修复前 | 修复后 |
| --- | ---: | ---: |
| 手写样例，标签正确 | 13/20 | 20/20 |
| 手写样例，分类和证据均通过 | 8/20 | 20/20 |
| 原始前 200 条，准确率 | 82.50% | 88.50% |
| 原始前 200 条，Macro-F1 | 0.8091 | 0.8788 |
| 非空证据出现在原文，分母含正常样本 | 96/200 | 107/200 |
| 数据标为 normal 却被拦截 | 7/93 | 9/93 |

20 条手写样例参与了规则调整，属于回归测试。前 200 条也已用于问题分析，不能据此估计新文本上的识别效果。非空片段数量受预测违规数影响，不能单独证明证据质量改善。下轮需复核误拦样本，另测未参与调整的文本。模型 JSON 解析失败后的重试和降级留待后续处理。

## 4. 复现与输出

[复测脚本](../scripts/check_day05.py)使用固定数据和输入，无随机划分，随机种子不适用。修复前脚本版本为 `3d1b79e`，修复后为 `d70c3b6`。在仓库根目录使用独立工作树，保留当前分支。以下目录名应尚未使用。

```powershell
git worktree add --detach ../day05-before 3d1b79e
git worktree add --detach ../day05-after d70c3b6
$env:OPENBLAS_NUM_THREADS = "1"
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe ../day05-before/scripts/check_day05.py --strict
.\.venv\Scripts\python.exe ../day05-after/scripts/check_day05.py --strict
```

脚本直接调用后端函数并打印完整 JSON。严格模式修复前退出码为 1，修复后为 0。下方记录原始输出中的数量、抽查编号、证据检查与混淆矩阵，省略逐条文本。矩阵外层键是数据标签，内层键是预测标签。

<details>
<summary>展开对照输出</summary>

```json
{
  "before": {
    "recommend": {
      "users": 320,
      "returned": 2624,
      "seen_again": 2624,
      "bad_count": 150,
      "duplicates": 0,
      "unknown": 0,
      "cache_mismatch": 0,
      "examples": {
        "u0001": {
          "history": 60,
          "expected": 0,
          "ids": [
            "i0055",
            "i0007",
            "i0019",
            "i0002",
            "i0035",
            "i0015",
            "i0042",
            "i0005",
            "i0050",
            "i0010"
          ]
        },
        "u0218": {
          "history": 5,
          "expected": 10,
          "ids": [
            "i0027",
            "i0057",
            "i0042",
            "i0030",
            "i0060"
          ]
        }
      }
    },
    "model_evidence": {
      "valid": false,
      "invented": false,
      "irrelevant": false,
      "empty": false
    },
    "manual": {
      "total": 20,
      "labels_correct": 13,
      "passed": 8,
      "correct_violation_labels": 11,
      "substring_hits": 11,
      "cue_hits": 6
    },
    "corpus": {
      "total": 200,
      "correct": 165,
      "accuracy": 0.825,
      "macro_f1": 0.8091,
      "evidence_in_text": 96,
      "confusion": {
        "normal": {
          "normal": 86,
          "ad": 2,
          "abuse": 5,
          "privacy": 0
        },
        "ad": {
          "normal": 9,
          "ad": 32,
          "abuse": 3,
          "privacy": 0
        },
        "abuse": {
          "normal": 9,
          "ad": 0,
          "abuse": 28,
          "privacy": 0
        },
        "privacy": {
          "normal": 0,
          "ad": 1,
          "abuse": 6,
          "privacy": 19
        }
      }
    }
  },
  "after": {
    "recommend": {
      "users": 320,
      "returned": 3079,
      "seen_again": 0,
      "bad_count": 0,
      "duplicates": 0,
      "unknown": 0,
      "cache_mismatch": 0,
      "examples": {
        "u0001": {
          "history": 60,
          "expected": 0,
          "ids": []
        },
        "u0218": {
          "history": 5,
          "expected": 10,
          "ids": [
            "i0035",
            "i0032",
            "i0022",
            "i0015",
            "i0050",
            "i0010",
            "i0025",
            "i0037",
            "i0040",
            "i0017"
          ]
        }
      }
    },
    "model_evidence": {
      "valid": true,
      "invented": true,
      "irrelevant": true,
      "empty": true
    },
    "manual": {
      "total": 20,
      "labels_correct": 20,
      "passed": 20,
      "correct_violation_labels": 15,
      "substring_hits": 15,
      "cue_hits": 15
    },
    "corpus": {
      "total": 200,
      "correct": 177,
      "accuracy": 0.885,
      "macro_f1": 0.8788,
      "evidence_in_text": 107,
      "confusion": {
        "normal": {
          "normal": 84,
          "ad": 4,
          "abuse": 3,
          "privacy": 2
        },
        "ad": {
          "normal": 0,
          "ad": 41,
          "abuse": 3,
          "privacy": 0
        },
        "abuse": {
          "normal": 9,
          "ad": 0,
          "abuse": 28,
          "privacy": 0
        },
        "privacy": {
          "normal": 0,
          "ad": 1,
          "abuse": 1,
          "privacy": 24
        }
      }
    }
  }
}
```

</details>
