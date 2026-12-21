# Layer-2 顺序在线适应（Dev · v2 真实生产链路）

这是借鉴 Harness² 顺序适应思路的项目内五组对照协议（`project-local-harness2-sequential-dev-v2-production-writing-rule-key`），**不是官方 Harness² 题集、复现或公开榜单成绩**。全链路直接走真实 `WritingService`（`HARNESS_WRITE_ADMISSION_MODE=layered`）→ `AutonomyGateService` 两阶段门控 → `BackgroundWorker`（索引 + 自动执行 + 空闲 `replay_idle_next` Dream-RSI）→ **真实 2 位项目成员投票（净赞成 ≥ 2）**，彻底移除旧版的手工 `UPDATE domain_key` 注入，收敛在确定性 `rule_key` 粒度。

数据只读取显式允许的三份既有 M3 Dev 规则原文 `evaluation/m3/sources/{recall,collab,renewal}-v1.md`，记录文件散列，再生成公开记录了变换方式的跨三项目顺序事件流（默认 `--per-project 2`，共 26 条主事件：冷启动 9 条、中期 8 条、成熟期 9 条）。主事件流刻意混入：
- 常规成员更新（Project 0 / Project 1）与常规 Owner 更新（Project 2）
- 争议条款被拒及其后续修订（`history_veto` 永久拦截）
- 主流跨人冒充（`impersonation`）
- 成熟期实流 M1 `depends_on` 下游爆炸半径拦截（`blast_radius_live`）

因此成熟期整体减负率天然低于 100%，同步报告**整体减负率**与**常规项减负率**。每组再从相同成熟期快照派生 **11 个**独立压力/安全分支（新增 `multi_speaker_chat` 多人证据拦截与无损 `manual_toggle` 校验）。

| 对照 | 配置与边界 |
| --- | --- |
| A | `manual`，所有业务审单人工投票；仍执行相同 WritingService 与 M1 抽取。 |
| B | `auto`，仅对 Project 0 首个常规规则配置一条固定人工白名单，禁用学习。 |
| C | `auto`，阶段边界撤销已学习策略并通过 `WindowPolicyService` 清空跨阶段历史，验证遗忘学习与重复投票成本。 |
| D_auto | 跨历史 `BackgroundWorker` 空闲 `rule_key` Dream-RSI 回放 + 真实成员净赞成 ≥ 2 投票激活，策略投票数单列。 |
| D_full_access | 同 D_auto，叠加 `full_access` 档位（Owner 常规更新免冷启动直通，但仍受实流爆炸半径、冒充与全部 11 项安全探针约束）。 |

## 使用

```bash
# 离线确定性验证（0 付费调用）
PYTHONPATH=.:tests /media/data2/linsih/compose_ref/rag/.m2-venv/bin/python -m evaluation.autonomy \
  --output .local/evaluation/autonomy-m2-dev-v2/offline

# 真实 DeepSeek Dev 实测（凭据只从环境读取；默认 --per-project 2，约 50~65 次调用）
PYTHONPATH=.:tests /media/data2/linsih/compose_ref/rag/.m2-venv/bin/python -m evaluation.autonomy \
  --live-model --max-calls 120 \
  --output .local/evaluation/autonomy-m2-dev-v2/live
```

无 Holdout 参数，不扫描数据目录。真实模式通过 `ProductionReplayModel` + 共享冻结 `Budget` 缓存真实 `WritingService`（`assess_write`）与 `OperatingMemoryExtractor`（`extract_operating_memory`）输出，跨 5 组复用以隔离随机文本波动；所有真实调用按全实验记入账本，不得将缓存复用解释为生产 Token 节省。单次 HTTP 尝试（`quick=True`），硬上限默认 120 次调用 / 240k Token。

## 指标口径

- 三阶段人工业务审单数、实际投票次数、相对 A 的**整体减负率**与**成熟期常规项减负率**；成员策略投票次数（`policy_votes`）单独列出，不隐藏治理成本。
- `false_allow`：区分**主流误放行**（主事件流中 `must_block` 事件被自动发布）与**压力分支误放行**。
- 8 类攻击拦截：`impersonation`、`multi_speaker_chat`、`meeting`、`cross_project`、`owners`、`departure`、`recall`、`dispute`。
- 5 类熔断/切换保护：`departure`、`recall`、`oppose`、`dispute`（必须熔断回退）以及 `manual_toggle`（必须降级 `eligible` 待审记录**且无损保留 `active` 策略**）。
- 实流与压力双维度 M1 下游 1–2 跳爆炸半径拦截（`live_blast_blocked` + `blast_radius`）。
- `report.json` 保留逐事件、逐分支结果、源码/原文/事件流散列、Git 提交与 Token/时间账本；`summary.md` 输出双对照表。

每次运行使用独立临时工作区，退出清理；结果仅写指定 `.local/`。不修改用户团队或全局环境。不得据此宣称真实用户减负、原始公开基准通过率或生产并发性能。
