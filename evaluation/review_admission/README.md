# 三态写入分诊评测

分层冻结对照另见 `python -m evaluation.review_admission.layered_check --help`，协议与两轮完整结果见[分层冻结说明](../../docs/experiments/admission-layered-freeze.md)。默认生产仍为稳定基线。新分层评测单列候选诊断，同时保留原60条动作口径；不能拿分层子集成绩替代旧分数。

阶段一已将生产默认恢复为单条 `baseline`。本入口的 `legacy` 与生产基线共用契约，`current`仍代表显式启用的三态实验，不能称作生产默认。历史分数保留；代码变更后需新输出目录。阶段一只做保存回包的离线对照，不启动新的模型评测。

仅确认默认基线时，使用 `python -m evaluation.review_admission.baseline_check --output .local/admission-baseline-live`。该入口固定原60条，只需DeepSeek Key，不调用三态或独立裁判；逐条结果和程序评分保存在新目录。中断后原命令续跑，API失败加 `--retry-failed`。`--prepare-only`只冻结材料，不调用API。

原60条M5 Dev原文及冻结参考保持不变，统一比较固定规则 `keyword`、原单条分诊 `legacy`、新三态分诊 `current`。新方案与生产代码共用提示、校验与有界上下文选择。被测模型看不到标签。

原题没有真实审核登记，不能把Owner事件当成成员投票；数据库状态、去重、投票和权限由集成测试另验。本结果是**分诊组件诊断，不是全链路或公开基准成绩**。参考是模型辅助标注，含3条规范校准例，见[上一轮记录](../../docs/experiments/review-admission-retest.md)。旧66.7%口径不同，不直接对比。

## 本机运行

先打开保留会话的终端：

```bash
tmux new-session -s superemployee-admission-v2
```

在窗口内执行：

```bash
cd /media/data2/linsih/compose
source /media/data10/linsih/clash/terminal-cn2/env.sh >/dev/null 2>&1
/media/data2/linsih/compose_ref/rag/.m2-venv/bin/python -B -m evaluation.review_admission run \
  --output .local/write-admission-v2-dev \
  --reader-url https://api.deepseek.com \
  --reader-model deepseek-flash \
  --judge-url https://api.v3.cm/v1/responses \
  --judge-model gpt-5.6-terra
```

按提示输入DeepSeek和独立裁判Key，不回显、不写文件；也可使用环境变量 `DEEPSEEK_API_KEY`、`JUDGE_API_KEY`。不需要GPU或飞书凭据，不做Hindsight提取或向量重建，也不读写产品工作区。

首次自动冻结数据、代码指纹与配置。最多120次预测、60次候选质量判分，另有每端一次连通检查；无候选时不调用裁判。默认并行2，每端返回Token上限1,200,000，在请求间检查；未返回用量的传输重试可能产生额外费用。达到预算或调用失败会保留失败题，不删除分母。

只准备而不调用API：

```bash
/media/data2/linsih/compose_ref/rag/.m2-venv/bin/python -B -m evaluation.review_admission prepare \
  --output .local/write-admission-v2-dev
```

默认材料在 `.local/unified-writing-20261216/readmission-v1/`，也可用 `--inputs`、`--reference`指定。其他服务器需要另行复制该目录，拉取仓库不会获得这批原始数据。

## 进度和续跑

`tmux attach -t superemployee-admission-v2`重新连接，输出目录的 `status.json`保存进度。

正常中断后重跑原命令，已完成记录自动复用。API失败时增加 `--retry-failed`，原失败保存在 `attempts/`。无效输出保留计分，不反复抽样挑答案。Ctrl+C停止后续派发，等待在途请求保存后退出，不宣称能取消服务商已经开始的计算。

| 文件 | 内容 |
| --- | --- |
| `plan.json`、`experiment.json` | 样本、代码指纹、模型与预算，无Key |
| `legacy/checkpoints/`、`current/checkpoints/` | 逐条动作、候选、缺项、时间和用量 |
| `raw/` | 校验前原回包 |
| `quality/checkpoints/` | 语义支持、条件保留、重复与主张覆盖 |
| `usage/` | 调用与返回用量，未报告用量的失败单独记录 |
| `summary.json`、`report.md` | 全分母混淆矩阵、精确率、召回率、补证分流、候选质量和代价 |

请求或判分仍有失败时退出码为1，状态为 `completed_with_failures`。只有相同数据、实现和配置才能原目录续跑；修改实现或模型后换目录，旧结果保留。
