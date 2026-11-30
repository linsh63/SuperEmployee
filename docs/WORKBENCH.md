# Team Pulse 站内工作台

工作台与 FastAPI 同源，沿用 SQLite、已有授权服务与后台 Worker。前端使用原生 HTML、CSS 和 JavaScript。会话按浏览器标签页保存，在空白标签页分别登录即可演示 Owner 与成员的不同视角。

## 自动验收

使用已安装依赖的 Python 环境和已准备的本地 BGE 缓存。`DEEPSEEK_API_KEY` 与 `DEEPSEEK_MODEL` 从终端环境加载。验收用真实模型，生成一份独立的双项目数据目录和 `collaboration-report.json`。

```bash
cd /media/data2/linsih/compose
pulse_python=/media/data2/linsih/compose_ref/rag/.m2-venv/bin/python
export HARNESS_EMBEDDING_CACHE=/media/data2/linsih/compose_ref/rag/m2-runtime/models
export HARNESS_RERANK_CACHE="$HARNESS_EMBEDDING_CACHE"
"$pulse_python" -B -m evaluation.m5_mixed.collaboration_acceptance
```

验收覆盖两个项目分别建事项、只向 Owner 去重投递待确认事项提醒、会后原话续接、发布前原话与现行规则分别取证、发布权限、回归前后、新规则与旁项目隔离、仅定向成员收到并确认待办。确定性复跑通过 `python -B -m unittest discover -s tests -p test_matters.py -v` 使用测试替身。

## 启动浏览器工作台

用上述 Python 环境和缓存配置，在新的 `.local/workbench-demo` 目录预置两个项目、一条群聊、三个账号和两套生效规则。初始化会提示设置一个演示密码。再开两个终端分别启动 API 和 Worker，两者使用同一目录及相同的模型环境变量。

```bash
# 初始化
"$pulse_python" -B -m evaluation.m5_mixed.collaboration_acceptance \
  --prepare-only --data-dir .local/workbench-demo

# 终端 1
/media/data2/linsih/compose_ref/rag/.m2-venv/bin/python -B -m harness.backend \
  --data-dir .local/workbench-demo serve

# 终端 2
/media/data2/linsih/compose_ref/rag/.m2-venv/bin/python -B -m harness.backend \
  --data-dir .local/workbench-demo worker --qa-index
```

浏览器打开 `http://127.0.0.1:8000/workbench/`。跑在远端服务器时，可先从本机执行 `ssh -L 8000:127.0.0.1:8000 <服务器>`，再打开同一地址。

| 登录邮箱 | 演示角色 |
| --- | --- |
| `owner@pulse.example` | 两个项目的 Owner，可导入混源纪要并发布规则 |
| `member@pulse.example` | 滨海项目成员，可查看定向回答和确认待办 |
| `peer@pulse.example` | 港口项目成员，与另外两人同群，可核对项目与受众隔离 |

## 浏览器走查

1. Owner 导入同时覆盖滨海、港口的周会纪要，勾选两个项目和对应成员。纪要写明滨海工单复核拟由两天改三天，港口拟由五天改六天，两项待确认。
2. Owner 在收件箱打开滨海项目的待确认提醒，查看纪要原话。然后在协同群发一条滨海项目三天的拍板消息。打开滨海事项时间线，确认提议和 Owner 原话挂在同一条事项。港口仍显示待跟进。
3. 滨海成员在群里问拍板结论。由于有港口成员同群，打开站内收件箱读定向回答和出处。发布前再从个人问答核对当前正式规则仍为两天。
4. Owner 从事项时间线发起滨海规则候选，使用既有规则编号 `case-review-window`，保存三天的新正文。显性确认发布，在分组中只选择滨海成员。发布后可刷新查看回归的前后回答。滨海成员从收件箱确认待办。港口成员复核正式规则仍为五天。

群与成员由管理员预置。工作台的分组名单在发布时编辑。外部真实群、早报与个性化通知后续单独联调。
