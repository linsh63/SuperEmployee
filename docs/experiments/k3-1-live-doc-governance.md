# K3-1：活文档治理实现与离线验收

基于 `b25ee02`，分支 `feat/k3-live-doc-governance`。本轮只扩展后端，不改前端、Chat 核心 Prompt、现有评测入口、M1/M2 默认能力或 main。

## 模块

- `harness/governance/schema.py`：草案、不可变版本快照、缺口状态、幂等请求、Worker 租约；旧库增量建表与历史回填。
- `views.py`：当前文档、过时/依赖/TTL 条款、冲突、生命周期与缺口的确定性 ACL 视图。
- `compiler.py`：独立编译 Prompt 与严格 Pydantic 输出契约。
- `live_docs.py`：分事务编译、依据重检、CAS 应用、幂等回滚与自动降级/租约围栏。
- `api.py`：登录鉴权后的 REST 适配；应用入口在现有 create_app 中挂载。
- Space 仅增加快照记录、草案随升版失效、可选 `origin_draft_id`；继续使用原 jobs/sources/space_sources 和索引就绪激活。
- Operating Memory 仅新增生命周期 HTTP 路由，调用现有服务方法。

## 验证

`tests/test_live_doc_governance_k3.py` 使用真实 create_app、TestClient、SQLite、Space 与索引器，注入确定性编译模型和向量夹具。覆盖手动编译/应用/激活/精确回滚、无更新、非法结构/空白/NUL/未知边、模型失败、撤回/修改依据、并发原文、重复草案、幂等并发应用、多项目部分授权、owners 证明闭包、知识缺口隐私、三档自动化、高影响依赖降级、TTL、过期租约/旧 Worker 围栏、设置中途关闭、协同源纳管、旧库迁移、个人草稿私有回滚和实体生命周期权限。

在服务器使用既有 `.m2-venv` 运行。全量测试启动器移除模型凭据并拒绝非本机网络连接；所有临时工作区与日志位于 `/tmp`，不改动 `.local/`、资料目录或虚拟环境。测试没有执行付费 API，也不将 mock 编译结果当作真实模型质量证明。

定向命令：

```bash
cd /media/data2/linsih/compose
PYTHONPATH=.:tests /media/data2/linsih/compose_ref/rag/.m2-venv/bin/python -B \
  -m unittest test_live_doc_governance_k3
```

完整接口及保守边界见 [治理 API](../API-GOVERNANCE.md)。

定向预验收：21 项全绿（46.995 秒），另新增“未过审提议的 TTL 不得编译”为第 22 项，单项通过（2.466 秒）。最终验收以冻结代码的全量模块回归为准。

## 最终结果

- 全量按 unittest discover 枚举的 **88 模块 / 1,125 项**，4 个隔离进程执行，最终 **0 failures / 0 errors / 0 skipped**；墙钟 **462.522 秒**。
- K3 新增 **22/22** 通过，用时 **49.355 秒**；Space、M1、M2、K2、Chat 与既有公开评测适配的离线用例全部覆盖。
- 首轮旧 K1-2 规模用例出现 1 次误报：公开随机 edge UUID 含 `9237`，被全文数字子串断言误认为私有预算。仅修正测试为精确私有实体 ID 与非 ID 内容字段检查，原私密数据和生产权限逻辑不变；对应完整模块重跑 **20/20** 通过。最终计数采用各模块最新结果，不删除首轮失败证据。
- 完整原始模块日志、首轮汇总与最终 `acceptance.json` 位于 `/tmp/k3-final-regression/`；修正前错误日志为 `/tmp/k3-k1-scale-before-assertion-fix.log`，汇总说明为 `/tmp/k3-delivery-report.md`。这些临时产物不提交。
- 冻结实现未变化，提交前只清理新测试文件末尾一行空白；模型付费调用 **0**，未安装或修改依赖，未触碰 Holdout、前端、main 或任何既有评测入口。
