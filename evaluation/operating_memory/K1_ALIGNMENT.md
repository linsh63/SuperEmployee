# K1-2 目录对齐验收

本阶段只验证运行记忆抽取和写入侧的 CanonicalCatalog 对齐，不修改公开基准目录、主 RAG 装配或 VectorIndex。

## 对抗审阅与修复

- 显式实体复用同时验证“曾被提供”和“提交时仍有当前分区的活来源”，无效 ID 不降级为另建实体。
- 明确已到期的 ISO 时间不被丢成永久边；保留既有缺省/损坏可选字段兼容行为。
- 规则 subject 绑定到所选发布版本，防止同 rule_key 的未来 owners 元数据进入当前 project 目录。
- 文档/查询向量失败退回 FTS/别名；异步写回复验当前分区和文档 hash，丢弃过时向量。
- layered 跨片规则目录依赖与状态查询共享预算，拒绝摘要冲突；消费过的目录来源失效按 409 write_context_changed 回滚。
- 评测适配器的确定性输入缓存不因分区临时 ID 重复消耗模拟预算；真模型缓存必须含完整目录，禁止跨目录复用实体 ID。

测试包括互索引两种顺序、切片重建、Space 升版/删除、撤回、租约接管、未来私有版本、多人群窗修订、迟到附和、沉默上下文继承和 64 项血缘上限。离线规模测试在 250 实体 + 60 已发布规则下分别运行抽取目录、layered 与 topic_state_machine；确定性回复仅用于边界测试，不能当作真实语义对齐成绩。

## 可复用检验入口

```bash
python -B -m evaluation.operating_memory.k1_alignment_check --dry-run \
  --output .local/evaluation/k1-2-alignment-dry
python -B -m evaluation.operating_memory.k1_alignment_check --live-model --max-calls 30 \
  --output .local/evaluation/k1-2-alignment-live
```

- dry-run 不构造付费模型；用结构化本地编码夹具、真实 SQLite 与业务服务构造 250 实体、60 已发布规则，验证早期目录可查和 10 个用例计划。
- live 使用真实 DeepSeek 与已配置的本地编码器，执行一次 6 个实体用例和 4 个写侧用例：换词/简称、相似但不同主体、明确 TTL、keep_unchanged，以及两种写入模式的旧规则续链/独立新规则。
- 种子是新合成的艺术中心团队场景，不是官方公开题集；已知种子通过业务服务写入，真实待测提取和分诊不 mock。
- 相同输出目录不允许反复覆盖成绩。所有请求（含失败）在发出前占用逻辑调用预算；用量缺失单列，不能记成免费。
- 实体复用率以同一早期实体 ID 且无重复新实体计；规则聚合以真实结果关联的 review_ids、同 rule_key 且正确 base_version_id 计，不能仅按新 source_id 查审单而漏掉合法追加证据。
- 临时 TTL 校验记录的精确到期时间，并在其后快照确认不可召回。反例按不复用早期实体/规则计，不将关键词相似直接当同一事项。

既有 M1 防回归仍运行原入口：

```bash
python -B -m evaluation.operating_memory --max-calls 60 \
  --output .local/evaluation/k1-2-m1-pilot-<sha>
```

服务器环境使用 `.m2-venv/bin/python` 和既有可选依赖路径。本地 GPU 编码/重排应显式设置设备和模型缓存；凭据仅通过进程环境提供，不提交到 Git。先完整离线回归全绿、提交推送，再执行两项真实模型检验，任何未达到的项目均如实报告，不做逐题 Prompt 调优。

本轮日志与报告集中在 `.local/evaluation/k1-2-audit/`，规模实测摘要位于对应输出目录的 `summary.json` 和同名 `.md`。这些产物均不提交；最终成绩将在运行完成后记录。
