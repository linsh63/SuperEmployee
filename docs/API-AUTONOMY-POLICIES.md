# 项目授权策略与离线回放（M2-B）

本阶段只建立策略、离线评估与治理接口。不会自动审核审单、发布知识或改变 Chat 权限；WritingService、审核发布、后台 Worker 和前端保持原状。所有接口沿用登录会话身份。

以上为 M2-B 的交付边界。M2-C 已通过默认关闭的总开关，将策略接入两阶段免审与同事务熔断；运行与异议接口见 [两阶段免审与异议回退](API-AUTONOMY-GATE.md)。

## 接口

| 方法和路径 | 说明 |
| --- | --- |
| `GET /api/v1/projects/{project_id}/autonomy/policies?status=proposed` | 项目成员读取策略，`status` 可选；普通成员看不到 `owners` 策略。返回 `{items: [...]}`，含成员投票汇总（`agree_count / oppose_count / net_votes / required_net_votes / votes / my_vote`）。 |
| `POST /api/v1/projects/{project_id}/autonomy/policies` | 项目 Owner 创建立即生效的显式白名单，返回 201。 |
| `POST /api/v1/projects/{project_id}/autonomy/replay` | 项目 Owner 触发离线反事实回放。返回 `{project_id, items, evaluations}`。 |
| `POST /api/v1/projects/{project_id}/autonomy/policies/{policy_id}/decision` | 项目 Owner 操作策略生命周期（如撤销已生效策略、暂停/恢复、解除冷却）。 |
| `POST /api/v1/projects/{project_id}/autonomy/policies/{policy_id}/votes` | 有权访问该策略分区的项目成员对 `proposed` 策略投票（`agree` / `oppose`，需带幂等 `request_id`）；净赞成 `agree - oppose >= 2` 自动激活（并复验活源），净反对 `oppose - agree >= 2` 自动拒绝并写入回放屏障。 |
| `DELETE /api/v1/projects/{project_id}/autonomy/policies/{policy_id}/votes` | 项目成员撤回自己对 `proposed` 策略的当前投票。 |

非项目成员读写均为 404；非 Owner 调用三个 Owner 写接口（新建白名单 / 手动回放 / 生命周期决策）为 404（包括团队管理员未拥有项目 Owner 身份时）；普通成员调用投票接口访问 `owners` 分区策略为 404。非法状态转移、并发重复建策略、对非 `proposed` 策略投票为 409；无效参数为 422。

手动授权请求示例：

```json
{
  "authorized_user_id": "真实项目成员 ID",
  "visibility": "project",
  "scope_kind": "rule_key",
  "scope_key": "已确定的规则键",
  "scope_label": "采购规则",
  "summary": "显式授权该成员处理本规则范围内的变更",
  "constraints": {
    "positive": {"currency": ["CNY"]},
    "negative": {"outsourced": [true]},
    "thresholds": {"amount": {"min": 0, "max": 800}}
  }
}
```

`scope_kind` 为 `rule_key | domain`，键统一做 Unicode NFKC、大小写和空白归一化。约束是通用结构化属性校验，不从文本匹配业务关键词：`positive` 指定允许值，`negative` 指定拒绝值，`thresholds` 指定数值闭区间；属性缺失也拒绝。禁止未知约束操作符、非有限数值和非对象 JSON。后续线上调用方必须提供经核验的事件属性，不能让模型自行赋予发起人身份。

## 回放规则

请求体为 `{}` 或含以下参数：`visibility`（省略时独立回放 `project` 和 `owners`）、`min_rule_approvals=2`、`min_domain_approvals=3`、`auto_promote_min_approvals=4`、`include_domains=false`。阈值为至少 2 的整数，自动晋升阈值不能低于两个粒度的阈值。**默认仅生成确定性 `rule_key` 粒度候选**（`include_domains=false`），保留 `domain` 结构化路径供显式开启或后续二期演进；显式开启 `include_domains=true` 时领域只读取审单已持久化的 `domain_key`，没有值就不生成领域候选。

回放输入是同团队、项目和可见性分区内，具有可信 `initiator_user_id` 的真实已通过/拒绝审单。逐项沿用 `reviews._read`，另核验全部追加证据与依赖的当前摘要和分区。授权人或有效项目 Owner 必须能读取证据，撤回、改版、失权和机器人失效均通过现有来源权限链关闭。

每个候选对分区内全部有效历史使用同一个 `evaluate_policy_match` 函数重放，再按决策时间做 walk-forward：只能用严格更早的全票通过记录建立阈值，不能用同时间或未来记录训练。通过次数按不同 `source_digest` 去重；拒绝、任何记录过的反对票、复议关系或缺失/异常的人工审核审计均阻止候选。自动审批记录不会成为正例，防止策略自我强化。

| 返回指标 | 含义 |
| --- | --- |
| `replay_total` / `replay_matched` | 分区有效历史总量 / 命中此身份与范围的审单数。 |
| `replay_true_positive` | 不同原始来源摘要、全票赞成且无复议的通过数。 |
| `replay_false_allow` | 命中的拒绝、反对、复议或无可靠人工标签记录数。 |
| `walk_forward_evaluated` / `walk_forward_false_allow` | 前序历史已达阈值后可检验的后序审单数 / 其中误放行数。分母为 0 时不能据此声称具备泛化效果。 |
| `replay_saved_votes` | 全量反事实命中正例的人工赞成票合计，属于理论可节省票数，不是线上已经减少的票数。 |

两种误放行数均为 0、独立正例达到阈值、当前身份有效且同键无未解除冷却锁，才生成 `dream_rsi / proposed`。仅 `full_access + teamMemory=true + 至少四次通过（或更高配置阈值）+ 同分区活跃 M1 职责佐证或当前项目 Owner` 才可生成 `dream_rsi_auto / active`。不会开启 M1 提取或 Chat 记忆环境开关。重复回放复用当前记录；暂停状态不自动恢复，人工白名单不被回放改写。

## 生命周期和活源

请求体为 `{"action": "approve", "reason": "可选说明"}`。

| 操作 | 允许的原状态 | 结果 |
| --- | --- | --- |
| `approve` | proposed | active（重新验证活源） |
| `reject` | proposed | rejected |
| `pause` | active | paused |
| `resume` | paused | active（重新验证活源） |
| `revoke` | proposed / active / paused / 已解除冷却的 tripped | revoked |
| `clear_cooldown` | 冷却尚未解除的 tripped | 保留 tripped，写入解除时间；允许以后重放，解除本身不激活策略。 |

未解除冷却的 `tripped` 不能通过撤销旧记录、手动创建同键白名单或重放绕开；必须先显式解除。部分唯一索引保证相同分区、身份、粒度和键最多一条 proposed/active/paused 记录。每次有效变更与审计、运行 revision 在同一写事务内提交，失败整体回滚。

列表中的 `live` 仅表示当前身份、约束和证据仍可使用，不代替 `status`；后续线上门控还必须要求 `status=active`，检查团队档位，再调用匹配函数。自动学习策略额外核对 M1 职责仍有效。人工白名单不要求历史审单，但不能绕过当前成员/Owner 身份或冷却锁。学习策略保存 `project_policy_evidence` 的审单、来源和摘要；即时读取重新核验全部支撑证据、复议和后续负例，发现失效立即 `live=false`，不等待后台维护。

可信内部批处理入口为 `PolicyService.replay_partition_in_transaction(connection, team_id, project_id, visibility, ...)`（默认同样 `include_domains=False`），由调用方持有写事务；不提供无身份 HTTP 路由。它与手动回放复用同一实现，内部审计的 `actor_id` 可为空。后台 `BackgroundWorker` 已接入空闲增量触发入口 `PolicyService.replay_idle_next()`：在 `HARNESS_BOT_AUTOMATION_ENABLED=1` 且团队处于 `auto` / `full_access` 档位、Worker 空闲时，按 `autonomy_replay_watermarks` 仅对发生过新审核修订的项目分区执行一次确定性 `rule_key` 回放，将达标候选自动写入 `proposed` 供成员投票（当团队切换自动化档位 / `teamMemory` 开关、变更成员职责记忆、变更项目角色或解除冷却锁时，会自动清空对应分区水位以触发单次重放）。在 `include_domains=False`（纯 `rule_key`）阶段，普通成员规则以全员投票（净赞成 ≥ 2）作为主激活路径，保留职责范围匹配防越权检查，不因省略 `domain_key` 而放宽普通成员自动晋升边界。
