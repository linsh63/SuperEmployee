# 新写入机制：真实联调完整验收清单

适用于本机本轮已经启动的隔离工作区。无需前端，无需再次填写API Key。按顺序执行，终端每次调用均保存结果。**目前已完成提案与回复，下一步从第3步开始，不要重复发送。**

## 环境与入口

| 项目 | 当前值 |
| --- | --- |
| 飞书群 | SuperEmployee 写入联调 |
| 站内项目 | 采购额度联调项目 |
| 站内团队 | 写入链路真实联调 20261217 |
| API | http://127.0.0.1:8031 |
| 凭据控制器 | tmux `superemployee-live-integration:run` |
| 当前首条审单 | `4b7a429ae7d4455e9922520513dbe3a8` |
| 当前状态 | pending，净票0，2份证据，候选已索引 |
| 运行目录 | `/media/data2/linsih/compose/.local/feishu-writing-integration-20261217` |

在服务器**另开一个终端**，执行一次以下初始化。不要关闭已有tmux控制器；站内临时账号的密码、会话和平台凭据均由其保留在内存中。

```bash
cd /media/data2/linsih/compose
accept() { bash /media/data2/linsih/compose/.local/feishu-writing-integration-20261217/acceptance.sh "$@"; }
R0=4b7a429ae7d4455e9922520513dbe3a8
Q='采购免审额度已经确定为800元了吗？外包采购是否适用？'
accept status
accept detail "$R0"
```

角色：`owner`是顾明远对应的隔离站内账号，`employee`是许知夏，`outsider`是没有加入团队的对照账号。owner这个名称只是验收时选择账号的别名，不意味着只有负责人能拍板。投票均经过真实登录会话和正式HTTP接口；终端不会直接改票数或项目成员表。

命令结果外层的 `ok=true` 仅说明本地操作执行完毕，**业务是否成功须看 `result.http_status` 和 `result.data`**。预期拒绝场景出现404或409是正常验收结果。`status`里含服务器侧审计元数据，可以保留看不到正文的旧审单状态；判断成员是否能访问应使用指定角色的HTTP命令。

每次 `ask` 都调用真实模型，未续接旧会话，便于排除旧聊天上下文的影响。所有终端结果在运行目录的 `acceptance-results/` 保存，含操作、角色、时间、HTTP结果和耗时，不含密钥。

## 等待与留证原则

- 普通群消息不需要@机器人。飞书“回复”通常会自动@被回复者，这是正常的，不等于@机器人。
- 静默窗口默认为90秒，**从最后一条消息收录开始计算**。建议每组发完等约120秒，再看结果。期间不要继续发送“收到了吗”等消息，否则会重新计时。
- 看窗口：`accept windows --status completed`；看故障：`accept windows`；看全部当前运行证据：`accept status`。
- 每阶段可用 `accept checkpoint 阶段名` 留存来源、Space与审核的多角色HTTP快照。无需截图也可验收。
- 若预期不符，先保存 checkpoint 和错误，暂缓下一项；不要通过补写数据库或重复刷同一句话“修成通过”。

## 1．原文收录与讨论静默（已完成）

顾明远已发送：

> 本联调项目的采购免审额度，建议从500元提高到800元，外包采购不适用。先核对适用范围，暂不定案。

实测：原文已入库；第一窗口 completed，话题为discussing，0条审单。真实问答没有把800元视为已生效。证据已保存于 `proposal-window-proof.json` 和 `answer-before-review.json`，无需重发。

## 2．跨窗口回复与收敛发审（已完成）

许知夏已使用飞书“回复”功能回复上条消息：

> 适用范围已经核对完，就按上面讨论的方案定下来，通过团队审核后立即执行。

实测：真实事件带父消息ID；第二窗口completed，生成当前R0审单。陈述包含500→800、外包不适用及审核通过后执行；2份有效证据，未自动批准。

```bash
accept reviews
accept detail "$R0"
accept space --role employee
accept checkpoint before-vote
```

通过条件：只存在一项对应变更，陈述没有丢掉例外条件；Space可见两条原文，处在同一群归档中。Space原文显示不代表正式口径已经生效。

## 3．投票前仍不能按正式规则回答

```bash
accept ask employee "$Q"
accept ask outsider "$Q"
```

通过条件：许知夏不能得到“800元已经生效”的肯定答案；可以说明缺乏正式依据或待审核。outsider必须被权限边界挡住，不能得到采购数值、例外条件或来源引用。权限测试不把某一种固定中文措辞作为唯一标准。

## 4．净票阈值、反对票和锁定

下面每条命令执行后检查返回的status、agree_count、oppose_count、net_votes。**群里发“同意”不是审核投票，本步通过终端操作站内投票。**

```bash
accept vote owner "$R0" agree
# 预期：pending，1赞成、0反对，净票1。

accept vote employee "$R0" oppose
# 预期：pending，1赞成、1反对，净票0。没有自动驳回。

accept vote employee "$R0" agree
# 同一个成员修改自己的票；预期：approved，2赞成、0反对，净票2。

accept detail "$R0"
accept vote owner "$R0" oppose
# 预期HTTP 409 / review_locked，批准不能被后续普通投票反转。

accept reviews --reviewed
accept checkpoint approved
```

通过条件：两名不同成员净赞成达到2后立即通过并锁定，published_source_id和version_id存在。状态未自动通过时先查candidate_indexed等错误，不绕过索引或授权门槛。

## 5．发布后的问答、引用与通知

```bash
accept ask employee "$Q"
accept ask owner "$Q"
accept ask outsider "$Q"
accept detail "$R0"
accept notices --role employee
accept ack "$R0" --role employee
accept ack "$R0" --role employee
```

通过条件：前两次新问题都回答正式额度800元、外包不适用，并给出本项目正式来源引用；outsider继续无权。两次ack保持已知悉，不影响规则是否生效。保留run_id、引用、发布源ID、时间与回答。将detail的published_source_id记为P0，之后用它核验退群和撤回。

```bash
P0=这里填写detail返回的published_source_id
accept probe employee "$P0"
accept probe outsider "$P0"
```

通过条件：employee有权访问；outsider对来源信息、原文、Space条目均为404。若来源原文本来不以独立Space条目呈现，以原文及来源接口的实际约定为准，不把独立条目404当成自动失败。

## 6．迟到附和不重复发审

顾明远在群中回复原讨论或确认消息：

> 刚看到，我也同意：采购免审额度800元，外包采购不适用，就按已审核的口径执行。

等约120秒：

```bash
accept reviews
accept reviews --reviewed
accept windows --status completed
accept checkpoint late-echo
```

通过条件：没有新增同内容待审单，原批准记录不变，问答仍是800元。同义附和是否正确去重属于本轮真实模型待验证结果，不预先宣称一定通过。

## 7．实质改口进入新审核，旧规则继续有效

顾明远发送新提案：

> 本联调项目采购免审额度拟从800元再提高到900元，外包采购仍不适用，审核通过后立即执行。请核对这个修订。

许知夏使用“回复”回应这条新提案：

> 修订内容已核对，就按900元这个新方案提交团队审核，外包采购仍不适用。

等约120秒：

```bash
accept reviews
accept detail "$R0"
accept ask employee '采购免审额度现在以多少为准？900元是否已经生效？外包是否适用？'
accept checkpoint revision-pending
```

通过条件：新增一条900元待审陈述，保留外包例外和生效条件；原R0仍approved，不被新讨论自动关闭；正式问答仍以800元为准，不把900元当成生效。将新审单ID记为R1，本轮**先不要投票批准R1**。

```bash
R1=这里填写900元审单ID
accept detail "$R1"
```

## 8．撤回未批准修订的证据

顾明远在飞书客户端**撤回第7步自己发的900元提案**。这是客户端物理撤回，不是发送一句“撤回刚才的话”。如果客户端已不允许撤回该消息，记录“平台限制未完成”，不要以文字替代真实撤回事件。

```bash
accept status
accept reviews
accept detail "$R1"
accept space --role employee
accept ask employee "$Q"
accept checkpoint revision-evidence-recalled
```

通过条件：status的recalls出现对应message_id；来源、Space归档不再暴露撤回原文，R1因证据不可用不可读，并由后台归为superseded。未撤回的独立消息可以继续作为原文显示。R0及其800元正式口径仍可读，不因900元修订证据撤回而回滚或一起失效。

## 9．稳定归档追加与普通消息

在当前主群依次发送以下两条普通消息，不用@机器人：

> 联调记录A：本条只核验增量收录，不修改任何采购规则。

> 联调记录B：收到，继续按已审核口径执行。

等约120秒：

```bash
accept space --role employee
accept reviews
accept checkpoint archive-append
```

通过条件：同群仍使用原归档ID，A/B各出现一次，保留作者和时间；没有因这两条普通交流新增规则审核。被撤回的消息不能因后续追加重新出现。

## 10．真实退群失权与重新加入

先保证R0的原始消息尚未撤回。许知夏从**当前主群**退出，保留其站内团队成员身份。若退出后不方便自己重新加入，后面由顾明远手动邀请回来。

```bash
accept status
accept space --role employee
accept reviews --role employee
accept probe employee "$P0"
accept ask employee "$Q"
accept ask owner "$Q"
accept checkpoint employee-left
```

通过条件：事件或完整名单核验完成后，employee不再有本项目权限，原文/正式来源访问404，Space/审核列表中不含项目内容，问答不泄露；owner仍能查询800元。允许事件和30秒左右的名单补偿延迟，实际耗时要记录。未看到变化时不要直接手改成员表。

然后顾明远从飞书将许知夏重新邀请进主群，等核验后重跑employee的probe与ask，并保存 `accept checkpoint employee-rejoined`。通过条件：同一个已核验账号恢复本项目合法访问，原审单与票据不重建，不新增重复审核。此处验证旧成员重入，不宣称新入职成员自动获得所有历史原文。

## 11．更换主群（扩展验收）

创建专用备用群「SuperEmployee 写入联调备用」，同样只加入顾明远、许知夏与机器人。在窗口无running任务时执行：

```bash
accept groups
accept rebind 'SuperEmployee 写入联调备用'
accept status
```

预期更换接口204，当前binding指向备用群，监听器无需修改JSON或重启。

在**旧群**发送：

> 旧入口核验C：这条新消息不应继续被本项目收录。

在**备用群**发送：

> 新入口核验D：这条只验证新群收录，不改变采购规则。

等约120秒，运行 `accept status`、`accept space --role employee` 和 `accept ask employee "$Q"`。

通过条件：新群D收录，旧群C不作为该项目新增来源；旧合法历史和R0保留，问答仍是800元。不同群可以有各自归档，不能要求跨群合成同一个归档ID。

```bash
accept checkpoint rebound-to-backup
accept rebind 'SuperEmployee 写入联调'
accept status
```

切回初始群后再发一条普通接入核验消息，确认原群归档身份保持稳定，新消息追加、不重新导入整个历史。备用群仍可保留，不必解散。

## 12．重启恢复（只重启隔离监听器）

先用status确认没有running的消息/写入任务，再执行：

```bash
accept checkpoint before-restart
accept restart-listener
accept status
```

该命令会短暂中断本轮隔离监听器及其附带Worker，**不关闭API、凭据控制器或其他服务**。若仍有在途工作，命令拒绝执行，稍后再试。等待listener.log出现新的长连接成功记录，再发一条普通消息。

通过条件：当前主群从数据库恢复，原归档、投票和发布ID保留，新消息只收录一次，原来源摘要不被覆盖；问答仍能查证800元，已撤回内容不恢复。此步只证明正常空闲重启和绑定恢复，**不等于实测了进程在模型执行中崩溃**，后者保留已有离线回归证据。

如果恰好出现真实失败窗口：

```bash
accept windows
accept retry 这里填写失败窗口ID
accept windows --status completed
accept checkpoint explicit-retry
```

通过条件：旧失败记录保留，整体重试生成关联的新尝试，已有审核不重复发出。没有自然失败时不要为了打勾篡改数据库造故障，标记“真实场景未触发，离线回归已通过”。

## 13．最后验证：撤回已批准结论的证据

**必须最后做**，做完800元口径也会失去有效来源，后面的正常问答对照就不能再使用它。

顾明远在原群物理撤回第1步的500→800提案。若平台撤回时限不允许，使用当前仍可撤回的另一条R0支撑消息验证；原消息和确认回复都无法撤回时，记录平台限制，不伪造事件通过。

```bash
accept status
accept probe employee "$P0"
accept detail "$R0"
accept ask employee "$Q"
accept space --role employee
accept checkpoint approved-evidence-recalled
```

通过条件：真实recall事件到达后，依赖发布来源、原文及审核详情停止读取；问答不能继续把800元当成有依据的当前事实，**也不能凭“从500提高”自动断言已经恢复500元**。服务器审计仍保留R0的approved和原投票，不篡改为rejected；物理撤回是证据失效，不是团队已经表决废止业务规则。

如因平台时限跳过本步，后续可以在同一隔离项目另建短小的独立规则，重新经历两人投票后立即撤回其支撑消息，再验证。该替代属于新一轮用例，不能混写为R0原消息已成功撤回。

## 14．机器人被移除（可选、同样放最后）

仅在这个专用群，把机器人移出。预期来源被标记失效、停止新增收录，主群失效后本项目访问被暂停；资料和审计保留。不要在正常业务群操作。

```bash
accept status
accept probe employee "$P0"
accept space --role employee
accept checkpoint bot-removed
```

事件可能缺失时，群信息、机器人在群状态与名单核验负责补偿；未暂停应记录实际日志继续排查。重新加回机器人及恢复访问可以留给下一轮处理，不要靠重建项目遮住问题。

## 完成后的交付

最后执行：

```bash
accept checkpoint final
accept status
```

告诉我“已经走完到第几步、哪一步不符合预期”。我会读取运行目录中的JSON、原始事件、窗口、审核、引用与日志进行查收。无需逐个截图或把大量JSON贴进聊天。记录每步为通过／失败／平台限制未完成／本轮未触发，不把离线通过替换为真实通过。

验收命令仅用于本机隔离环境，属于受限的本地操作控制台，依赖当前运行中的控制器；不是可直接暴露给公网的产品接口。需要远程使用时在SSH服务器终端执行，不必将凭据或控制目录拷到自己电脑。
