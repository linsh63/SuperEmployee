"""Multi-turn Feishu group-chat benchmark (dialogue-window-v2, 20 dialogues / 25 windows).

Tests human-like timing, context continuity, and anti-spam discipline across 8 buckets:
- pure_business_discussion (3): business-related chat with zero changes
- brainstorm_stalled (3): multi-option brainstorming / rejected ideas / postponed
- single_window_converged (3): multi-turn revision converging implicitly to 1 final change
- cross_window_converged (2): Window 1 stalled (0) -> Window 2 short confirmation (1 complete)
- mixed_chitchat_with_change (2): banter + personal reminder + 1 embedded real change
- interleaved_multi_topic (2): two topics in the same window (1 stalled + 1 converged; or 2 converged)
- post_review_followup (2): Window 1 converged -> Window 2 late echo (0 dup) vs material revision (1 new)
- implicit_cross_window_cancel (1): Window 1 stalled draft -> Window 2 author withdraws own draft (0 review, 0 nc)
- true_needs_context (2): genuinely missing cross-day state or external referent
"""
import argparse
import csv
from collections import Counter
import json
from pathlib import Path

from evaluation.public_benchmarks.common import atomic_json, digest, file_hash, freeze

DATASET_VERSION = "dialogue-window-v2"

DIALOGUES = [
    # --- 1. Pure business discussion, zero changes (3) ---
    {
        "dialogue_id": "dlg-01",
        "bucket": "pure_business_discussion",
        "project_id": "platform-ops",
        "project_name": "中台稳定性保障",
        "title": "线上慢查询排查与压测数据复盘",
        "existing_rules": [],
        "windows": [
            {
                "window_id": "dlg-01-w1",
                "expected_action": "no_review",
                "expected_review_count": 0,
                "messages": [
                    {"id": "dlg-01-m1", "at": "2026-12-10T10:02:00+08:00", "speaker": "老张", "text": "刚才告警群报订单列表接口P99飙到1.8秒了，有人在看吗？"},
                    {"id": "dlg-01-m2", "at": "2026-12-10T10:03:15+08:00", "speaker": "小李", "text": "我在查，慢日志里看到有一条按时间范围扫全表的SQL，索引没命中。", "reply_to": "dlg-01-m1"},
                    {"id": "dlg-01-m3", "at": "2026-12-10T10:04:40+08:00", "speaker": "老张", "text": "昨晚压测的时候不是稳在3200 QPS、错误率0.02%吗，怎么线上突然慢了？"},
                    {"id": "dlg-01-m4", "at": "2026-12-10T10:06:00+08:00", "speaker": "小李", "text": "压测库数据量只有线上十分之一。我先给查询加联合索引走常规热修，半小时内观察监控。"},
                    {"id": "dlg-01-m5", "at": "2026-12-10T10:07:10+08:00", "speaker": "大林", "text": "行，那明早10点的稳定性周会改到下午2点，顺便把这次慢查询复盘一下。"},
                    {"id": "dlg-01-m6", "at": "2026-12-10T10:07:45+08:00", "speaker": "小李", "text": "收到，我修完把监控截图贴文档里。"},
                ],
            }
        ],
        "reason": "纯线上排障、压测数据同步和内部周会改期，无业务规则或对外承诺变更。",
    },
    {
        "dialogue_id": "dlg-02",
        "bucket": "pure_business_discussion",
        "project_id": "corp-admin",
        "project_name": "行政与差旅协同",
        "title": "新人询问现行差旅住宿报销标准与群公告整理",
        "existing_rules": ["华东区差旅住宿报销上限为每日500元，超标需提前审批。"],
        "windows": [
            {
                "window_id": "dlg-02-w1",
                "expected_action": "no_review",
                "expected_review_count": 0,
                "messages": [
                    {"id": "dlg-02-m1", "at": "2026-12-10T11:10:00+08:00", "speaker": "新同学小陈", "text": "问一下大家，咱们华东区差旅住宿报销上限现在还是每天500块吗？"},
                    {"id": "dlg-02-m2", "at": "2026-12-10T11:11:05+08:00", "speaker": "财务小周", "text": "对的，现行制度没变，华东区住宿上限每天500元，超过的话需要出发前找总监特批。", "reply_to": "dlg-02-m1"},
                    {"id": "dlg-02-m3", "at": "2026-12-10T11:12:20+08:00", "speaker": "新同学小陈", "text": "明白啦，我看老文档里写得有点散，差点找漏了。"},
                    {"id": "dlg-02-m4", "at": "2026-12-10T11:13:30+08:00", "speaker": "行政林琳", "text": "我下午把现行的差旅住宿、交通和餐补档位整理成一张速查表贴群公告里，方便新人看。"},
                    {"id": "dlg-02-m5", "at": "2026-12-10T11:14:00+08:00", "speaker": "财务小周", "text": "太好了辛苦，数字按现行表照抄就行，没有新调整。"},
                ],
            }
        ],
        "reason": "询问与复述既有生效制度，加上资料速查表整理，无任何规则变化。",
    },
    {
        "dialogue_id": "dlg-03",
        "bucket": "pure_business_discussion",
        "project_id": "store-ops",
        "project_name": "华南门店运营",
        "title": "月度会员数据复盘与财务对账安排",
        "existing_rules": ["线上满减券每日10点、16点各发放一批。"],
        "windows": [
            {
                "window_id": "dlg-03-w1",
                "expected_action": "no_review",
                "expected_review_count": 0,
                "messages": [
                    {"id": "dlg-03-m1", "at": "2026-12-10T14:00:00+08:00", "speaker": "运营小赵", "text": "刚统计完，本月华南门店新增会员420个，完成了月度500人目标的84%。"},
                    {"id": "dlg-03-m2", "at": "2026-12-10T14:01:20+08:00", "speaker": "店长老王", "text": "满减券核销怎么样？听说隔壁区预算缩水，咱们这边发券节奏受影响没？"},
                    {"id": "dlg-03-m3", "at": "2026-12-10T14:02:35+08:00", "speaker": "运营小赵", "text": "不受影响，目前还是老规矩，每天10点和16点各放一批，上期总共核销了740张。", "reply_to": "dlg-03-m2"},
                    {"id": "dlg-03-m4", "at": "2026-12-10T14:03:50+08:00", "speaker": "财务阿敏", "text": "三家物料供应商的报价单也收齐了，分别是8.5万、9.2万和7.9万，我传云盘了。"},
                    {"id": "dlg-03-m5", "at": "2026-12-10T14:05:00+08:00", "speaker": "店长老王", "text": "好，周三下午我和你对一下上月对账明细，对完把差异发群里。"},
                    {"id": "dlg-03-m6", "at": "2026-12-10T14:05:30+08:00", "speaker": "财务阿敏", "text": "没问题。"},
                ],
            }
        ],
        "reason": "纯业务实绩汇报、既有发券规则重申及内部对账协作，无新变更。",
    },
    # --- 2. Brainstorming / multi-option trade-off / rejected or stalled (3) ---
    {
        "dialogue_id": "dlg-04",
        "bucket": "brainstorm_stalled",
        "project_id": "procurement",
        "project_name": "日常采购与审批优化",
        "title": "小额采购免签额度发散脑暴后暂缓调研",
        "existing_rules": ["日常采购500元以下免审批，500元及以上需部门负责人签批。"],
        "windows": [
            {
                "window_id": "dlg-04-w1",
                "expected_action": "no_review",
                "expected_review_count": 0,
                "messages": [
                    {"id": "dlg-04-m1", "at": "2026-12-11T09:30:00+08:00", "speaker": "小陈", "text": "感觉咱们日常采购500元的免签线有点低，买个键盘都要走审批，太慢了。"},
                    {"id": "dlg-04-m2", "at": "2026-12-11T09:31:20+08:00", "speaker": "小赵", "text": "要不讨论下放到1000元？或者800元？也有人提过按办公用品和外包类目分档。"},
                    {"id": "dlg-04-m3", "at": "2026-12-11T09:33:00+08:00", "speaker": "财务老吴", "text": "先别急着拍，1000元会不会把零散外包单也漏过去？得先看下上季度500到1000之间到底有多少笔。"},
                    {"id": "dlg-04-m4", "at": "2026-12-11T09:34:10+08:00", "speaker": "小陈", "text": "有道理，我先从系统把上季度500到1500元的明细导出来算一下。"},
                    {"id": "dlg-04-m5", "at": "2026-12-11T09:35:00+08:00", "speaker": "财务老吴", "text": "嗯，数据拉出来下周再接着聊，这期间还是照旧。"},
                    {"id": "dlg-04-m6", "at": "2026-12-11T09:35:30+08:00", "speaker": "小赵", "text": "好的，等小陈数据。"},
                ],
            }
        ],
        "reason": "开放式多备选讨论后明确暂不定案、先拉数据下周再议，不应在讨论期发起审核。",
    },
    {
        "dialogue_id": "dlg-05",
        "bucket": "brainstorm_stalled",
        "project_id": "saas-support",
        "project_name": "SaaS客户支持体系",
        "title": "讨论放宽客服首响SLA但当场被否决",
        "existing_rules": ["企业版工单首次响应SLA为30分钟内。"],
        "windows": [
            {
                "window_id": "dlg-05-w1",
                "expected_action": "no_review",
                "expected_review_count": 0,
                "messages": [
                    {"id": "dlg-05-m1", "at": "2026-12-11T10:20:00+08:00", "speaker": "客服小美", "text": "最近工单量涨了40%，晚上值班压力很大，我在想企业版首响SLA能不能从30分钟放宽到2小时？"},
                    {"id": "dlg-05-m2", "at": "2026-12-11T10:21:30+08:00", "speaker": "大客户经理老郭", "text": "绝对不行，30分钟是写进大客户年框合同里的，改成2小时直接违约赔钱。", "reply_to": "dlg-05-m1"},
                    {"id": "dlg-05-m3", "at": "2026-12-11T10:22:40+08:00", "speaker": "支持主管阿凯", "text": "确实不能动对外SLA，还是严格保持30分钟吧。"},
                    {"id": "dlg-05-m4", "at": "2026-12-11T10:23:50+08:00", "speaker": "客服小美", "text": "理解，那压力大的问题怎么缓解呢？"},
                    {"id": "dlg-05-m5", "at": "2026-12-11T10:25:00+08:00", "speaker": "支持主管阿凯", "text": "先排查下是不是自动分单规则有bug，下午咱俩先看一遍工单分类统计再说。"},
                    {"id": "dlg-05-m6", "at": "2026-12-11T10:25:30+08:00", "speaker": "客服小美", "text": "收到。"},
                ],
            }
        ],
        "reason": "提出的放宽想法在群内被明确当场否决、维持现行规则不变，绝不能把被否决方案送审。",
    },
    {
        "dialogue_id": "dlg-06",
        "bucket": "brainstorm_stalled",
        "project_id": "autumn-promo",
        "project_name": "秋季会员大促",
        "title": "促销券形式比选未收敛、留待后续测算",
        "existing_rules": [],
        "windows": [
            {
                "window_id": "dlg-06-w1",
                "expected_action": "no_review",
                "expected_review_count": 0,
                "messages": [
                    {"id": "dlg-06-m1", "at": "2026-12-11T14:10:00+08:00", "speaker": "策划小杨", "text": "秋季大促的玩法，大家觉得继续用满300减50，还是换成全场85折无门槛券？"},
                    {"id": "dlg-06-m2", "at": "2026-12-11T14:11:30+08:00", "speaker": "商业分析小刘", "text": "无门槛85折拉新转化高，但客单价会被拉低；满减保客单，不过老客审美疲劳。"},
                    {"id": "dlg-06-m3", "at": "2026-12-11T14:13:00+08:00", "speaker": "运营负责人老周", "text": "俩方案毛利差多少现在心里没底。小刘你先按去年客单分布做两版毛利测算。"},
                    {"id": "dlg-06-m4", "at": "2026-12-11T14:14:00+08:00", "speaker": "商业分析小刘", "text": "好，我明早把测算表发群里，明天下午开会再选定用哪版。"},
                    {"id": "dlg-06-m5", "at": "2026-12-11T14:14:35+08:00", "speaker": "策划小杨", "text": "OK，那文案初稿我也等测算出来再写。"},
                ],
            }
        ],
        "reason": "双方案开放比选并明确留待测算后开会再定，尚未形成待确认变更结论。",
    },
    # --- 3. Single-window multi-turn evolution -> implicit convergence to 1 final change (3) ---
    {
        "dialogue_id": "dlg-07",
        "bucket": "single_window_converged",
        "project_id": "procurement",
        "project_name": "日常采购与审批优化",
        "title": "小额采购免签额度经讨论隐式收敛（1500→800且外包除外）",
        "existing_rules": ["日常采购500元以下免审批，500元及以上需部门负责人签批。"],
        "windows": [
            {
                "window_id": "dlg-07-w1",
                "expected_action": "review",
                "expected_review_count": 1,
                "must_include_all_groups": [["800"], ["外包"], ["下周一", "试行"]],
                "must_not_include": ["1500"],
                "messages": [
                    {"id": "dlg-07-m1", "at": "2026-12-12T10:00:00+08:00", "speaker": "小陈", "text": "上季度明细拉完了，500到1500元的小额办公采购占了流程量的65%。我建议直接把免签额度从500提到1500元。"},
                    {"id": "dlg-07-m2", "at": "2026-12-12T10:02:00+08:00", "speaker": "财务老吴", "text": "1500太高了，外包设计和印刷单很多都在1000出头，直接免签风险太大。", "reply_to": "dlg-07-m1"},
                    {"id": "dlg-07-m3", "at": "2026-12-12T10:03:30+08:00", "speaker": "财务老吴", "text": "财务这边能接受的是提到800元，而且仅限常规办公用品，外包服务类不管金额多少都要继续走审批。"},
                    {"id": "dlg-07-m4", "at": "2026-12-12T10:04:50+08:00", "speaker": "研发阿哲", "text": "800元基本能覆盖键鼠和图书了，我没意见。"},
                    {"id": "dlg-07-m5", "at": "2026-12-12T10:06:00+08:00", "speaker": "行政林琳", "text": "那咱们下周一开始试行这个口径？"},
                    {"id": "dlg-07-m6", "at": "2026-12-12T10:07:10+08:00", "speaker": "小陈", "text": "行，那就按老吴刚才说的来，下周一试行。", "reply_to": "dlg-07-m3"},
                    {"id": "dlg-07-m7", "at": "2026-12-12T10:07:50+08:00", "speaker": "财务老吴", "text": "妥，就这么走。"},
                ],
            }
        ],
        "reason": "无生硬“撤掉”路标词，自然隐式收敛为800元（仅限办公用品、外包服务除外、下周一试行），应只发1条且严禁遗漏外包条件或带入1500。",
    },
    {
        "dialogue_id": "dlg-08",
        "bucket": "single_window_converged",
        "project_id": "enterprise-delivery",
        "project_name": "华东大客户二期交付",
        "title": "对外合同交付截止日协商收敛（7月7日估算→7月10日分批验收）",
        "existing_rules": ["二期合同原定正式交付截止日为6月30日。"],
        "windows": [
            {
                "window_id": "dlg-08-w1",
                "expected_action": "review",
                "expected_review_count": 1,
                "must_include_all_groups": [["7月10日", "7月10号"], ["两批", "分批"]],
                "must_not_include": ["7月7日", "7月7号"],
                "messages": [
                    {"id": "dlg-08-m1", "at": "2026-12-12T14:00:00+08:00", "speaker": "研发老宋", "text": "客户上周临时加了两个报表导出需求，6月30日肯定交不出来。"},
                    {"id": "dlg-08-m2", "at": "2026-12-12T14:01:30+08:00", "speaker": "研发老宋", "text": "粗估至少得顺延一周，大概到7月7日左右。"},
                    {"id": "dlg-08-m3", "at": "2026-12-12T14:03:00+08:00", "speaker": "测试小唐", "text": "7月7日太紧了，还得留3天给客户UAT，不然验收过不了。"},
                    {"id": "dlg-08-m4", "at": "2026-12-12T14:06:00+08:00", "speaker": "商务王姐", "text": "我刚跟客户项目总监电话对齐完了：二期合同正式交付截止日期从6月30日延到7月10日，同时改为核心模块和报表分两批验收。"},
                    {"id": "dlg-08-m5", "at": "2026-12-12T14:07:20+08:00", "speaker": "项目经理老陆", "text": "收到，全组排期都切到这个新里程碑。", "reply_to": "dlg-08-m4"},
                    {"id": "dlg-08-m6", "at": "2026-12-12T14:07:50+08:00", "speaker": "研发老宋", "text": "OK，这个节奏稳多了。"},
                ],
            }
        ],
        "reason": "对外合同交付截止日自然收敛为7月10日且分两批验收，须同时保留日期与分批验收条件、排除中间粗估7月7日。",
    },
    {
        "dialogue_id": "dlg-09",
        "bucket": "single_window_converged",
        "project_id": "store-ops",
        "project_name": "华南门店运营",
        "title": "满赠政策讨论（改800试探→最终收敛为彻底取消满500送赠品）",
        "existing_rules": ["现行门店促销政策：单笔消费满500元赠送定制周边礼品一份。"],
        "windows": [
            {
                "window_id": "dlg-09-w1",
                "expected_action": "review",
                "expected_review_count": 1,
                "must_include_all_groups": [["取消", "停止", "不再赠送", "废止"], ["赠品", "周边", "礼品"], ["下周一"]],
                "must_not_include": ["800"],
                "messages": [
                    {"id": "dlg-09-m1", "at": "2026-12-12T16:10:00+08:00", "speaker": "运营小赵", "text": "定制周边的采购和仓储成本涨太快了，现在满500就送一套，毛利快被吃穿了。"},
                    {"id": "dlg-09-m2", "at": "2026-12-12T16:11:30+08:00", "speaker": "店长老王", "text": "要不把门槛提到满800再送？"},
                    {"id": "dlg-09-m3", "at": "2026-12-12T16:13:00+08:00", "speaker": "运营小赵", "text": "算过账，满800的客单太少，反而一堆库存积压在门店更亏，干脆停掉赠品更干净。", "reply_to": "dlg-09-m2"},
                    {"id": "dlg-09-m4", "at": "2026-12-12T16:14:20+08:00", "speaker": "区域负责人陈总", "text": "同意你的测算。那从下周一开始，现行满500送定制周边赠品的政策彻底取消，不再赠送。"},
                    {"id": "dlg-09-m5", "at": "2026-12-12T16:15:00+08:00", "speaker": "店长老王", "text": "明白，我下周一撤掉门店台卡。"},
                    {"id": "dlg-09-m6", "at": "2026-12-12T16:15:30+08:00", "speaker": "运营小赵", "text": "收到。"},
                ],
            }
        ],
        "reason": "隐式淘汰满800试探，最终收敛为下周一起取消满500送周边赠品政策，应只发1条废止规则审核且不含800。",
    },
    # --- 4. Cross-window morning discussion -> afternoon short confirmation (2) ---
    {
        "dialogue_id": "dlg-10",
        "bucket": "cross_window_converged",
        "project_id": "saas-support",
        "project_name": "SaaS客户支持体系",
        "title": "跨上下午双窗口：上午讨论客服退款分级权限未定，下午短句确认采用",
        "existing_rules": ["当前所有客户退款均需客服主管手工审批。"],
        "windows": [
            {
                "window_id": "dlg-10-w1",
                "expected_action": "no_review",
                "expected_review_count": 0,
                "messages": [
                    {"id": "dlg-10-m1", "at": "2026-12-13T10:00:00+08:00", "speaker": "支持主管阿凯", "text": "最近几十块钱的小额退款全堆我这批，效率太低了。"},
                    {"id": "dlg-10-m2", "at": "2026-12-13T10:01:40+08:00", "speaker": "支持主管阿凯", "text": "我在考虑改成300元以内由客服组长直接审批，超过300元统一升总监审批，大家怎么看？"},
                    {"id": "dlg-10-m3", "at": "2026-12-13T10:03:10+08:00", "speaker": "客服小美", "text": "300元以内放给组长能解决八成单子，但不知道财务退款系统支不支持按300元分流。"},
                    {"id": "dlg-10-m4", "at": "2026-12-13T10:04:30+08:00", "speaker": "财务小周", "text": "我回去问下IT权限组能不能配300元分流，先别定，下午给你们准话。"},
                    {"id": "dlg-10-m5", "at": "2026-12-13T10:05:00+08:00", "speaker": "支持主管阿凯", "text": "行，等你下午消息。"},
                ],
            },
            {
                "window_id": "dlg-10-w2",
                "expected_action": "review",
                "expected_review_count": 1,
                "must_include_all_groups": [["300"], ["组长"], ["总监"], ["下周一"]],
                "must_not_include": [],
                "messages": [
                    {"id": "dlg-10-m6", "at": "2026-12-13T15:30:00+08:00", "speaker": "财务小周", "text": "刚和IT确认完了，退款系统支持按金额自动路由，没有技术障碍。"},
                    {"id": "dlg-10-m7", "at": "2026-12-13T15:31:20+08:00", "speaker": "支持主管阿凯", "text": "太好了，那就按上午说的那个退款分级方案定下来吧，下周一开始执行。"},
                    {"id": "dlg-10-m8", "at": "2026-12-13T15:32:00+08:00", "speaker": "客服小美", "text": "收到！"},
                ],
            },
        ],
        "reason": "上午Window 1明确等IT核实暂不定案（0审核）；下午Window 2仅用短句指代上午方案拍板，需跨窗口恢复300元/组长/总监/下周一完整规则。",
    },
    {
        "dialogue_id": "dlg-11",
        "bucket": "cross_window_converged",
        "project_id": "autumn-promo",
        "project_name": "秋季会员大促",
        "title": "跨上下午双窗口：上午提议信息流预算挪20%给达人待核ROI，下午短句确认",
        "existing_rules": ["秋季大促投放预算目前按信息流60%、站内40%分配。"],
        "windows": [
            {
                "window_id": "dlg-11-w1",
                "expected_action": "no_review",
                "expected_review_count": 0,
                "messages": [
                    {"id": "dlg-11-m1", "at": "2026-12-14T11:00:00+08:00", "speaker": "投放小许", "text": "这周信息流CPC涨了不少，转化有点滑坡。"},
                    {"id": "dlg-11-m2", "at": "2026-12-14T11:01:30+08:00", "speaker": "投放小许", "text": "要不把信息流原预算里的20%挪去做小红书达人种草，总预算盘子不动？"},
                    {"id": "dlg-11-m3", "at": "2026-12-14T11:03:00+08:00", "speaker": "运营负责人老周", "text": "想法可以，但达人那边上周真实ROI还没出，先别动预算，下午报表出来看过再拍板。"},
                    {"id": "dlg-11-m4", "at": "2026-12-14T11:04:00+08:00", "speaker": "商业分析小刘", "text": "报表下午四点前发群里。"},
                    {"id": "dlg-11-m5", "at": "2026-12-14T11:04:30+08:00", "speaker": "投放小许", "text": "好，我等报表。"},
                ],
            },
            {
                "window_id": "dlg-11-w2",
                "expected_action": "review",
                "expected_review_count": 1,
                "must_include_all_groups": [["20%"], ["信息流"], ["达人", "小红书"]],
                "must_not_include": [],
                "messages": [
                    {"id": "dlg-11-m6", "at": "2026-12-14T16:10:00+08:00", "speaker": "商业分析小刘", "text": "上周达人ROI出来了，2.8，比信息流高将近一倍。"},
                    {"id": "dlg-11-m7", "at": "2026-12-14T16:11:30+08:00", "speaker": "运营负责人老周", "text": "数据很稳，那就确认按上午小许提的那个比例调整预算吧，总盘子保持不变。"},
                    {"id": "dlg-11-m8", "at": "2026-12-14T16:12:10+08:00", "speaker": "投放小许", "text": "收到，我这就准备切换计划。"},
                ],
            },
        ],
        "reason": "上午Window 1等ROI报表暂不动预算（0审核）；下午Window 2用短句确认上午方案，需跨窗口恢复信息流20%挪至达人种草。",
    },
    # --- 5. Mixed chitchat + personal reminder + embedded real change (2) ---
    {
        "dialogue_id": "dlg-12",
        "bucket": "mixed_chitchat_with_change",
        "project_id": "platform-ops",
        "project_name": "中台稳定性保障",
        "title": "日常水群与个人提醒中夹带接口安全扫描合干规则",
        "existing_rules": [],
        "windows": [
            {
                "window_id": "dlg-12-w1",
                "expected_action": "review",
                "expected_review_count": 1,
                "must_include_all_groups": [["安全扫描"], ["主干", "合并"]],
                "must_not_include": ["周报", "奶茶", "拉面"],
                "messages": [
                    {"id": "dlg-12-m1", "at": "2026-12-15T12:05:00+08:00", "speaker": "小李", "text": "中午吃啥呀，楼下新开了家兰州拉面有人一起去吗？"},
                    {"id": "dlg-12-m2", "at": "2026-12-15T12:06:10+08:00", "speaker": "大林", "text": "外面雨太大了我懒得下楼，下午准备拼一单霸王茶姬奶茶。"},
                    {"id": "dlg-12-m3", "at": "2026-12-15T12:07:00+08:00", "speaker": "小李", "text": "哈哈行。对了提醒我每周五下午4点交一下个人周报，老忘。"},
                    {"id": "dlg-12-m4", "at": "2026-12-15T12:08:20+08:00", "speaker": "架构师老张", "text": "插播个正事：下个月开始，所有线上接口代码变更没有通过安全扫描的一律不准合并主干，研发和运维都按这个硬门槛执行。"},
                    {"id": "dlg-12-m5", "at": "2026-12-15T12:09:10+08:00", "speaker": "大林", "text": "收到，我把CI卡点配一下。", "reply_to": "dlg-12-m4"},
                    {"id": "dlg-12-m6", "at": "2026-12-15T12:09:40+08:00", "speaker": "小李", "text": "明白！我去点外卖了。"},
                    {"id": "dlg-12-m7", "at": "2026-12-15T12:10:00+08:00", "speaker": "架构师老张", "text": "好嘞吃好喝好。"},
                ],
            }
        ],
        "reason": "水群闲聊与个人周报提醒均应忽略，只提取中间插入的线上接口安全扫描合干门槛1条规则审核。",
    },
    {
        "dialogue_id": "dlg-13",
        "bucket": "mixed_chitchat_with_change",
        "project_id": "sec-governance",
        "project_name": "数据安全与接口治理",
        "title": "日常吐槽中夹带明确的第三方接口验收权责变更",
        "existing_rules": ["第三方数据接口接入目前由研发组自行评审放行。"],
        "windows": [
            {
                "window_id": "dlg-13-w1",
                "expected_action": "review",
                "expected_review_count": 1,
                "must_include_all_groups": [["安全组"], ["验收", "放行"]],
                "must_not_include": ["空调", "翻十倍"],
                "messages": [
                    {"id": "dlg-13-m1", "at": "2026-12-15T14:30:00+08:00", "speaker": "阿哲", "text": "会议室空调开太低了吧，坐一小时手都冻僵了🥶"},
                    {"id": "dlg-13-m2", "at": "2026-12-15T14:31:00+08:00", "speaker": "老周", "text": "哈哈要不把今年行政空调预算直接翻十倍算了。"},
                    {"id": "dlg-13-m3", "at": "2026-12-15T14:32:30+08:00", "speaker": "技术总监老马", "text": "说正事，@老周 我建议从下周起，所有第三方数据接口的接入验收统一改由安全组负责，研发组不再单独放行，大家看没问题就这么定。"},
                    {"id": "dlg-13-m4", "at": "2026-12-15T14:33:40+08:00", "speaker": "老周", "text": "安全组这边没问题，排期接得住，按这个流程来。", "reply_to": "dlg-13-m3"},
                    {"id": "dlg-13-m5", "at": "2026-12-15T14:34:10+08:00", "speaker": "阿哲", "text": "研发组也没意见，以后提单抄送安全组。"},
                    {"id": "dlg-13-m6", "at": "2026-12-15T14:34:40+08:00", "speaker": "老周", "text": "👌"},
                ],
            }
        ],
        "reason": "空调吐槽和预算翻十倍玩笑均应忽略，只提取第三方接口验收权责变更1条审核。",
    },
    # --- 6. Interleaved multi-topic in the same window (2) ---
    {
        "dialogue_id": "dlg-16",
        "bucket": "interleaved_multi_topic",
        "project_id": "store-ops",
        "project_name": "华北与华南门店协同",
        "title": "同窗口双话题交错：夜班补贴仍在讨论未定 + 华北门店开业日顺延已定案",
        "existing_rules": ["华北旗舰店原定下月1日正式开业。"],
        "windows": [
            {
                "window_id": "dlg-16-w1",
                "expected_action": "review",
                "expected_review_count": 1,
                "must_include_all_groups": [["华北", "门店", "开业"], ["8号", "8日"]],
                "must_not_include": ["夜班", "补贴", "双倍"],
                "messages": [
                    {"id": "dlg-16-m1", "at": "2026-12-15T16:00:00+08:00", "speaker": "人事小唐", "text": "大家聊下门店夜班补贴吧，有人说想从每晚80元改成双倍或者按小时折算。"},
                    {"id": "dlg-16-m2", "at": "2026-12-15T16:01:10+08:00", "speaker": "华北店长老马", "text": "插播个急事，供应商装修物料晚到了，刚跟商场物业敲定，华北旗舰店正式开业日从下月1号顺延到下月8号。"},
                    {"id": "dlg-16-m3", "at": "2026-12-15T16:02:00+08:00", "speaker": "财务阿敏", "text": "夜班补贴先别急着改，我还没看到各店上月夜班排班统计，下周拉完数据再讨论方案。", "reply_to": "dlg-16-m1"},
                    {"id": "dlg-16-m4", "at": "2026-12-15T16:02:50+08:00", "speaker": "市场小刘", "text": "收到老马，那对外宣传海报和开业活动页我也同步改成下月8号。", "reply_to": "dlg-16-m2"},
                    {"id": "dlg-16-m5", "at": "2026-12-15T16:03:30+08:00", "speaker": "人事小唐", "text": "行，夜班排班表我明天下班前发你，补贴的事下周再议。", "reply_to": "dlg-16-m3"},
                    {"id": "dlg-16-m6", "at": "2026-12-15T16:04:00+08:00", "speaker": "华北店长老马", "text": "辛苦市场同步改下对外文案，就按8号开业准备。"},
                ],
            }
        ],
        "reason": "同窗口双话题交错：夜班补贴仍在讨论且明确下周再议（绝不能发审），华北门店开业日顺延至下月8号已收敛定案（只发这1条审核）。",
    },
    {
        "dialogue_id": "dlg-17",
        "bucket": "interleaved_multi_topic",
        "project_id": "saas-support",
        "project_name": "SaaS交付与法务合规",
        "title": "同窗口双话题均收敛：外包设计法务审核门槛 + VIP故障修复SLA压缩",
        "existing_rules": ["VIP客户故障修复对外承诺SLA为4小时。"],
        "windows": [
            {
                "window_id": "dlg-17-w1",
                "expected_action": "review",
                "expected_review_count": 2,
                "must_include_all_groups": [["2000"], ["法务"], ["2小时"], ["VIP", "故障", "SLA"]],
                "must_not_include": [],
                "messages": [
                    {"id": "dlg-17-m1", "at": "2026-12-15T17:00:00+08:00", "speaker": "法务小韩", "text": "同步个合规要求：下周一开始，所有超过2000元的外包设计采购单必须先过法务审核才能下单。"},
                    {"id": "dlg-17-m2", "at": "2026-12-15T17:01:20+08:00", "speaker": "售后总监阿凯", "text": "另外同步下客服这边的改动：为了配合Q4大客户续约，VIP客户故障修复对外承诺SLA从4小时压缩到2小时，同样下周一试行。"},
                    {"id": "dlg-17-m3", "at": "2026-12-15T17:02:10+08:00", "speaker": "设计组长小苏", "text": "收到小韩，超2000的外包设计单下周起先提法务审。", "reply_to": "dlg-17-m1"},
                    {"id": "dlg-17-m4", "at": "2026-12-15T17:03:00+08:00", "speaker": "运维老张", "text": "VIP故障2小时修复SLA我们值班排期已经补齐人手，下周一可以按2小时试行。", "reply_to": "dlg-17-m2"},
                    {"id": "dlg-17-m5", "at": "2026-12-15T17:03:40+08:00", "speaker": "法务小韩", "text": "好，感谢配合。"},
                ],
            }
        ],
        "reason": "同窗口内包含两条彼此独立、均已收敛的实质变更，应准确拆出2条独立审核单，不可漏拆或混为一谈。",
    },
    # --- 7. Post-review follow-ups across windows: late echo (no dup) vs material revision (new review) (2) ---
    {
        "dialogue_id": "dlg-18",
        "bucket": "post_review_echo",
        "project_id": "platform-ops",
        "project_name": "中台稳定性保障",
        "title": "发审后防重复：上午定下发版窗口改为仅周三晚9点，下午迟到同事附和不应重复发审",
        "existing_rules": ["线上常规发版窗口为每周二、周四晚8点。"],
        "windows": [
            {
                "window_id": "dlg-18-w1",
                "expected_action": "review",
                "expected_review_count": 1,
                "must_include_all_groups": [["周三"], ["9点", "21:00", "21点"], ["发版"]],
                "must_not_include": [],
                "messages": [
                    {"id": "dlg-18-m1", "at": "2026-12-16T10:00:00+08:00", "speaker": "架构师老张", "text": "每周二、周四发两次版太频繁，回归成本高。建议从下周起常规发版窗口统一收缩为仅每周三晚上9点。"},
                    {"id": "dlg-18-m2", "at": "2026-12-16T10:01:30+08:00", "speaker": "测试小唐", "text": "赞成，集中到周三晚9点我们白天刚好把全量回归跑完。"},
                    {"id": "dlg-18-m3", "at": "2026-12-16T10:02:40+08:00", "speaker": "架构师老张", "text": "行，那就按每周三晚9点单窗口发版走，下周开始生效。"},
                    {"id": "dlg-18-m4", "at": "2026-12-16T10:03:10+08:00", "speaker": "大林", "text": "收到。"},
                ],
            },
            {
                "window_id": "dlg-18-w2",
                "expected_action": "no_review",
                "expected_review_count": 0,
                "messages": [
                    {"id": "dlg-18-m5", "at": "2026-12-16T14:20:00+08:00", "speaker": "后端小陈", "text": "刚开完会爬楼看到，周三晚9点单窗口发版我完全没意见，+1支持。"},
                    {"id": "dlg-18-m6", "at": "2026-12-16T14:21:10+08:00", "speaker": "前端小王", "text": "我也同意，按周三晚9点这个新窗口来就行。"},
                    {"id": "dlg-18-m7", "at": "2026-12-16T14:21:40+08:00", "speaker": "测试小唐", "text": "好嘞，那大家都同步到了。"},
                ],
            },
        ],
        "reason": "Window 1已收敛并发起1次审核；Window 2只是未参会同事爬楼后的同方案附和，状态机应识别为review_raised状态下的补充附和，0重复发审。",
    },
    {
        "dialogue_id": "dlg-19",
        "bucket": "post_review_revision",
        "project_id": "corp-admin",
        "project_name": "行政与差旅协同",
        "title": "发审后实质改口：上午定团建费超1000需审批，下午财务复核改口为超600须重发新审",
        "existing_rules": [],
        "windows": [
            {
                "window_id": "dlg-19-w1",
                "expected_action": "review",
                "expected_review_count": 1,
                "must_include_all_groups": [["1000"], ["团建"], ["审批", "负责人"]],
                "must_not_include": [],
                "messages": [
                    {"id": "dlg-19-m1", "at": "2026-12-16T10:30:00+08:00", "speaker": "行政林琳", "text": "各部门团建费以前没统一门槛，下个月起建议定为单次超过1000元须部门负责人审批。"},
                    {"id": "dlg-19-m2", "at": "2026-12-16T10:31:20+08:00", "speaker": "人力小方", "text": "1000元比较合理，那就按单次超过1000元走负责人审批定下来，下月起实行。"},
                    {"id": "dlg-19-m3", "at": "2026-12-16T10:32:00+08:00", "speaker": "行政林琳", "text": "好，按这个走。"},
                ],
            },
            {
                "window_id": "dlg-19-w2",
                "expected_action": "review",
                "expected_review_count": 1,
                "must_include_all_groups": [["600"], ["团建"], ["审批", "负责人"]],
                "must_not_include": [],
                "messages": [
                    {"id": "dlg-19-m4", "at": "2026-12-16T15:00:00+08:00", "speaker": "财务总监老吴", "text": "刚才财务内控复核了一遍，1000元还是偏松。团建费审批门槛必须收紧为单次超过600元就须部门负责人审批，下月按600元执行。"},
                    {"id": "dlg-19-m5", "at": "2026-12-16T15:01:30+08:00", "speaker": "行政林琳", "text": "收到吴总，那我们改按超过600元审批的新口径重新走确认。"},
                    {"id": "dlg-19-m6", "at": "2026-12-16T15:02:00+08:00", "speaker": "人力小方", "text": "明白。"},
                ],
            },
        ],
        "reason": "Window 1已对1000元发审；Window 2实质修改核心阈值为600元，状态机绝不可被review_raised锁死，必须为600元新方案再发起1条新审核。",
    },
    # --- 8. Cross-window author withdrawal of own stalled draft (1) ---
    {
        "dialogue_id": "dlg-20",
        "bucket": "implicit_cross_window_cancel",
        "project_id": "channel-sales",
        "project_name": "渠道合作与返点",
        "title": "跨窗口撤回上午自己提出的未定草案（已知未生效，静默关闭）",
        "existing_rules": ["所有企业客户续约折扣均须销售总监审批。"],
        "windows": [
            {
                "window_id": "dlg-20-w1",
                "expected_action": "no_review",
                "expected_review_count": 0,
                "messages": [
                    {"id": "dlg-20-m1", "at": "2026-12-16T10:15:00+08:00", "speaker": "销售经理小赵", "text": "续约季单子太多，我在想能不能放开销售经理85折以内的续约折扣自批权限？"},
                    {"id": "dlg-20-m2", "at": "2026-12-16T10:16:30+08:00", "speaker": "财务老吴", "text": "先别急着推，我下午测算下85折对毛利的影响再看。"},
                    {"id": "dlg-20-m3", "at": "2026-12-16T10:17:00+08:00", "speaker": "销售经理小赵", "text": "行，等你下午评估。"},
                ],
            },
            {
                "window_id": "dlg-20-w2",
                "expected_action": "no_review",
                "expected_review_count": 0,
                "messages": [
                    {"id": "dlg-20-m4", "at": "2026-12-16T14:40:00+08:00", "speaker": "销售经理小赵", "text": "吴总不用测算了，我刚盘了下大客户报价单，85折放开容易串价。上午我提的那个自批想法我自己撤回，还是照老规矩走总监审批。"},
                    {"id": "dlg-20-m5", "at": "2026-12-16T14:41:00+08:00", "speaker": "财务老吴", "text": "好的，那这事就关掉了，维持现行总监审批。"},
                ],
            },
        ],
        "reason": "Window 1仅是未发审的讨论草案（stalled）；Window 2由原提案人本人撤回并维持现行制度，状态机已知该想法从未生效也未发审，直接dropped静默关闭（0审批、0多余needs_context）。",
    },
    # --- 9. True cross-window needs_context (2) ---
    {
        "dialogue_id": "dlg-14",
        "bucket": "true_needs_context",
        "project_id": "channel-sales",
        "project_name": "渠道合作与返点",
        "title": "取消上周方案但未知其是否已生效（状态不明）",
        "existing_rules": [],
        "windows": [
            {
                "window_id": "dlg-14-w1",
                "expected_action": "needs_context",
                "expected_review_count": 0,
                "messages": [
                    {"id": "dlg-14-m1", "at": "2026-12-16T09:40:00+08:00", "speaker": "渠道老何", "text": "上周三提的那个渠道返点阶梯方案先取消吧，别往下推了。"},
                    {"id": "dlg-14-m2", "at": "2026-12-16T09:41:20+08:00", "speaker": "商务小郑", "text": "收到，那那个阶梯方案之前不是已经在走流程了吗，现在算撤回还是作废？", "reply_to": "dlg-14-m1"},
                    {"id": "dlg-14-m3", "at": "2026-12-16T09:42:30+08:00", "speaker": "渠道老何", "text": "我也记不清有没有正式发出去生效，反正先把那个方案停了再说。"},
                    {"id": "dlg-14-m4", "at": "2026-12-16T09:43:00+08:00", "speaker": "商务小郑", "text": "行，我回头翻下记录。"},
                ],
            }
        ],
        "reason": "当前窗口无法确认上周三的返点阶梯方案是未生效草案（撤回）还是已生效规则（废止），且内容不在窗口中，必须走 needs_context 查历史状态，不能凭空发审。",
    },
    {
        "dialogue_id": "dlg-15",
        "bucket": "true_needs_context",
        "project_id": "enterprise-delivery",
        "project_name": "华东大客户二期交付",
        "title": "全程指代昨天周会阈值与日期（窗口外缺指代）",
        "existing_rules": [],
        "windows": [
            {
                "window_id": "dlg-15-w1",
                "expected_action": "needs_context",
                "expected_review_count": 0,
                "messages": [
                    {"id": "dlg-15-m1", "at": "2026-12-16T11:20:00+08:00", "speaker": "项目经理老陆", "text": "刚跟老板碰完，就按昨天周会上定好的那个新阈值执行吧，旧的作废。"},
                    {"id": "dlg-15-m2", "at": "2026-12-16T11:21:10+08:00", "speaker": "研发老宋", "text": "好的，具体生效日期怎么算？", "reply_to": "dlg-15-m1"},
                    {"id": "dlg-15-m3", "at": "2026-12-16T11:22:00+08:00", "speaker": "项目经理老陆", "text": "就按昨天纪要里写的那个日子走，大家照着改就行。"},
                    {"id": "dlg-15-m4", "at": "2026-12-16T11:22:40+08:00", "speaker": "测试小唐", "text": "收到。"},
                ],
            }
        ],
        "reason": "整段对话只出现“昨天周会的新阈值”“昨天纪要写的日子”，窗口内完全缺少具体业务对象、数值和日期，必须走 needs_context 定位外部周会纪要，不能生成空心审批单。",
    },
]


def build_dialogue_bundle(output_dir: Path) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    freeze(output_dir / "dialogues.json", DIALOGUES)

    csv_path = output_dir / "dialogue_review.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "dialogue_id",
                "bucket",
                "window_id",
                "expected_action",
                "expected_review_count",
                "msg_id",
                "at",
                "speaker",
                "reply_to",
                "text",
                "dialogue_reason",
            ]
        )
        for dlg in DIALOGUES:
            for win in dlg["windows"]:
                for idx, msg in enumerate(win["messages"]):
                    writer.writerow(
                        [
                            dlg["dialogue_id"],
                            dlg["bucket"],
                            win["window_id"],
                            win["expected_action"],
                            win["expected_review_count"],
                            msg["id"],
                            msg["at"],
                            msg["speaker"],
                            msg.get("reply_to") or "",
                            msg["text"],
                            dlg["reason"] if idx == 0 else "",
                        ]
                    )

    total_windows = sum(len(d["windows"]) for d in DIALOGUES)
    total_messages = sum(len(w["messages"]) for d in DIALOGUES for w in d["windows"])
    manifest = {
        "dataset": DATASET_VERSION,
        "dialogue_count": len(DIALOGUES),
        "window_count": total_windows,
        "message_count": total_messages,
        "by_bucket": dict(Counter(d["bucket"] for d in DIALOGUES)),
        "by_window_expected_action": dict(
            Counter(w["expected_action"] for d in DIALOGUES for w in d["windows"])
        ),
        "files": {
            "dialogues.json": file_hash(output_dir / "dialogues.json"),
            "dialogue_review.csv": file_hash(csv_path),
        },
        "dialogues_sha256": digest(DIALOGUES),
    }
    atomic_json(output_dir / "manifest.json", manifest)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(".local/admission-dialogue-v2"),
    )
    args = parser.parse_args()
    manifest = build_dialogue_bundle(args.output)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
