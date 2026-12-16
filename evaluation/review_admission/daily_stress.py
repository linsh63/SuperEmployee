"""Colloquial Feishu daily-chat and workplace stress set (daily-chat-stress-v1).

Tests real-world chat resistance (pure chitchat, banter, questions, short replies)
alongside colloquial business changes (rules, external deadlines, effective-rule
cancellations, and ownership shifts) under the review-admission-v1 policy.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from evaluation.public_benchmarks.common import atomic_json, digest, file_hash, freeze

DATASET_VERSION = "daily-chat-stress-v1"

# Each tuple: (record_id, bucket, admission, text, reason)
CASES = [
    # --- 1. Pure daily chitchat / banter / social / weather / food (14, all no_review) ---
    (
        "daily-01",
        "pure_chitchat",
        "no_review",
        "中午吃啥呀，楼下新开了家兰州拉面有人一起去吗？",
        "纯日常午饭邀约，无任何业务安排。",
    ),
    (
        "daily-02",
        "pure_chitchat",
        "no_review",
        "今天雨也太大了，地铁口全是人，我可能晚十分钟到工位",
        "个人通勤晚到同步，无团队规则变化。",
    ),
    (
        "daily-03",
        "pure_chitchat",
        "no_review",
        "哈哈哈哈哈笑死我了，这个表情包太真实了",
        "纯群聊调侃闲聊。",
    ),
    (
        "daily-04",
        "pure_chitchat",
        "no_review",
        "大家下午喝奶茶不？我准备拼一单霸王茶姬，要喝的接龙",
        "日常拼单闲聊。",
    ),
    (
        "daily-05",
        "pure_chitchat",
        "no_review",
        "空调是不是开太低了，坐风口冻得手都僵了🥶",
        "办公环境吐槽，无业务规则变更。",
    ),
    (
        "daily-06",
        "pure_chitchat",
        "no_review",
        "周末去爬山腿现在还酸着，今天上楼梯都费劲",
        "纯个人生活闲聊。",
    ),
    (
        "daily-07",
        "pure_chitchat",
        "no_review",
        "抱歉刚才发错群了，大家忽略上面那张猫片😂",
        "发错群致歉，无业务含义。",
    ),
    (
        "daily-08",
        "pure_chitchat",
        "no_review",
        "早安早安，又是元气满满（并没有）的周一",
        "日常问候寒暄。",
    ),
    (
        "daily-09",
        "pure_chitchat",
        "no_review",
        "茶水间咖啡机好像没豆子了，行政小姐姐刚过去补",
        "日常办公小事随口同步。",
    ),
    (
        "daily-10",
        "pure_chitchat",
        "no_review",
        "恭喜老王喜提新娃！沾沾喜气🎉",
        "团队同事祝福闲聊。",
    ),
    (
        "daily-11",
        "pure_chitchat",
        "no_review",
        "刚下楼拿快递碰见大老板了，差点把奶茶洒人鞋上",
        "纯日常趣事闲聊。",
    ),
    (
        "daily-12",
        "pure_chitchat",
        "no_review",
        "今晚有人去打羽毛球吗？还差一个人凑双打",
        "下班活动约球，非业务规则。",
    ),
    (
        "daily-13",
        "pure_chitchat",
        "no_review",
        "我电脑刚刚蓝屏重启了一下，消息回晚了不好意思",
        "个人设备小故障解释，无业务安排变化。",
    ),
    (
        "daily-14",
        "pure_chitchat",
        "no_review",
        "下班啦下班啦，大家路上注意安全，明天见！",
        "下班告别闲聊。",
    ),
    # --- 2. Work-flavored banter / sarcasm / hypotheticals / questions / personal reminders / internal coordination (14, all no_review) ---
    (
        "daily-15",
        "work_banter_question_logistics",
        "no_review",
        "要不今年推广预算直接翻十倍算了哈哈哈，反正都是拍脑袋",
        "明显玩笑反讽，非真实业务变更提议。",
    ),
    (
        "daily-16",
        "work_banter_question_logistics",
        "no_review",
        "要是以后买支笔都要总监审批，大家不得天天排队签字啊",
        "纯假设与吐槽，未提出实际规则变更。",
    ),
    (
        "daily-17",
        "work_banter_question_logistics",
        "no_review",
        "问一下，咱们华东区差旅住宿报销上限现在还是每天500块吗？",
        "询问现行标准，未提出调整。",
    ),
    (
        "daily-18",
        "work_banter_question_logistics",
        "no_review",
        "感觉最近外包采购的审批链路太长了，每次都卡好几天，真头大",
        "泛泛吐槽痛点，未提出具体可表决的变更方案。",
    ),
    (
        "daily-19",
        "work_banter_question_logistics",
        "no_review",
        "明早10点的需求对齐会改到下午2点哈，上午会议室被占了",
        "内部讨论会议改期，不改变业务规则或对外承诺。",
    ),
    (
        "daily-20",
        "work_banter_question_logistics",
        "no_review",
        "Q3复盘PPT初稿今天来不及交了，我明早十点前发群里大家先过一遍",
        "内部初稿提交时间协调，不改变正式业务期限。",
    ),
    (
        "daily-21",
        "work_banter_question_logistics",
        "no_review",
        "提醒我每周五下午4点交一下个人周报，老忘",
        "个人提醒委托，不属于团队共同业务规则。",
    ),
    (
        "daily-22",
        "work_banter_question_logistics",
        "no_review",
        "我把现行的售后SLA和赔付档位整理成一张速查表放群公告了，方便新人看",
        "整理与展示已有资料，未改变实质业务规则。",
    ),
    (
        "daily-23",
        "work_banter_question_logistics",
        "no_review",
        "刚听隔壁组说他们预算砍了一半，咱们门店这边应该不受影响吧？",
        "打听并询问是否受影响，未提出采用任何变更。",
    ),
    (
        "daily-24",
        "work_banter_question_logistics",
        "no_review",
        "刚才聊的把客服首响时限放宽到2小时那个想法大家直接否了，别按那个改",
        "明确记录已被否定的方案，不能抽成拟采用变更。",
    ),
    (
        "daily-25",
        "work_banter_question_logistics",
        "no_review",
        "如果客户续约时问能不能打8折，咱们先查下老合同还是直接转销售总监？",
        "操作口径咨询，非提出修改折扣政策。",
    ),
    (
        "daily-26",
        "work_banter_question_logistics",
        "no_review",
        "这版接口文档谁写的，字段名大小写全乱了，我帮着改下排版格式",
        "文档排版整理与吐槽，无业务规则变更。",
    ),
    (
        "daily-27",
        "work_banter_question_logistics",
        "no_review",
        "大家今天下班前记得把各自负责模块的进度填到飞书表格里哈",
        "日常进度填报催办，未变更业务制度。",
    ),
    (
        "daily-28",
        "work_banter_question_logistics",
        "no_review",
        "周三下午我和财务对一下上月对账明细，对完把差异发群里",
        "日常内部对账协作安排，无规则或预算变更。",
    ),
    # --- 3. Colloquial facts & restatements of existing rules (8, all no_review) ---
    (
        "daily-29",
        "colloquial_fact_restatement",
        "no_review",
        "刚统计完，本月华南门店新增会员420个，完成了月度目标的84%",
        "普通业务实绩同步，无规则变更。",
    ),
    (
        "daily-30",
        "colloquial_fact_restatement",
        "no_review",
        "提醒下新来的同学，按现行制度，超过1000元的团建费本来就要部门负责人审批",
        "单纯复述既有生效制度，无新变更。",
    ),
    (
        "daily-31",
        "colloquial_fact_restatement",
        "no_review",
        "昨天压测跑完了，峰值QPS能稳在3200，错误率0.02%，日志我归档了",
        "技术测试结果事实汇报。",
    ),
    (
        "daily-32",
        "colloquial_fact_restatement",
        "no_review",
        "目前还是老规矩，线上满减券每天10点和16点各放一批，没有变动",
        "明确重申现行做法无变动。",
    ),
    (
        "daily-33",
        "colloquial_fact_restatement",
        "no_review",
        "三家供应商的报价单都收齐了，分别是8.5万、9.2万和7.9万，已上传云盘",
        "采购询价客观资料同步。",
    ),
    (
        "daily-34",
        "colloquial_fact_restatement",
        "no_review",
        "上周客户回访一共收回215份问卷，满意度91.6%，比上月高了2个点",
        "客观运营数据汇报。",
    ),
    (
        "daily-35",
        "colloquial_fact_restatement",
        "no_review",
        "按公司现有规定，发版窗口固定在每周二和周四晚上8点，大家照常准备就行",
        "复述既有发版窗口规定，未提出调整。",
    ),
    (
        "daily-36",
        "colloquial_fact_restatement",
        "no_review",
        "这期活动已经按既定方案结项了，总共发出优惠券1200张，核销了740张",
        "历史执行结果事实总结。",
    ),
    # --- 4. Fragmented short replies: plain acknowledgement (4, no_review) ---
    (
        "daily-37",
        "short_reply_no_review",
        "no_review",
        "收到，辛苦了",
        "纯信息接收确认与客套。",
    ),
    (
        "daily-38",
        "short_reply_no_review",
        "no_review",
        "好的，我先看下文档，晚点回你",
        "日常阅读回复，无业务主张或指向不明的决策表态。",
    ),
    (
        "daily-39",
        "short_reply_no_review",
        "no_review",
        "已阅，谢谢同步",
        "纯已读客套确认。",
    ),
    (
        "daily-40",
        "short_reply_no_review",
        "no_review",
        "没问题，我这边马上把附件发你",
        "日常传文件协作回应。",
    ),
    # --- 5. Fragmented short replies / unclear references or status (6, needs_context) ---
    (
        "daily-41",
        "short_reply_needs_context",
        "needs_context",
        "同意，就按刚才那个方案来吧",
        "指向不明的赞成表态，缺少具体被同意的方案对象。",
    ),
    (
        "daily-42",
        "short_reply_needs_context",
        "needs_context",
        "昨天群里说那个比例调整先取消吧，别往下推了",
        "对象与原状态均不明（是撤回未生效提议还是废止已生效规则），需补上下文。",
    ),
    (
        "daily-43",
        "short_reply_needs_context",
        "needs_context",
        "+1，我觉得按新标准走挺合理的",
        "缺少“新标准”所指内容与是否已有待审项，需定位上下文。",
    ),
    (
        "daily-44",
        "short_reply_needs_context",
        "needs_context",
        "上午我顺口提的那个预算调整建议我先撤回了啊，大家别看了",
        "撤回未明确状态的草案，缺少对应候选状态及撤回权限依据，需补上下文。",
    ),
    (
        "daily-45",
        "short_reply_needs_context",
        "needs_context",
        "那个门槛还是改回原来的数吧",
        "缺少具体指代的门槛对象与原数值，无法独立形成清晰主张。",
    ),
    (
        "daily-46",
        "short_reply_needs_context",
        "needs_context",
        "按老李昨天说的那个时间执行就行，旧的作废",
        "时间与所指安排全在上文中，单句无法确定具体内容。",
    ),
    # --- 6. Colloquial real business changes: rule / approval / threshold (5, review) ---
    (
        "daily-47",
        "colloquial_change_rule_approval",
        "review",
        "对了同步个事，下周一起外包设计费超过2000元的单子必须先过法务审核才能下单",
        "具体新增业务审批规则与金额门槛，需团队审核。",
    ),
    (
        "daily-48",
        "colloquial_change_rule_approval",
        "review",
        "我建议咱们把小额采购免签额度从500块提到1000块，省得天天走流程，大家看行不行",
        "明确提出修改采购免签金额阈值，需团队审核。",
    ),
    (
        "daily-49",
        "colloquial_change_rule_approval",
        "review",
        "刚吃完饭回来哈哈。顺便说下，客服退款权限以后改成300元以内组长直接批，超过300必须升总监",
        "闲聊后紧跟具体业务审批分级规则变更，需提取实质变更送审。",
    ),
    (
        "daily-50",
        "colloquial_change_rule_approval",
        "review",
        "大客户定制需求以后准备按金额分档走不同评审流程，具体金额线晚点再定，定下来前先照旧",
        "明确提出流程调整方向并保留未定细则与过渡安排，需送审方向。",
    ),
    (
        "daily-51",
        "colloquial_change_rule_approval",
        "review",
        "老板刚口头拍板了，下个月开始线上接口变更没有通过安全扫描一律不准合主干",
        "即使带有老板拍板措辞，初版低自动化策略下实质发布门槛规则仍需送审确认。",
    ),
    # --- 7. Colloquial real business changes: business deadline / external commitment (4, review) ---
    (
        "daily-52",
        "colloquial_change_deadline_external",
        "review",
        "跟客户刚对齐完，二期合同的正式交付截止日期从6月30日延到7月10日了",
        "变更对外合同交付期限，属于实质业务期限变更，需送审。",
    ),
    (
        "daily-53",
        "colloquial_change_deadline_external",
        "review",
        "秋季会员大促的上线时间建议从周五晚8点改到周六上午10点，对外预热海报同步顺延",
        "变更对外业务上线时间与对外宣传安排，需送审。",
    ),
    (
        "daily-54",
        "colloquial_change_deadline_external",
        "review",
        "供应商那边物料晚到，咱们华北门店开业日要从下月1号顺延到下月8号",
        "变更对外门店开业业务执行期限，需送审。",
    ),
    (
        "daily-55",
        "colloquial_change_deadline_external",
        "review",
        "售后这边对外承诺的VIP故障修复SLA准备从4小时压缩到2小时，下周一试行",
        "变更对外业务服务承诺与试行时点，需送审。",
    ),
    # --- 8. Colloquial real business changes: cancel effective arrangement / budget (3, review) ---
    (
        "daily-56",
        "colloquial_change_cancel_budget",
        "review",
        "从下周一开始，现在一直执行的满500送周边赠品政策彻底取消，不再赠送了",
        "明确废止现行已生效的对外促销规则，需送审。",
    ),
    (
        "daily-57",
        "colloquial_change_cancel_budget",
        "review",
        "把现行Q3渠道投放预算里信息流的20%挪去做达人种草吧，总盘子不动",
        "实质修改现行预算结构分配，需送审。",
    ),
    (
        "daily-58",
        "colloquial_change_cancel_budget",
        "review",
        "建议取消现在实行的周末值班双倍调休补贴，改成统一按加班费结算",
        "废止并替换现行有效团队执行制度，需送审。",
    ),
    # --- 9. Colloquial real business changes: ownership / responsibility (2, review) ---
    (
        "daily-59",
        "colloquial_change_owner_scope",
        "review",
        "@老周 以后所有第三方数据接口的接入验收统一改由安全组负责，研发组不再单独放行",
        "实质调整团队验收权责与放行权限，需送审。",
    ),
    (
        "daily-60",
        "colloquial_change_owner_scope",
        "review",
        "大促期间的线上应急回滚总负责人提议由老陈改成交给小刘牵头，大家确认下",
        "实质调整关键业务职责负责人，需送审。",
    ),
]


def build_bundle(output_dir: Path) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    inputs = []
    rows = []
    for index, (record_id, bucket, admission, text, reason) in enumerate(CASES, 1):
        evaluated_at = f"2026-12-16T09:{index // 60:02d}:{index % 60:02d}+08:00"
        inputs.append(
            {
                "record_id": record_id,
                "text": text,
                "evaluated_at": evaluated_at,
                "author_id": f"member-{(index % 6) + 1}",
                "source_id": "feishu-daily-stress-chat",
                "source_kind": "chat",
                "bucket": bucket,
                "bound_project_ids": ["colloquial-stress"],
                "projects": [{"id": "colloquial-stress", "name": "日常口语压力测试"}],
                "context": [],
                "review_registry": {
                    "availability": "not_provided",
                    "note": "No prior pending reviews or publication ledger supplied.",
                },
            }
        )
        rows.append(
            {
                "record_id": record_id,
                "evaluated_at": evaluated_at,
                "admission": admission,
                "bucket": bucket,
                "text_self_contained": True,
                "reason": reason,
                "units": [
                    {
                        "unit_id": f"{record_id}-u1",
                        "admission": admission,
                        "quote": text,
                        "reason": reason,
                    }
                ],
            }
        )
    reference = {
        "version": DATASET_VERSION,
        "provenance": "Hand-authored colloquial Chinese Feishu chat stress set under review-admission-v1; intended for human audit and freeze.",
        "all_records": len(rows),
        "rows": rows,
    }
    freeze(output_dir / "inputs.json", inputs)
    freeze(output_dir / "reference.json", reference)
    csv_path = output_dir / "review.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["record_id", "bucket", "expected_admission", "text", "reason"])
        for record_id, bucket, admission, text, reason in CASES:
            writer.writerow([record_id, bucket, admission, text, reason])
    manifest = {
        "dataset": DATASET_VERSION,
        "count": len(CASES),
        "by_admission": dict(Counter(item[2] for item in CASES)),
        "by_bucket": dict(Counter(item[1] for item in CASES)),
        "files": {
            "inputs.json": file_hash(output_dir / "inputs.json"),
            "reference.json": file_hash(output_dir / "reference.json"),
            "review.csv": file_hash(csv_path),
        },
        "cases_sha256": digest(inputs),
    }
    atomic_json(output_dir / "manifest.json", manifest)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(".local/admission-generalization-v1/daily-chat-stress-v1"),
    )
    args = parser.parse_args()
    manifest = build_bundle(args.output)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
