"""Project topics and allowlisted Dev source records for the ecommerce demo."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Project:
    id: str
    name: str
    sources: tuple[tuple[str, tuple[int, ...]], ...]
    deep: bool = False
    aliases: tuple[str, ...] = ()


PROJECTS = (
    Project("campaign-618", "618大促上线", (("c618-launch-plan", (1, 2, 3)), ("c618-promo-plan", (1,))),
            deep=True, aliases=("618", "618专项")),
    Project("campaign-flagship", "旗舰店季度推广", (("cflag-quarterly-plan", (1, 2)),),
            deep=True, aliases=("旗舰店", "旗舰店专项")),
    Project("search-ads", "直通车投放优化", (("cflag-ztc-train", (1, 2, 3, 4, 5)),), True),
    Project("merch-quality", "爆品与问题商品治理", (("cflag-top10-products", (1, 2, 3, 4, 5)),), True),
    Project("platform-events", "平台活动提报", (("c618-platform-rules", (1, 2, 3, 7, 8)),), True),
    Project("growth-funnel", "活动转化漏斗", (("c618-q1-kpi", (10, 11)),), True),
    Project("campaign-finance", "大促预算与费控", (("c618-promo-plan", (2,)), ("op-fin-rules", (2,)))),
    Project("performance-review", "营销绩效复盘", (("c618-q1-kpi", (8, 9)),)),
    Project("market-research", "行业竞品监测", (("c618-q1-kpi", (1, 2, 3)),)),
    Project("community-ops", "社群用户运营", (("cflag-quarterly-plan", (3, 4, 5, 6)),)),
    Project("channel-partners", "渠道合作拓展", (("cflag-quarterly-plan", (7, 8, 9)),)),
    Project("ad-expenses", "旗舰店推广费用核对", (("cflag-ad-salary", (3, 4)),)),
    Project("inventory-control", "商品库存盘点", (("aast-inventory-ops", (1, 2, 3)),)),
    Project("stock-exceptions", "商品出入库异常", (("aast-inventory-ops", (4, 5, 6, 7)),)),
    Project("vendor-quality", "供应商准入与考评", (("vaud-vendor-policy", (1, 2)),)),
    Project("purchase-receipt", "采购交付与验收", (("op-vaud-purchase-rules", (3, 4, 5)),)),
    Project("partner-contracts", "渠道合同与合规", (("op-lcon-law-rules", (1, 2, 3, 5, 6)),)),
    Project("refund-settlement", "退款与资金结算", (("op-fin-rules", (3, 4)),)),
    Project("regional-sales", "区域销售分析", (("fin-dept-cost-sales", (1, 2, 3, 4)),)),
    Project("sku-margin", "商品成本与利润", (("fin-dept-cost-sales", (5, 6)),)),
)
SHARED = Project("shared", "团队通用", (
    ("op-shared-admin-rules", (1,)), ("wb-shared-dept-charter", (1, 2)),
    ("op-shared-cross-rules", (1,)),
))

# Selected existing V4 Dev records. The live decision is kept outside initial runtime.
HISTORY = {
    "mixed-05-document-1-r005": ("campaign-618", "proposal"),
    "mixed-05-document-1-r007": ("campaign-flagship", "proposal"),
    "mixed-05-meeting-1-r006": ("campaign-618", "suspected_rule_change"),
    "mixed-05-meeting-1-r004": ("campaign-flagship", "suspected_rule_change"),
    "mixed-05-meeting-1-r007": ("campaign-flagship", "proposal"),
}
LIVE = "mixed-05-meeting-2-r004"
CHAIN = "company-demo"
