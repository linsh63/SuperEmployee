"""Render measured component results without filling in unexecuted configurations."""
import argparse
import json
from pathlib import Path


LABELS = {
    'embedding_local_small': '本地 bge-small-zh-v1.5（CPU）',
    'embedding_api_m3': 'API bge-m3',
    'embedding_api_large_zh': 'API bge-large-zh-v1.5',
    'rerank_local_gpu': '本地 bge-reranker-v2-m3（GPU FP16）',
    'rerank_api': 'API bge-reranker-v2-m3',
}


def render(report, plan):
    lines = ['# 检索组件独立实测', '',
        f"固定公开数据：MTEB T2Reranking 官方 dev 中的 {len(plan['query_ids'])} 题、"
        f"{plan['documents']} 份候选正文。每题使用全部官方候选，与完整应用 Dev 和留出集分开。", '',
        '| 配置 | MAP@1000 | nDCG@10 | Recall@10 | MRR |',
        '| --- | ---: | ---: | ---: | ---: |']
    for label, title in LABELS.items():
        if label not in report['results']:
            lines.append(f'| {title} | 未实测 | — | — | — |')
            continue
        mean = report['results'][label]['metrics']['mean']
        values = ' | '.join(f"{mean[k] * 100:.2f}%" for k in
                            ('map_cut_1000', 'ndcg_cut_10', 'recall_10', 'recip_rank'))
        lines.append(f'| {title} | {values} |')
    lines += ['', '耗时按组件分别记录，包含 API 往返；不能视为整轮问答延迟。', '',
              '| 配置 | 口径 | P50 | P95 |', '| --- | --- | ---: | ---: |']
    for label, row in report['results'].items():
        performance = row['performance']
        key = 'warm_query_encoding' if label.startswith('embedding_') else 'warm_queries'
        stat = performance[key]
        scope = '10 次热启动单问题编码' if label.startswith('embedding_') else '排除首题后、每题全部候选重排'
        lines.append(f"| {LABELS[label]} | {scope} | {stat['p50_seconds'] * 1000:.1f} ms | "
                     f"{stat['p95_seconds'] * 1000:.1f} ms |")
    lines += ['', '评测边界：', '',
        '- 这里衡量固定候选的语义排序与重排，不是全库召回、端到端答案准确率或完整 MTEB 榜单结果。',
        f"- 共同输入预算：问题前 64 字符、正文前 256 字符；{plan['truncated_documents']} 份正文发生截断。"
        '模型拿到完全相同的文本视图，但正文后部的相关性可能因此丢失。',
        '- 全部模型使用原文输入，不附加模型专用前缀；API bge-m3 只比较 dense 编码。',
        '- 数据选择不读取相关性标签，官方标签只用于 pytrec_eval 判分。结果不用于调整应用留出集。',
        '- 本地 GPU 使用 ONNX FP16，API 的服务端精度和推理后端未知；同名模型不保证数值逐项相同。',
        '- 100 题仅作为进入完整 Dev 复测前的组件筛查，不能证明所有业务场景的优劣。',
        '- 上游未提供明确的数据集许可证，原文只保留在本地评测目录。', '',
        ('五项配置均已完成。' if all(label in report['results'] for label in LABELS)
         else '未实测的配置保留为空；五项均完成后再比较 API 替换效果。')
        + '产品默认模型和演示数据库未更改。', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = json.loads((args.results / 'results.json').read_text())
    plan = json.loads((args.results / 'plan.json').read_text())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render(report, plan))


if __name__ == '__main__':
    main()
