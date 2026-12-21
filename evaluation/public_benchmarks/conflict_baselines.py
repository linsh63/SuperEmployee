"""Published external reference scores, never recomputed or mixed with local runs."""

MAB_REFERENCE = {
    'paper': 'https://arxiv.org/html/2507.05257v4',
    'tables': ['3', '10'],
    'scope': 'FactCon-SH/MH at 262K; published agent backbones/settings differ from local Hybrid RAG',
    'metric': 'substring_exact_match percent',
    'scores': {name: {'SH': sh, 'MH': mh} for name, sh, mh in [
        ('BM25', 48., 3.), ('Text-Embed-3-Large', 28., 4.), ('GraphRAG', 14., 2.),
        ('HippoRAG-v2', 54., 5.), ('Mem0', 18., 2.), ('Zep', 7., 3.),
        ('GPT-4o', 60., 5.), ('GPT-5-mini', 78., 28.)]},
    'length_diagnostic': {'source_table': '10', 'GPT-4o': {
        '32k': {'SH': 88., 'MH': 10.}, '64k': {'SH': 85., 'MH': 13.}, '262k': {'SH': 60., 'MH': 5.}}},
}

STALE_REFERENCE = {
    'paper': 'https://arxiv.org/html/2605.06527v1',
    'tables': ['2'],
    'table_note': 'Requested Table 3 is the LightMem retrieval diagnostic in v1; overall scores are Table 2.',
    'scope': '400 full scenarios, all 1200 probes; original judge/backbones, not a matched local ablation',
    'metric': 'overall accuracy percent (mean over six type/dimension cells)',
    'scores': {'A-mem': 5.1, 'Zep': 6., 'Mem0': 8.3, 'LightMem': 17.8,
               'GPT-4o-mini': 8.7, 'GPT-5.4': 15.7, 'Qwen3.5-27B': 31.3,
               'Gemini-3.1-pro': 55.2, 'CUPMem': 68.},
}
