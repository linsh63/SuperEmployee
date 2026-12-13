# 编码与重排的独立验证

本评测与应用 Dev / 留出集分开运行，不调用问答模型、裁判或业务数据库。用于判断候选模型是否值得进入下一轮完整 Dev，不能代替端到端问答、项目隔离和引用验收。

## 固定协议

- 公开数据：[MTEB T2Reranking](https://huggingface.co/datasets/mteb/T2Reranking)，固定修订 `a34fe6bc0dff185af1228e49a0f6fb1de1565627` 的官方 dev；按问题 ID 的固定哈希选择 100 题，不根据答案筛题。
- 每题保留官方全部候选，不根据相关性抽负例。原候选 ID 含正负标签，因此推理前用独立哈希打乱次序，只向模型发送问题和正文。
- 三个编码器使用相同文本，分别计算问题与该题官方候选的余弦相似度：本地 `BAAI/bge-small-zh-v1.5`、API `BAAI/bge-m3`、API `BAAI/bge-large-zh-v1.5`。API 仅使用 dense 输出。
- 两个重排器使用相同问题和候选，直接按重排分数排序：本地 GPU FP16 与 API `BAAI/bge-reranker-v2-m3`。对比编码排序，观察重排增益；不使用产品内的混合检索与加权融合。
- 公共输入预算为问题前 64 个、正文前 256 个 Unicode 字符，各模型相同，不附加模型专用指令。该截断可能丢失正文后部的相关信息，限制结论适用范围；数量记入计划文件。
- 使用 `pytrec-eval-terrier` 的 `pytrec_eval.RelevanceEvaluator` 计算 MAP@1000、nDCG@10、Recall@10、Recall@100、MRR。MAP 是该公开重排任务的主指标。这里是 **100 题的固定候选排序实验**，不是全库召回，也不是完整 MTEB 榜单分数。
- 先保存样本、候选、模型、文件与文本哈希，再运行；任一题失败停止该配置，不删题后计算均分。已完成配置及批次可续跑，变更计划必须换输出目录。
- 各配置记录实际设备、维度、批量编码耗时、10 次热启动单问题编码耗时，以及重排的首题与后续问题耗时。CPU、GPU、本地推理和 API 往返需分别阅读，不能把这些数值当作产品整轮延迟。

上游未提供明确的数据集许可证；原始资料仅下载到本地评测目录，不纳入仓库。模型权重、API 的使用条件分别遵循上游规定。

## 运行

本工具需要同时运行本地模型对照，因此应使用独立的研究环境，另装 `fastembed==0.9.1`、本地模型权重及所选 ONNX 运行时。标准 API 部署和完整应用的 API 复测不需要这些本地模型依赖。以下额外依赖只用于公开评测，安装到隔离目录，不改变后端依赖锁：

```bash
python -m pip install --target .local/component-eval-deps \
  pyarrow==23.0.1 pytrec-eval-terrier==0.5.11
export PYTHONPATH="$PWD/.local/component-eval-deps:$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -B -m evaluation.retrieval_components.download --data .local/components/data
python -B -m evaluation.retrieval_components \
  --data .local/components/data --output .local/components/results --stage prepare
```

按已有部署说明准备 GPU 版 ONNX Runtime、CUDA 依赖和本地缓存。以下本地阶段不需要 API Key，GPU 不可用时会停止而不是把 CPU 降级误记为 GPU 测速。

```bash
export HARNESS_RERANK_DEVICE=cuda
export HARNESS_EMBEDDING_CACHE=/path/to/models
export HARNESS_RERANK_CACHE="$HARNESS_EMBEDDING_CACHE"
export CUDA_VISIBLE_DEVICES=0
python -B -m evaluation.retrieval_components \
  --data .local/components/data --output .local/components/results --stage local
```

在启动进程中设置 `SILICONFLOW_API_KEY`，不要写入命令历史或日志。网络沿用 `HTTPS_PROXY` / `NO_PROXY`。随后续跑全组件对比；已完成配置直接复用：

```bash
python -B -m evaluation.retrieval_components \
  --data .local/components/data --output .local/components/results --stage all
```

`plan.json` 为冻结协议，`results.json` 包含逐题指标和耗时，`*-rankings.json` 为排序原始结果，`failure.json` 为最近一次失败诊断。只有 `results.json` 同时含五个配置，才完成本次组件对比。结论通过后再另行运行应用 Dev，不因组件分数直接替换生产默认配置。

API 重排在未命中本地评测检查点时，每题调用前等待 2 秒，降低免费账号共享限额造成的影响；该主动间隔不计入表中的请求延迟，但实际批量运行时间包含它。429 等失败需单独披露，续跑复用已完成题目，不应将未完成的题目删掉后计算分数。
