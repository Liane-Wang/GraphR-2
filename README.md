# GraphR²: Complexity-Aligned Hierarchical Learning for Generalizable and Compositional Graph Reasoning in LLMs

GraphR² is a theory-to-training framework for improving the generalizable and compositional graph-reasoning capabilities of large language models (LLMs). It connects graph-task complexity to Transformer resource requirements and uses this alignment to determine how each class of tasks should be trained.

## Contributions

1. We propose a theoretically grounded graph-task stratification for complexity-aligned training, together with an effective-depth alignment mechanism, the **Autoregressive CoT Transformer (ACT)**, to enhance within-level generalization.

2. We introduce a complexity-aware hierarchical training pipeline that improves cross-level compositional reasoning while avoiding unnecessary training costs on simpler tasks.

3. We construct **GraphR²-Benchmark**, an MDP-grounded unified training-and-evaluation benchmark with algorithm-grounded reasoning and explicit reflective/corrective annotations.

4. We release **GraphR²-Model**, an open-source model family that improves graph reasoning across complexity levels at lower training cost than uniform training and generalizes to unseen graph and real-world reasoning tasks.

## Method

![Overview of GraphR²](fig/graphr2_overview.png)

GraphR² maps computational hardness to the depth, context, and supervision required by a Transformer, then trains progressively from basic graph statistics to NP-hard combinatorial optimization:

## GraphR²-Benchmark

![GraphR²-Benchmark reasoning and reflection annotations](fig/graphr2_benchmark.png)


## Models and data

Our checkpoints and full dataset will be released through Hugging Face. Sample evaluation outputs are available in [`Eval/pipeline_result/Samples`](Eval/pipeline_result/Samples), and data-generation utilities are provided in [`GraphR-2_Data`](GraphR-2_Data).

> Due to GitHub storage limits, the complete dataset and model checkpoints will be made available through external download links after publication.

## Quick start

```bash
git clone https://github.com/Liane-Wang/GraphR-2.git
cd GraphR-2
conda create --name graphr2 --file requirements.txt
conda activate graphr2
```

Run inference with a local or Hugging Face model:

```bash
python Eval/inference.py \
  --model_name "Qwen/Qwen2.5-3B-Instruct" \
  --input_file /path/to/test.jsonl \
  --output_path ./result/qwen2.5/aggregation \
  --cut_off_length 10240 \
  --batch_size 4
```

Aggregate evaluation results:

```bash
python Eval/eva_aggregation.py \
  --input_dir /path/to/inference_results \
  --model_name graphr2 \
  --output_dir ./eva_result
```

See the [evaluation README](Eval/READEME.md) for task-specific inference and evaluation examples.
