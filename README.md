<div align="center">

# GraphR²

**Complexity-Aligned Hierarchical Learning for Generalizable and Compositional Graph Reasoning in LLMs**

GraphR²-Benchmark · 3 Reasoning Levels · 9 Task Families · 13 Task Variants

[Benchmark](#benchmark) · [Tasks & Algorithms](#tasks--algorithms) · [Resources](#resources) · [Models](#models)

</div>

---

GraphR² is a theory-to-training framework for improving the generalizable and compositional graph-reasoning capabilities of large language models (LLMs). It connects graph-task complexity to Transformer resource requirements and uses this alignment to determine how each class of tasks should be trained.

## Contributions

1. We propose a theoretically grounded graph-task stratification for complexity-aligned training, together with an effective-depth alignment mechanism, the **Autoregressive CoT Transformer (ACT)**, to enhance within-level generalization.

2. We introduce a complexity-aware hierarchical training pipeline that improves cross-level compositional reasoning while avoiding unnecessary training costs on simpler tasks.

3. We construct **GraphR²-Benchmark**, an MDP-grounded unified training-and-evaluation benchmark with algorithm-grounded reasoning and explicit reflective/corrective annotations.

4. We introduce **GraphR²-Model**, a model family that improves graph reasoning across complexity levels at lower training cost than uniform training and generalizes to unseen graph and real-world reasoning tasks.

## Method

![Overview of GraphR²](fig/graphr2_overview.png)

GraphR² maps computational hardness to the depth, context, and supervision required by a Transformer, then trains progressively from basic graph statistics to NP-hard combinatorial optimization.

<a id="benchmark"></a>

## GraphR²-Benchmark

![GraphR²-Benchmark reasoning and reflection annotations](fig/graphr2_benchmark.png)

The benchmark spans three levels, following the terminology in the paper:

| Level | Reasoning | Focus |
| :---: | --- | --- |
| **L1** | **Basic reasoning** | Graph statistics: node counting, edge counting, and node degree. |
| **L2** | **Multi-step reasoning** | Graph algorithms: minimum spanning forest, shortest paths, cycle detection, and vertex order. |
| **L3** | **Compositional reasoning** | Combinatorial optimization: maximum clique and minimum vertex cover. |

### Tasks & Algorithms

Task names, problem versions, and algorithms below follow the paper's benchmark overview.

| Level | Task | Problem versions | Algorithms in the paper |
| :---: | --- | --- | --- |
| L1 | Node counting | Counting | Direct counting |
| L1 | Edge counting | Counting | Direct counting |
| L1 | Node degree | Counting | Degree computation |
| L2 | Minimum spanning forest (MST) | Decision & Search | Kruskal’s algorithm; Prim’s algorithm |
| L2 | Unweighted single-source shortest path (SSSP) | Decision & Search | Breadth-first search (BFS) |
| L2 | Directed cycle detection (DCD) | Decision | Depth-first search (DFS) with node-coloring |
| L2 | Order between vertices (ORD) | Decision | Pointer chasing |
| L3 | Maximum clique (MC) | Decision & Optimization | Bron–Kerbosch algorithm (branch and bound) |
| L3 | Minimum vertex cover (MVC) | Decision & Optimization | Reduction to maximum clique |

The MST data generator in this repository uses **Kruskal’s algorithm**. For MVC, a maximum clique in the complement graph yields a maximum independent set in the original graph; its complement gives a minimum vertex cover.

### Annotations

Each example includes a graph-based question, task instructions, and a reference answer. L2/L3 examples additionally include algorithm-generated annotations, with `<step>` tags for procedural steps and `<thinking>` tags for reflective thinking.

The paper's construction pipeline uses **Metropolis–Hastings Random Walk (MHRW)** for subgraph sampling and the **Segment-based Algorithmic Trajectory Selector (AST)** to select representative, concise algorithmic segments.

<a id="models"></a>

## GraphR²-Model

Our checkpoints and full dataset will be released through Hugging Face. Sample evaluation outputs are available in [`Eval/pipeline_result/Samples`](Eval/pipeline_result/Samples).

## Resources

- **[Dataset construction](GraphR-2_Data/)** — task generators and data format documentation.
- **[Evaluation](Eval/READEME.md)** — inference commands and task-specific evaluation.
- **[Example outputs](Eval/pipeline_result/Samples/)** — sample model responses.

## Quick start

```bash
git clone https://github.com/Liane-Wang/GraphR-2.git
cd GraphR-2
conda create --name graphr2 python=3.10 -y
conda activate graphr2
python -m pip install torch "transformers>=4.51.0,<=4.51.3" \
  "accelerate>=0.34.0,<=1.6.0" tqdm networkx scikit-learn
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

Evaluate the outputs from the inference command above:

```bash
cd Eval
python eva_aggregation.py \
  --input_dir ../result \
  --model_name qwen2.5 \
  --output_dir ../eva_result
cd ..
```

See the [evaluation README](Eval/READEME.md) for task-specific inference and evaluation examples.
