# GraphR^2 Benchmark Construction Guide

This folder contains scripts and artifacts for building graph reasoning datasets (from Freebase subgraphs and synthetic graph tasks). Data is organized into three difficulty levels (L1/L2/L3), covering basic counting, classic graph algorithms, and NP-hard problems. This document explains sources, construction pipelines, output formats, and how to run them.

## Directory Structure

- `freebase.py`: Freebase knowledge graph access and subgraph instantiation API (via Virtuoso + SPARQL).
- `freebase2virtuoso.sh`: Script to load filtered Freebase RDF into a local Virtuoso instance.
- `freebase_graph.graphml`: Example graph or intermediate artifact (if present).
- `l1/`: Level-1 basic counting/statistics tasks
  - `KG_node_count.py`: node counting dataset
  - `KG_edge_count.py`: edge counting dataset
  - `KG_node_degree_count.py`: node-degree examples (deduplicated)
- `l2/`: Level-2 classic graph algorithms
  - `ssp.py`: Single-Source Shortest Path (BFS, unweighted) generator (decision/search)
  - `mst.py`: Minimum Spanning Tree generator (Kruskal + random weights) (decision/search)
  - `ord.py`: Order/precedence on a path (ORD)
  - `directed_cycle_dection.ipynb`, `shortest_path_algrithm.ipynb`: notes/experiments
- `l3/`: Level-3 NP-hard combinatorial optimization
  - `mc.py`: Maximum Clique (optimization/decision)
  - `mvc.py`: Minimum Vertex Cover (optimization/decision)

> Note: several scripts leave `DATA_DIR` empty or blank. Prepare JSON graphs (NetworkX node_link format) and set the paths before running.

## Upstream Data and Dependencies

- Input graphs: JSON files in NetworkX node_link format, typically under `data/KG/datasets/graphs/graph_*.json` or `datasets/short_graphs/graphs_*.json`.
- Dependencies:
  - Python 3.9+
  - `networkx`, `datasets` (HuggingFace), `tqdm`, `numpy`, `seaborn` (optional), `igraph` (used in `ord.py` for DAG conversion)
  - Freebase (optional): `SPARQLWrapper` and a local Virtuoso server (see below)

### Optional: Freebase Subgraph Construction

1. Prepare RDF fragments (e.g., a `FilterFreebase` file/folder).
2. Start/load into Virtuoso:
   - Edit and run `freebase2virtuoso.sh` to import RDF:
     - set `VIRTUOSO_HOME`, `RDF_DIR`, etc.
     - the script runs `ld_dir` and `rdf_loader_run`, then checks triple counts
3. Use `freebase.py` (SPARQL API) to fetch:
   - relations of an entity (excluding noisy ones like `common.topic.image`)
   - one-/two-hop tails and paths; instantiate subgraphs or leaf sets from a relation sequence
   - the `KnowledgeGraphFreebase` class exposes helpers like `get_relation`, `get_tail`, `get_all_path`, `deduce_subgraph_by_path(_one/_two)`

## Graph Reasoning and Reflective Thinking Data
Level 2 and Level 3 tasks contains a final answer (`_answer`) plus a narrative trace in `_response_algorithm1`.
The trace interleaves two tag types:
- <step>…</step> — reasoning (procedural breadcrumbs: initialization, frontier growth, edge selections, topological passes, union–find merges, etc.).
- <thinking>…</thinking> — reflective thinking (invariants, complexity, sanity checks, validator comparisons, edge-case handling).

### Level 1: Basic reasoning level.

Input is a small graph (node_link JSON → NetworkX). Output is a scalar/statistic.

- Node count (`l1/KG_node_count.py`)
  - build graph → `G.number_of_nodes()`
  - flatten edges into a string as part of the question context; `_answer` is an integer
  - build a HuggingFace Dataset and split 80/20 into `train/test`
- Edge count (`l1/KG_edge_count.py`)
  - same flow, count `G.number_of_edges()`; saves `edges_count_train.jsonl/test.jsonl`
- Node degree examples (`l1/KG_node_degree_count.py`)
  - enumerate `degree()` to produce (node, degree) records; deduplicate before persisting

Sample fields (single record):
- `{"task": "node_count", "graph_index": i, "_answer": 42, "graph": "(u,r,v) ..."}`
- Common additions: `instruction_prompt`, `system_prompt`, `input` 

## Level 2: Multi-step reasoning level.

- Unweighted single-source shortest path (SSSP) (`l2/ssp.py`)
  - BFS on an unweighted directed graph; pick high-degree sources and output distances from the source
- Minimum spanning forest (MST) (`l2/mst.py`)
  - random weights (1–10) on an undirected version; Kruskal to construct MST; validate total weight vs NetworkX MST.
  - also a decision variant: given k, decide if there exists a spanning tree with total weight ≤ k
- Order between vertices (ORD) (`l2/ord.py`)
  - convert to DAG (via igraph feedback arc set removal), take the longest path as a directed path, sample (s, t), decide if s precedes t
- Directed cycle detection (DCD)


Sample fields:
- `{"task": "sssp", "graph_index": path, "source": s, "_answer": json.dumps(dist), "input": ..., "_response_algorithm1": "<thinking>…</thinking>\n<step>Sort edges …</step>\n<step>Union-Find …</step>"}}`
- `{"task": "mst_decision", "_answer": true/false, ...}` or `{"task": "mst_search", "_answer": "[(i,j,w), ...]"}`

## Level 3: Compositional reasoning level.

- Maximum Clique (`l3/mc.py`)
  - enumerate maximal cliques via Bron–Kerbosch, select maximum ones; verify consistency with NetworkX `find_cliques`
  - provide optimization (list all maximum cliques) and decision variants (given k)
- Minimum Vertex Cover (`l3/mvc.py`)
  - via complement-graph maximum clique ↔ original maximum independent set; complement gives minimum vertex covers; also a decision variant (k)

Sample fields:
- `{"task": "maximum clique", "_answer": "[[...], ...]", "_response_algorithm1": logs, "input": ...}`
- `{"task": "vertex cover decision", "_answer": "True/False", ...}`

## Common Data Format and Splits

Typical pipeline:
1. Load `graph_*.json` (NetworkX node_link) to build a graph
2. Produce a list of dicts with fields like:
   - `graph_index` (file index/path)
   - `_answer` (string/bool/number/JSON)
   - `input` + `instruction_prompt` + `system_prompt`
   - optional: `_response_algorithm1` (explanatory logs with `<thinking>/<step>`)
3. Build `datasets.Dataset` via `Dataset.from_list`
4. Shuffle and split 80/20 into `train/test`
5. Persist via `DatasetDict.save_to_disk()` or `to_json()`

## How to Run (Example)

Example for L2-MST (decision):
```python
# Set your graph data directory
DATA_DIR = "data/KG/datasets/graphs"
paths = glob.glob(f"{DATA_DIR}/graph_*.json")

with Pool() as pool:
    batched = pool.map(process_graph_decision, paths)
all_records = [rec for batch in batched for rec in batch]

from datasets import Dataset, DatasetDict
dataset = Dataset.from_list(all_records)
shuffled = dataset.shuffle(seed=42)
split_idx = int(0.8 * len(shuffled))
train_ds = shuffled.select(range(split_idx))
test_ds  = shuffled.select(range(split_idx, len(shuffled)))
DatasetDict({"train": train_ds, "test": test_ds}).save_to_disk("./mst_decision_ds")
```

## Notes

- Prepare small graphs first to avoid combinatorial blow-ups (very large graphs are filtered/ignored in some scripts).
- Replace empty/blank `DATA_DIR` placeholders with your dataset directory before running.
- Freebase features require a local Virtuoso instance; if you do not use Freebase, ignore `freebase.py` and the import script.
- `<thinking>/<step>` tags are for explainable LLM training and can be turned on/off as needed.

## Citation

If this dataset construction pipeline is helpful to your research, please cite this project (GraphR^2/GFM).
