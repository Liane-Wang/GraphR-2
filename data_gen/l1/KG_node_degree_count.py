import json
from networkx.readwrite import json_graph
import networkx as nx
import random
from datasets import Dataset
import glob
from multiprocessing import Pool

def load_graph(graph_path):
    with open(graph_path, "r") as f:
        graph_data = json.load(f)

    # Reconstruct the graph
    freebase_graph = json_graph.node_link_graph(graph_data)
    dirct_graph= nx.to_dict_of_lists(freebase_graph)
    return freebase_graph,dirct_graph

def graph_details_with_relations(G):
    num_nodes = G.number_of_nodes()
    num_edges = G.number_of_edges()
    edges = [(u, v, r.get('relation', 1)) for u, v, r in G.edges(data=True)]   
    edges_flat = " ".join(f"({u},{r},{v})" for u, v, r in edges)
    return num_nodes,num_edges,edges_flat

DATA_DIR = " "
paths = glob.glob(f"{DATA_DIR}/graph_*.json")

def process_graph(graph_path):
    graph_i = int(graph_path.split("_")[-1].split(".")[0])
    freebase_graph,dirct_graph = load_graph(graph_path)
    nodes = list(freebase_graph.nodes())
    num_nodes,num_edges,edges_flat = graph_details_with_relations(freebase_graph)

    # 计算每个节点的度数
    degrees = dict(freebase_graph.degree())

    return [
        {
            "graph_index": graph_i,
            "node": node,
            "degree": deg,
            "graph": edges_flat
        }
        for node, deg in degrees.items()
    ]

with Pool() as pool:
    batched = pool.map(process_graph, paths)

all_records = [rec for batch in batched for rec in batch]

# 2. 从 list of dicts 构造 Dataset
node_dataset = Dataset.from_list(all_records)
print(node_dataset)
print("总条数:", len(node_dataset))


first_seen = {}      # key -> first record
duplicates = []      # list of (original_rec, duplicate_rec)

for rec in node_dataset:
    key = (rec["node"], rec["degree"])
    if key in first_seen:
        # 已经存在，就把这对 (原有, 重复) 收集起来
        original = first_seen[key]
        duplicates.append((original, rec))
    else:
        # 第一次见，记录下来
        first_seen[key] = rec

# 打印前两个 “原有 vs 重复” 对
print("示例：原有记录 vs 重复记录\n")
for orig, dup in duplicates[:2]:
    print("— 原有记录 —")
    print(orig)
    print("— 重复记录 —")
    print(dup)
    print()

unique_recs = list(first_seen.values())
unique_dataset = Dataset.from_list(unique_recs)
print("去重后条目数：", len(unique_dataset))

unique_dataset.to_json("")

