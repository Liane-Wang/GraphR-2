import json
from networkx.readwrite import json_graph
import networkx as nx
import random
from datasets import Dataset
import glob
from multiprocessing import Pool
from datasets import load_from_disk, DatasetDict
from collections import Counter, defaultdict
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

DATA_DIR = ""
paths = glob.glob(f"{DATA_DIR}/graph_*.json")

def process_graph(graph_path):
    graph_i = int(graph_path.split("_")[-1].split(".")[0])
    freebase_graph,dirct_graph = load_graph(graph_path)
    nodes = list(freebase_graph.nodes())
    num_nodes,num_edges,edges_flat = graph_details_with_relations(freebase_graph)

    return [
        {
            "task": "node_count",
            "graph_index": graph_i,
            "_answer":num_nodes,
            "graph": edges_flat
        }
    ]

with Pool() as pool:
    batched = pool.map(process_graph, paths)

all_records = [rec for batch in batched for rec in batch]

# 2. 从 list of dicts 构造 Dataset
node_dataset = Dataset.from_list(all_records)
print(node_dataset)
print("总条数:", len(node_dataset))

# 1) 先随机打乱
shuffled_ds = node_dataset.shuffle(seed=42)

# 2) 计算分割点
split_idx = int(len(shuffled_ds) * 0.8)   # 前 80% 做 train

# 3) 切分
train_ds = shuffled_ds.select(range(split_idx))          # 0 .. split_idx-1
test_ds  = shuffled_ds.select(range(split_idx, len(shuffled_ds)))  # split_idx .. end

print(f"train 大小: {len(train_ds)}, test 大小: {len(test_ds)}")

instruction_prompt = """You are given a directed graph with nodes and edges, where each connection between two nodes is represented by a triplet (i, r, j). Your task is to compute the total number of distinct nodes in this graph. That is, count each unique node index that appears in any triplet, whether as a source i or a target j."""
question_prompt = """\nProblem to Solve: Given a directed graph: {graph}.\n You are required to compute the total number of distinct nodes in this graph. \n Please reason step by step, and give the answer with '## Final Answer' in the integer format on the last line."""
_reasoning_system_prompt = "Begin by enclosing all thoughts within <thinking> tags, exploring multiple angles and approaches. Break down the solution into clear steps within <step> tags."


def add_input(example):
    inp = question_prompt.format(
        graph=example["graph"]
    )
    return {"input": inp,
            "instruction_prompt":instruction_prompt,
            "system_prompt":_reasoning_system_prompt}

# 批量添加，num_proc 可根据你机器核数自行调整以提速
new_train = train_ds.map(
    add_input,
    num_proc=4  # 或者删掉此行，单线程也行
)
new_test = test_ds.map(
    add_input,
    num_proc=4  # 或者删掉此行，单线程也行
)

dataset = DatasetDict({"train": new_train,"test":new_test})

# 3. 保存到磁盘，后续可用 load_from_disk 读回
dataset.save_to_disk()

new_train.to_json()
new_test.to_json()
import pandas as pd

# Convert the dataset to a pandas DataFrame
df = new_train.to_pandas()

# Count the occurrences of each path_length
path_length_counts = df['_answer'].value_counts()

# Display the counts
print(path_length_counts)