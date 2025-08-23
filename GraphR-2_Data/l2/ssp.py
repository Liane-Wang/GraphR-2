import glob
from multiprocessing import Pool
import json
from networkx.readwrite import json_graph
import networkx as nx
import random
from datasets import load_from_disk, DatasetDict,Dataset
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import re
from networkx.utils import UnionFind


def load_graph(graph_path):
    with open(graph_path, "r") as f:
        graph_data = json.load(f)

    # Reconstruct the graph
    freebase_graph = json_graph.node_link_graph(graph_data)
    dirct_graph= nx.to_dict_of_lists(freebase_graph)
    return freebase_graph, dirct_graph

def sssp_narrative_log(G, source, cutoff=None):
    """
    Compute unweighted single-source shortest paths by BFS,
    accumulating a self-contained narrative log so that reading
    the logs alone explains the algorithm and its rationale.
    """
    from collections import deque

    log_lines = []
    def log(msg):
        log_lines.append(msg + "\n")

    # 1. Why BFS?
    log("<thinking>We need the minimum number of hops from one source to every node in an unweighted graph. BFS explores layer by layer; the first time we visit a node, we've found its shortest distance.</thinking>")

    # 2. Show the graph
    entries = "; ".join(f"{u}→{G[u]}" for u in sorted(G))
    # log(f"<step>Graph adjacency: {{ {entries} }}</step>")

    # # 3. Validate source
    # log("<thinking>First, confirm the source node exists.</thinking>")
    # if source not in G:
    #     log(f"<step>Source '{source}' not in graph; abort.</step>")
    #     log("<answer>{}</answer>")
    #     log("<reflection>Terminated because source was missing.</reflection>")
    #     return {}, "".join(log_lines)

    # 4. Initialization
    cutoff = float('inf') if cutoff is None else cutoff
    dist = {source: 0}
    seen = {source}
    queue = deque([source])
    log("<step>Initialize distance map, seen set, and BFS queue.</step>")
    log(f"<step>dist = {{'{source}': 0}}, seen = {{'{source}'}}, queue = ['{source}']</step>")

    # 5. BFS exploration
    log("<thinking>Begin BFS: process all nodes at distance d before moving to d+1.</thinking>")
    distance = 0
    while queue and distance < cutoff:
        size = len(queue)
        current_layer = list(queue)
        log(f"<step>Round {distance}: nodes = {current_layer}</step>")

        discovered = []
        for _ in range(size):
            u = queue.popleft()
            # only log if there are undiscovered neighbors
            new_nbrs = [w for w in G[u] if w not in seen]
            if new_nbrs:
                for w in new_nbrs:
                    dist[w] = distance + 1
                    seen.add(w)
                    queue.append(w)
                discovered.extend(new_nbrs)

        if discovered:
            log(f"<step>Discovered {discovered} at distance {distance+1}, enqueued.</step>")
        else:
            log(f"<step>No new discoveries at distance {distance+1}.</step>")

        distance += 1

    # 6. Output answer
    entries = ", ".join(f"{n}: {d}" for n, d in sorted(dist.items()))
    log(f"###Final Anwer:{{ {entries} }}")

    return dist, "".join(log_lines)

def sssp_on_two_high_degree_sources(G):
    """
   
    """
    nodes = list(G.nodes())
    
    if len(nodes) < 2:
        return nodes

   
    degrees = dict(G.degree())
    sorted_nodes = sorted(nodes, key=lambda u: degrees[u], reverse=True)

   
    return sorted_nodes[:2]


def process_graph(graph_path):
    graph, adj = load_graph(graph_path)
    nodes_list = sssp_on_two_high_degree_sources(graph)
    instruction_prompt = """You are given a directed, unweighted graph as a list of edge pairs [(i, j), ...] and a source node s.  Each pair (i, j) denotes a directed edge from node i to node j. Your task is to compute the shortest-path distance from s to every node reachable from s. Output a mapping from each reachable node to its distance (number of edges) from s."""
    question_prompt = """
    Problem to Solve: Given a directed, unweighted graph represented by a list of edge pairs {edges} and a source node {s}, compute the shortest path distance from {s} to every node reachable from s.
    Provide a clear, step-by-step explanation of your reasoning.
    Conclude your answer by listing the distances as a dictionary in the format:
    ### Final Answer: {{node1: distance1, node2: distance2, ...}}
    """    
    _reasoning_system_prompt = "Begin by enclosing all thoughts within <thinking> tags, exploring multiple angles and approaches. Break down the solution into clear steps within <step> tags."

    record_list = []
    for i in range(len(nodes_list)):
        ans, log = sssp_narrative_log(graph, nodes_list[i])
        ans_2 = nx.single_source_shortest_path_length(graph, nodes_list[i])

        # "Please generate a minimum spanning tree (MST) for the given graph. The MST should connect all nodes with the minimum total edge weight. Provide the edges of the MST.",
        random.seed(42)
        edges = list(graph.edges())
        random.shuffle(edges)
        input_str = question_prompt.format(edges=edges,s=nodes_list[i])
        # try:
        #     input_str.encode('ascii')
        # except UnicodeEncodeError:
        #    
        #     print(f"[SKIP]  {input_str} ")
        #     continue
        if ans != ans_2:
           
            continue
        # full_ans = {node: correct.get(node, -1) for node in graph.nodes()}
        arget_str = json.dumps(ans, ensure_ascii=False)
        rec = {
            "task": "sssp",
            "graph_index": graph_path,
            "source": nodes_list[i],
            "_answer": arget_str,
            "_response_algorithm1": log,
            "input": input_str, 
            "instruction_prompt": instruction_prompt,
            "system_prompt": _reasoning_system_prompt
            }
        record_list.append(rec)
        
    return record_list

DATA_DIR = "data/KG/datasets/graphs"
paths = glob.glob(f"{DATA_DIR}/graph_*.json")

all_records = []
with ProcessPoolExecutor() as executor:
    for rec_list in executor.map(process_graph, paths):
        if rec_list:
            all_records.extend(rec_list)

# HuggingFace Dataset
dataset = Dataset.from_list(all_records)
shuffled = dataset.shuffle(seed=42)

# 80/20
split_idx = int(0.8 * len(shuffled))
train_ds = shuffled.select(range(split_idx))
test_ds  = shuffled.select(range(split_idx, len(shuffled)))
print(train_ds[1])
ds_dict = DatasetDict({"train": train_ds, "test": test_ds})

print(f"train: {len(train_ds)}, test: {len(test_ds)}")
dataset = DatasetDict({"train": train_ds,"test":test_ds})

ds_dict = DatasetDict({"train": train_ds, "test": test_ds})

# 
ds_dict.save_to_disk()