from tqdm import tqdm
import json
from networkx.readwrite import json_graph
import networkx as nx
import random
from datasets import load_from_disk, DatasetDict,Dataset
from collections import Counter, defaultdict
def load_graph(graph_path):
    with open(graph_path, "r") as f:
        graph_data = json.load(f)

    # Reconstruct the graph
    freebase_graph = json_graph.node_link_graph(graph_data)
    dirct_graph= nx.to_dict_of_lists(freebase_graph)
    return freebase_graph, dirct_graph

import json
from networkx.readwrite import json_graph
import networkx as nx
from networkx.utils import UnionFind

def load_graph(graph_path):
    with open(graph_path, "r") as f:
        graph_data = json.load(f)
    return json_graph.node_link_graph(graph_data)

def kruskal_unweighted_mst_log(G,weight='weight'):
    """
    Simulate Kruskal's algorithm on an unweighted graph (all edges weight=1),
    accumulating a detailed <thinking>/<step> log.
    """
    
    log_lines = []
    nodes = list(G.nodes())
    edges = list(G.edges(data=weight))
    log_lines.append("<thinking> Apply Kruskal's algorithm to compute the minimum spanning tree of the graph: Sort all edges by increasing weight and process them in order, adding an edge only if it connects two separate components.. </thinking>")
    # log_lines.append("Edges in the graph: {}".format(edges))
    # Phase 1: Initialization
    log_lines.append("<thinking>Initialize Union-Find so each node is its own component to track connectivity.</thinking>")
    log_lines.append("<step>Initialization: Create empty Union-Find data structure.</step>")
    
    uf = UnionFind()
    mst_edges = []
    total_weight = 0

    # Phase 2: Sorting (lexicographic order for determinism)
    log_lines.append("<thinking>Sort edges by ascending weight to greedily select the smallest edges first, ensuring minimum total weight.</thinking>")
    # sorted_edges = sorted(edges, key=lambda e: (str(e[0]), str(e[1])))
    sorted_edges = sorted(edges, key=lambda e: e[2])
    log_lines.append("<step>Convert and sort all edges by their 'weight' attribute.</step>")
    # log_lines.append("<step>Edges sorted in ascending order of weight:</step>")
    # for idx, (u, v, w) in enumerate(sorted_edges, start=1):
        # log_lines.append(f"<step>{idx}. Edge ({u}, {v}) with weight = {w}</step>")

    # Phase 3: Main Loop
    log_lines.append("<thinking>Next, evaluate each edge. Check if it connects two different components without forming a cycle. Stop when select n-1 edges. </thinking>")
    for step_num, (u, v, w) in enumerate(sorted_edges, start=1):
        
        rep_u = uf[u]
        rep_v = uf[v]
        log_lines.append(f"<step>Edge {step_num}: ({u}, {v}), weight = {w}. Find leaders: rep({u}) = {rep_u}, rep({v}) = {rep_v}.</step>")
        # log_lines.append(f"<step></step>")

        if rep_u != rep_v:
            log_lines.append("<step>Decision: Leaders differ – accept edge into MST and union their components.</step>")
            uf.union(u, v)
            mst_edges.append((u, v, w))
            total_weight += w
            # Show current components
            comps = {}
            for node in nodes:
                leader = uf[node]
                comps.setdefault(leader, []).append(node)
            log_lines.append(f"<step>Components after union: {list(comps.values())}</step>")
        else:
            log_lines.append("<step>Decision: Leaders same – skip edge to avoid cycle.</step>")

        # Early termination check
        if len(mst_edges) == len(nodes) - 1:
            log_lines.append("<thinking>We have selected n-1 edges, which is enough for a spanning tree of n nodes.</thinking>")
            log_lines.append("<step>Termination: MST is complete with n-1 edges.</step>")
            break

    # Phase 4: Result
    log_lines.append("<thinking>The MST has been constructed with minimal total weight.</thinking>")
    log_lines.append(f"<step>total MST weight = {total_weight}</step>")
    # log_lines.append(f"<answer>MST edges = {mst_edges} with total MST weight = {total_weight}</answer>")
    
    return "\n".join(log_lines), mst_edges

# def kruskal_unweighted_mst(G,weight='weight'):
#     """
#     Simulate Kruskal's algorithm on an unweighted graph (all edges weight=1),
#     accumulating a detailed <thinking>/<step> log.
#     """
    
#     log_lines = []
#     nodes = list(G.nodes())
#     edges = list(G.edges(data=weight))
#     log_lines.append("<thinking> Apply Kruskal's algorithm to compute the minimum spanning tree of the graph: Sort all edges by increasing weight and process them in order, adding an edge only if it connects two separate components.. </thinking>")
#     log_lines.append("Edges in the graph: {}".format(edges))
#     # Phase 1: Initialization
#     log_lines.append("<thinking>Initialize Union-Find so each node is its own component to track connectivity.</thinking>")
#     log_lines.append("<step>Initialization: Create empty Union-Find data structure.</step>")
    
#     uf = UnionFind()
#     mst_edges = []
#     total_weight = 0

#     # Phase 2: Sorting (lexicographic order for determinism)
#     log_lines.append("<thinking>Sort edges by ascending weight to greedily select the smallest edges first, ensuring minimum total weight.</thinking>")
#     # sorted_edges = sorted(edges, key=lambda e: (str(e[0]), str(e[1])))
#     sorted_edges = sorted(edges, key=lambda e: e[2])
#     log_lines.append("<step>Convert and sort all edges by their 'weight' attribute.</step>")
#     log_lines.append("<step>Edges sorted in ascending order of weight:</step>")
#     for idx, (u, v, w) in enumerate(sorted_edges, start=1):
#         log_lines.append(f"<step>{idx}. Edge ({u}, {v}) with weight = {w}</step>")

#     # Phase 3: Main Loop
#     for step_num, (u, v, w) in enumerate(sorted_edges, start=1):
#         log_lines.append(f"<thinking>Next, consider edge ({u}, {v}) with weight {w}. Check if it connects two different components without forming a cycle.</thinking>")
#         rep_u = uf[u]
#         rep_v = uf[v]
#         log_lines.append(f"<step>Step {step_num}: Evaluate edge ({u}, {v}), weight = {w}</step>")
#         log_lines.append(f"<step>Find leaders: rep({u}) = {rep_u}, rep({v}) = {rep_v}</step>")

#         if rep_u != rep_v:
#             log_lines.append("<step>Decision: Leaders differ – accept edge into MST and union their components.</step>")
#             uf.union(u, v)
#             mst_edges.append((u, v, w))
#             total_weight += w
#             # Show current components
#             comps = {}
#             for node in nodes:
#                 leader = uf[node]
#                 comps.setdefault(leader, []).append(node)
#             log_lines.append(f"<step>Components after union: {list(comps.values())}</step>")
#         else:
#             log_lines.append("<step>Decision: Leaders same – skip edge to avoid cycle.</step>")

#         # Early termination check
#         if len(mst_edges) == len(nodes) - 1:
#             log_lines.append("<thinking>We have selected n-1 edges, which is enough for a spanning tree of n nodes.</thinking>")
#             log_lines.append("<step>Termination: MST is complete with n-1 edges.</step>")
#             break

#     # Phase 4: Result
#     log_lines.append("<thinking>The MST has been constructed with minimal total weight.</thinking>")
#     log_lines.append(f"<step>MST edges = {mst_edges} with total MST weight = {total_weight}</step>")
#     # log_lines.append("###minimum spanning tree: {}".format(mst_edges))
#     return "\n".join(log_lines), mst_edges

def load_graph_with_random_weights(graph_path, weight_range=(1, 10)):
    """
    Load a graph from JSON and assign a random weight to each edge.

    Parameters
    ----------
    graph_path : str
        Path to the JSON file containing the node link data.
    weight_range : tuple of two numbers (min, max)
        Range from which to draw random weights (uniform).

    Returns
    -------
    freebase_graph : networkx.Graph
        The reconstructed graph with random 'weight' attributes on edges.
    dirct_graph : dict
        Adjacency list representation (dict of lists) of the graph.
    """
    # Load and reconstruct
    with open(graph_path, "r") as f:
        graph_data = json.load(f)
    freebase_graph = json_graph.node_link_graph(graph_data)
    
    # Assign random weights to each edge
    for u, v in freebase_graph.edges():
        freebase_graph[u][v]['weight'] = random.randint(*weight_range)

    # Convert to adjacency dict (if needed)
    dirct_graph = nx.to_dict_of_lists(freebase_graph)
    return freebase_graph, dirct_graph

def evaluate_mst(freebase_undirected_graph, mst_edges):
    """
    Evaluate the generated MST edges against the original graph. [(i,j,weight),(),...] 
    **only extract nodes from answer, similar to the original graph**
    """
    T = nx.Graph()
    T.add_nodes_from(freebase_undirected_graph.nodes)
    for u, v,_ in mst_edges:
        try:
            w = freebase_undirected_graph[u][v]['weight']
        except KeyError:
            raise ValueError(f" ({u},{v}) not in the original graph edges.")
        T.add_edge(u, v, weight=w)

    if not (nx.is_tree(T) and set(T.nodes)==set(freebase_undirected_graph.nodes)):
        print("❌   The generated edges do not form a valid spanning tree.")
        exit()

    w_T   = sum(d['weight'] for _,_,d in T.edges(data=True))
    MST0  = nx.minimum_spanning_tree(freebase_undirected_graph, weight='weight')
    w_mst = sum(d['weight'] for _,_,d in MST0.edges(data=True))

    if w_T == w_mst:
        return True
        print("✅ ")
    else:
        print("❌ ")
        return False



def process_graph(graph_path):
    graph, adj = load_graph_with_random_weights(graph_path, weight_range=(1, 10))
    freebase_undirected_graph = graph.to_undirected()
    full_log,mst_edges = kruskal_unweighted_mst_log(freebase_undirected_graph)
    # "Please generate a minimum spanning tree (MST) for the given graph. The MST should connect all nodes with the minimum total edge weight. Provide the edges of the MST.",
    instruction_prompt = """Task: Minimum Spanning Tree, search version. \n You are given a weighted graph represented by nodes and edges, where each edge is defined as a triplet (i, j, weight), indicating a connection between nodes i and j with a specific weight. Your task is to generate a Minimum Spanning Tree (MST) for the graph. The MST should connect all nodes with the minimum total edge weight while avoiding cycles."""
    question_prompt = """\nProblem to Solve: Given a weighted graph: {graph}. Your task is to compute the Minimum Spanning Tree (MST) for the graph. \nProvide a clear, step-by-step explanation of your reasoning. Conclude your answer by listing the edges of the MST in the format '## Final Answer: [(i, j, weight), (i, j,weight), ...]' on the last line."""
    _reasoning_system_prompt = "Begin by enclosing all thoughts within <thinking> tags, exploring multiple angles and approaches. Break down the solution into clear steps within <step> tags."

    input = question_prompt.format(
            graph=graph.edges(data='weight'),
        )
    full_log2 = full_log +"\n" + f"## Final Answer: {mst_edges}"
    if evaluate_mst(freebase_undirected_graph, mst_edges):
        return [
            {
            "graph_index": graph_path,
            "_answer":  str(mst_edges) ,
            "_response_algrithm1": full_log2,
            "input": input,
            "instruction_prompt":instruction_prompt,
            "system_prompt":_reasoning_system_prompt
            }
        ]
    else:
        print("The generated MST is not valid.")
        return []
    # print("Sample saved successfully.")
    
def process_graph_decision(graph_path):
    graph, adj = load_graph_with_random_weights(graph_path, weight_range=(1, 10))
    freebase_undirected_graph = graph.to_undirected()
    full_log, mst_edges = kruskal_unweighted_mst_log(freebase_undirected_graph)
    
    mst_weight = sum(w for _, _, w in mst_edges)
    ks = [mst_weight-1, mst_weight, mst_weight+1]
    
    records = []
    for k in ks:
        
        decision_ans = mst_weight <= k

        instruction_prompt = (
            "Task: Minimum Spanning Tree, decision version. \n You are given a connected, weighted undirected graph represented by edges, "
            "where each edge is given as a triplet (i, j, weight). You are also given an integer k. "
            "Your task is to decide whether there exists a spanning tree of the graph whose total edge weight is at most k. "
            "Output True if such a spanning tree exists, otherwise output False."
        )
        question_prompt = (
            "Problem to Solve: Given a weighted undirected graph: {graph}, and an integer k = {k}, "
            "does there exist a spanning tree whose total weight is at most {k}? "
            "Provide a clear, step-by-step explanation of your reasoning. Conclude your answer with '## Final Answer: True' or '## Final Answer: False' on the last line." 
        )
        _reasoning_system_prompt = "Begin by enclosing all thoughts within <thinking> tags, exploring multiple angles and approaches. Break down the solution into clear steps within <step> tags."

        input_str = question_prompt.format(
            graph=list(graph.edges(data='weight')),
            k=k,
        )
        log = full_log + f"\n## Final Answer: {decision_ans}\n"
        rec = {
            "task": "mst_decision",
            "graph_index": graph_path,
            "_answer": decision_ans,
            "_response_algorithm1": log,  
            "input": input_str,
            "instruction_prompt": instruction_prompt,
            "system_prompt": _reasoning_system_prompt,
        }
        records.append(rec)
    return records

import random

def balanced_sample(records, total_samples=3750, seed=42):
    
    true_samples = [rec for rec in records if rec["_answer"] is True]
    false_samples = [rec for rec in records if rec["_answer"] is False]
    
    n_per_class = total_samples // 2
    
    
    random.seed(seed)
    random.shuffle(true_samples)
    random.shuffle(false_samples)
    
   
    balanced = true_samples[:n_per_class] + false_samples[:n_per_class]
 
    random.shuffle(balanced)
    return balanced

import glob
from multiprocessing import Pool

DATA_DIR = ""
paths = glob.glob(f"{DATA_DIR}/graphs_*.json")
# for graph_i in tqdm(range(4634),desc="Processing graphs", unit="graph"):
#     graph_path = "/hpc2hdd/home/pguo657/liane/GFM_LF/data/KG/datasets/graphs/graph_"+ str(graph_i) + ".json"

with Pool() as pool:
    batched = pool.map(process_graph_decision, paths)

all_records = [rec for batch in batched for rec in batch]


final_records = balanced_sample(all_records, total_samples=3750)
#  HuggingFace Dataset
dataset = Dataset.from_list(all_records)
shuffled = dataset.shuffle(seed=42)

# 80/20
split_idx = int(0.8 * len(shuffled))
train_ds = shuffled.select(range(split_idx))
test_ds  = shuffled.select(range(split_idx, len(shuffled)))

ds_dict = DatasetDict({"train": train_ds, "test": test_ds})

print(f"train : {len(train_ds)}, test : {len(test_ds)}")
dataset = DatasetDict({"train": train_ds,"test":test_ds})

ds_dict.save_to_disk()
print("Saved successfully.")