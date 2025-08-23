import glob
from multiprocessing import Pool
import json
from networkx.readwrite import json_graph
import networkx as nx
import random
from datasets import load_from_disk, DatasetDict,Dataset
from collections import Counter, defaultdict
from networkx.utils import UnionFind
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import Pool


def load_graph(graph_path):
    with open(graph_path, "r") as f:
        graph_data = json.load(f)

    # Reconstruct the graph
    freebase_graph = json_graph.node_link_graph(graph_data)
    dirct_graph= nx.to_dict_of_lists(freebase_graph)
    return freebase_graph, dirct_graph

def ord_with_logs(G, s, t):
    """
    Solve ORD by pointer-chasing, printing a complete <thinking>/<step>/<answer> log
    so that reading the output alone conveys the full logical chain.
    """
    log_lines = []
    # 1. Algorithm overview and input
    log_lines.append("<thinking>Algorithm: ORD via pointer-chasing — follow each node’s unique successor from s to see if we reach t.</thinking>")
    log_lines.append(f"<step>Input: source = {s}, target = {t}</step>")

    # 2. Initialization
    log_lines.append("<thinking>Initialize traversal state: set current to source, mark no nodes visited yet.</thinking>")
    log_lines.append("<step>Set current = s, visited = ∅, step = 1.</step>")

    current, visited, step = s, set(), 1

    # 3. Main pointer-chasing loop
    while True:
        # 3.1 Check for target
        log_lines.append(f"<thinking>At step {step}, we are at node {current}. Check if it equals the target.</thinking>")
        log_lines.append(f"<step>Step {step}: is current ({current}) == target ({t})?</step>")
        if current == t:
            log_lines.append("<thinking>Yes—we have reached t, so s precedes t.</thinking>")
            log_lines.append("<answer>True</answer>")
            log_lines.append("<thinking>Traversal complete: s precedes t.</thinking>")
            log_lines.append("###Final Answer: True")
            return "\n".join(log_lines), True

        # 3.2 Retrieve successor
        log_lines.append("<thinking>Not at target; retrieve current node’s successor (if any).</thinking>")
        succs = list(G.successors(current))
        if len(succs) > 1:
            raise ValueError(f"Node {current} has >1 successor")
        if not succs:
            log_lines.append(f"<step>Step {step}: node {current} has no successor; path ends here.</step>")
            break

        next_node = succs[0]
        # 3.3 Advance pointer
        log_lines.append(f"<step>Step {step}: jump from {current} to successor {next_node}.</step>")

        # 3.4 Cycle detection
        log_lines.append("<thinking>Detect if we have already visited this successor to avoid infinite loops.</thinking>")
        if next_node in visited:
            log_lines.append("<thinking>Cycle detected—cannot reach t from here.</thinking>")
            log_lines.append("<answer>False</answer>")
            log_lines.append("<thinking>Traversal complete: s does not precede t.</thinking>")
            log_lines.append("###Final Answer: False")
            return "\n".join(log_lines), False

        visited.add(current)
        current = next_node
        step += 1

    # 4. Termination without finding target
    log_lines.append("<thinking>Traversal completed without finding t, so s does not precede t.</thinking>")
    log_lines.append("<answer>False</answer>")
    log_lines.append("<thinking>Traversal complete: s does not precede t.</thinking>")
    log_lines.append("###Final Answer: False")
    
    return "\n".join(log_lines), False

import json
import networkx as nx
from networkx.readwrite import json_graph
from igraph import Graph

def toDAG(nx_G):
    def igraph_to_nx(g):
        """
        Convert an igraph Graph to a networkx DiGraph.
        """
        G = nx.DiGraph()
       
        for v in g.vs:
            G.add_node(v['name'])
        
        for src_idx, tgt_idx in g.get_edgelist():
            src = g.vs[src_idx]['name']
            tgt = g.vs[tgt_idx]['name']
            G.add_edge(src, tgt)
        return G

  
    g = Graph.TupleList(nx_G.edges(), directed=True)


    fas = g.feedback_arc_set()
    g.delete_edges(fas)
    nx_dag = igraph_to_nx(g)
    return nx_dag

import random
import networkx as nx

def sample_true_pairs(G: nx.DiGraph, k: int = 3):
    """
    
    """
    nodes = list(G.nodes())
    true_pairs = []
    used_nodes = set()
   
    while len(true_pairs) < k:
       
        candidates_s = [n for n in nodes if n not in used_nodes and nx.descendants(G, n)]
        if not candidates_s:
            candidates_s = [n for n in nodes if nx.descendants(G, n)]
        s = random.choice(candidates_s)
        
       
        desc = list(nx.descendants(G, s))
        candidates_t = [t for t in desc if t not in used_nodes]
        if not candidates_t:
            candidates_t = desc
        
        if not candidates_t:
           
            continue
        
        t = random.choice(candidates_t)
        pair = (s, t)
        if pair not in true_pairs:
            true_pairs.append(pair)
            used_nodes.update([s, t])
        
      
        total_possible = sum(bool(nx.descendants(G, n)) for n in nodes)
        if len(true_pairs) >= min(k, total_possible):
            break

    return true_pairs

def sample_false_pairs(G: nx.DiGraph, k: int = 3):
    """
    Sample k pairs (s, t) such that s does not precede t in the directed acyclic graph G.
    """
    nodes = list(G.nodes())
    false_pairs = []
    used_nodes = set()
    trials = 0
    max_trials = k * 20  
    while len(false_pairs) < k and trials < max_trials:
       
        available = [n for n in nodes if n not in used_nodes]
        if len(available) >= 2:
            s, t = random.sample(available, 2)
        else:
            s, t = random.sample(nodes, 2)

        if not nx.has_path(G, s, t):
            pair = (s, t)
            if pair not in false_pairs:
                false_pairs.append(pair)
                used_nodes.update([s, t])
        trials += 1

    return false_pairs


def process_one(path, select_small=2, select_large=3):
    """
    Process a single graph to generate ORD question-answer pairs.
    """
    nx_G,adj = load_graph(path)
    G = toDAG(nx_G)
    # 
    try:
        lp = nx.algorithms.dag.dag_longest_path(G)
    except nx.NetworkXUnfeasible:
        # print(f"[SKIP] {path} contains a cycle even after toDAG")
        return []
    
    

    # 
    P = nx.DiGraph()
    P.add_nodes_from(lp)
    P.add_edges_from(zip(lp, lp[1:]))
    
    if len(P.edges()) <= 2:
        # print(f"Skipping graph {path} due to insufficient nodes in longest path.")  
        return []
    # 
    n = len(P.nodes)
    k = select_small if n < 6 else select_large

    true_pairs  = sample_true_pairs(P, k)
    false_pairs = sample_false_pairs(P, k)
    out = []
    
    instruction_prompt = """"You are given a directed path as a list of successor pairs [(i, j), …] and two distinguished nodes 'a', 'b'. Each pair (i, j) indicates that node i's successor on the path is j. Your task is to determine if a precedes b on the path."""
    question_prompt = """
        Problem to Solve: Given a directed path represented by a list of successor pairs {path}, and two nodes {a}, {b}, determine whether {a} precedes {b} on the path.
        Provide a clear, step-by-step explanation of your reasoning.
        Conclude your answer with:
        ### Final Answer: True if {a} precedes {b}, otherwise ### Final Answer: False.
    """    
    _reasoning_system_prompt = "Begin by enclosing all thoughts within <thinking> tags, exploring multiple angles and approaches. Break down the solution into clear steps within <step> tags."
    
    records = []
    for s, t in true_pairs + false_pairs:
        log, result = ord_with_logs(P, s, t)
        random.seed(42)
        edges = list(P.edges())
        random.shuffle(edges)
        rec = {
            "graph_index": path,
            "source": s,
            "target": t,
            "_answer": result,
            "_response_algorithm1": log,
            "input": question_prompt.format(path=edges, a=s, b=t),
            "successor_path_length": len(P.edges()),
            "instruction_prompt": instruction_prompt,
            "system_prompt": _reasoning_system_prompt
        }
        records.append(rec)
    return records


DATA_DIR = " " ## Please specify your graph data directory here
paths = glob.glob(f"{DATA_DIR}/graph_*.json")

all_records = []
with ProcessPoolExecutor() as executor:
    for rec_list in executor.map(process_one, paths):
        if rec_list:
            all_records.extend(rec_list)

#  HuggingFace Dataset
dataset = Dataset.from_list(all_records)
shuffled = dataset.shuffle(seed=42)

#  80/20
split_idx = int(0.8 * len(shuffled))
train_ds = shuffled.select(range(split_idx))
test_ds  = shuffled.select(range(split_idx, len(shuffled)))
print(train_ds[1])
ds_dict = DatasetDict({"train": train_ds, "test": test_ds})


#
ds_dict.save_to_disk(
）
print(f"Saved ORD dataset: train={len(train_ds)} test={len(test_ds)}")
    
import pandas as pd



all_answers = [rec["_answer"] for rec in train_ds]
counts = Counter(all_answers)
print("Train `_answer` :", counts)


all_answers_test = [rec["_answer"] for rec in test_ds]
counts_test = Counter(all_answers_test)
print("Test  `_answer` :", counts_test)

all_answers = [rec["successor_path_length"] for rec in train_ds]
counts = Counter(all_answers)
print("Train `successor_path_length` :", counts)


