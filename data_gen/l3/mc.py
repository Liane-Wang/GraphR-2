from tqdm import tqdm
from multiprocessing import Pool
import json
from networkx.readwrite import json_graph
import networkx as nx
from networkx.utils import UnionFind
import glob
from datasets import load_from_disk, DatasetDict,Dataset
import random
import numpy as np

def load_graph(graph_path):
    with open(graph_path, "r") as f:
        graph_data = json.load(f)

    # Reconstruct the graph
    freebase_graph = json_graph.node_link_graph(graph_data)
    dirct_graph= nx.to_dict_of_lists(freebase_graph)
    return freebase_graph, dirct_graph


def find_longest_clique_with_log3(G):
    ## Maximum Clique problem
    adj = {u: {v for v in G[u] if v != u} for u in G}
    all_cliques = []

    #Bron-Kerbosch
    def collect_cliques(R, P, X):
        if not P and not X: 
            all_cliques.append(list(R))
            return
        pivot_candidates = P.union(X) #
        if pivot_candidates:
            pivot = max(pivot_candidates, key=lambda u: len(P & adj[u])) # 
            explore = P - adj[pivot]
        else:
            explore = P
        for v in list(explore):
            collect_cliques(R | {v}, P & adj[v], X & adj[v])
            P.remove(v)
            X.add(v)

    collect_cliques(set(), set(adj.keys()), set())

    max_len = max(len(c) for c in all_cliques)
    longest_set = [c for c in all_cliques if len(c) == max_len]
    longest = longest_set[0] if longest_set else []

    logs = []
    found_path = []

    def log(msg):
        logs.append(msg)

    def bron_kerbosch_log(R, P, X, depth):
        if found_path:  
            return
        if not P and not X:
            if sorted(list(R)) == sorted(longest):
                log(f"<step>Current group is maximal (P and X are empty).</step>")
                found_path.append(list(R))
            return
        pivot_candidates = P.union(X)
        if pivot_candidates:
            pivot = max(pivot_candidates, key=lambda u: len(P & adj[u]))
            log(f"<step>[D{depth}] Select pivot from P: {pivot}. Explore nodes which are not connected to the pivot.</step>")
            explore = P - adj[pivot] 
        else:
            log(f"<step>[D{depth}] No pivot; use all candidates.</step>")
            explore = P
        
        
        for v in list(explore):
            R_new = R | {v}
            if depth >=1:
                log(f"<step>[D{depth}] Add node {v}: {list(R_new)}</step>")
            if set(longest).issuperset(R_new):
                bron_kerbosch_log(R_new, P & adj[v], X & adj[v], depth + 1)
            if found_path:
                break  
            P.remove(v)
            X.add(v)
            if depth >=1:
                log(f"<step>[D{depth}] Remove the node from P and add it to X. </step>")
            
    log("<thinking>A maximum clique is a clique with the largest number of nodes. Initiating the Bron–Kerbosch algorithm to enumerate all maximal cliques. Initialize R: group, P: candidates, X: exclusions.</thinking>")
    log("<thinking>At each recursion, a pivot is chosen to reduce branches. The algorithm tries to expand the group with each possible node and records maximal cliques when neither candidates nor exclusions remain.</thinking>")
    bron_kerbosch_log(set(), set(adj.keys()), set(), 0)
    log("<step>Find a clique: {}</step>".format(longest))
    log("<thinking>Continues to find other cliques and select the cliques with largest size.</thinking>")
    
    
    return longest_set, "\n".join(logs)




# G,_ = load_graph(paths[0])
# G_und = nx.to_undirected(G)

def process_graph(graph_path):
    graph, _ = load_graph(graph_path)
    freebase_undirected_graph = nx.to_undirected(graph)
    
    log_file_path = graph_path.replace('.json', '_log.txt')
    longest_cliques, logs = find_longest_clique_with_log3(freebase_undirected_graph)
    
    ## Evaluation with NetworkX
    cliques = list(nx.find_cliques(freebase_undirected_graph))
    max_len = max(len(c) for c in cliques)
    nxmax_cliques = [c for c in cliques if len(c) == max_len]
    max_sets = [set(c) for c in nxmax_cliques]
    
    longest_set_set = set(frozenset(s) for s in longest_cliques)
    max_set_set = set(frozenset(s) for s in max_sets)
    
    
    if longest_set_set == max_set_set:
        
        instruction_prompt = """
        Task: maximum clique, NP-hard optimization problem. \n You are given an undirected graph represented by edges, 
        where each edge is defined as a pair (i, j), indicating a connection between nodes i and j. 
        Your task is to find all maximum cliques in the graph. 
        A maximum clique is a clique with the largest possible number of vertices. """
        question_prompt = """\nProblem to Solve: Given an undirected graph: {graph}, find all maximum cliques in the graph. \n Provide a clear, step-by-step explanation of your reasoning.  Conclude your answer by listing all maximum cliques in the format '##Final Answer: [[i, j, ...], [i,k,...]...]' on the last line."""
        _reasoning_system_prompt = "Begin by enclosing all reasoning steps within <thinking> tags, exploring multiple angles and approaches. Break down the solution into clear steps within <step> tags."
        edges = list(freebase_undirected_graph.edges())
        random.shuffle(edges)
        ## Prepare the input for the datasets
        input = f"Given a graph with nodes and edges, find the longest maximal clique. The graph is represented as: {json.dumps(json_graph.node_link_data(freebase_undirected_graph))}."
        logs = logs + f"##Final Answer: {json.dumps(longest_cliques, ensure_ascii=False)}"
        return [
            {
                "graph_index": graph_path,
                "_answer": str(longest_cliques),
                "_response_algorithm1": logs,
                "input": question_prompt.format(graph=json.dumps(edges)),
                "instruction_prompt": instruction_prompt,
                "system_prompt": _reasoning_system_prompt,
                "task": "maximum clique",
            }
        ]
    else:
        print("The generated mc is not valid.")
        return []
    
def process_graph_desicion(graph_path):
    n_pos=3
    n_neg=3
    graph, _ = load_graph(graph_path)
    G = nx.to_undirected(graph)
    
    longest_cliques, logs = find_longest_clique_with_log3(G)
    longest_set_set = set(frozenset(s) for s in longest_cliques)

    cliques = list(nx.find_cliques(G))
    max_len = max(len(c) for c in cliques)
    nxmax_cliques = [c for c in cliques if len(c) == max_len]
    max_sets = [set(c) for c in nxmax_cliques]
    
    max_set_set = set(frozenset(s) for s in max_sets)
    if longest_set_set != max_set_set:
        print(f"skip {graph_path}: inconsistent max cliques")
        return []
    
    # ===== prompts =====
    instruction_prompt = (
        "Task: maximum clique, NP-complete decision problem. \n You are given an undirected graph G=(V,E) represented by edge pairs (i, j), and a positive integer k. "
        "Your task is to determine whether G has a clique of size exactly k. "
        "A clique is a subset of V such that every pair of nodes in the subset are connected by an edge. "
        "Return True if such a clique exists, otherwise return False."
    )

    question_prompt = (
        "Problem to Solve: Given an undirected graph with edges {graph} and an integer k={k}, "
        "determine if there exists a clique of size exactly k.\n "
        "Provide a clear, step-by-step explanation of your reasoning. Conclude your answer in the format '##Final Answer: True' or '##Final Answer: False' on the last line."
    )

    _reasoning_system_prompt = "Begin by enclosing all reasoning steps within <thinking> tags, exploring multiple angles and approaches. Break down the solution into clear steps within <step> tags."


    edges = list(G.edges())
    random.shuffle(edges)
    N = len(G.nodes())
    results = []
    
    # True
    ks_true = list(range(2, max_len + 1))
    random.shuffle(ks_true)
    ks_true = ks_true[:n_pos] if len(ks_true) >= n_pos else ks_true

    ks_false = list(range(max_len + 1, N + 1))
    random.shuffle(ks_false)
    ks_false = ks_false[:n_neg] if len(ks_false) >= n_neg else ks_false

    for k in ks_true + ks_false:
        answer = (k <= max_len)
        logs = logs + f"Maximum cliques: {json.dumps(longest_cliques, ensure_ascii=False)}"

        logs_decision = logs + f"\n<step>Maximum clique size is {max_len}, k={k}.</step>\n" \
            f"## Final Answer: {'True' if answer else 'False'}"
        input_str = question_prompt.format(graph=json.dumps(edges), k=k)

        results.append({
            "graph_index": graph_path,
            "_answer": str(answer),
            "_response_algorithm1": logs_decision,
            "input": input_str,
            "instruction_prompt": instruction_prompt,
            "system_prompt": _reasoning_system_prompt,
            "task": "maximum clique decision",
        })
    return results


if __name__ == "__main__":
    DATA_DIR = "datasets/short_graphs/"
    paths = glob.glob(f"{DATA_DIR}/graphs_*.json")
    
    # paths = paths[:20]
    with Pool() as pool:
        batched = list(tqdm(pool.imap_unordered(process_graph, paths), total=len(paths)))

    all_records = [rec for batch in batched for rec in batch]
    dataset = Dataset.from_list(all_records)
    shuffled_ds = dataset.shuffle(seed=42)
    
    
    def statistics(all_records):
       
        lengths = [len(rec["input"] + rec["_response_algorithm1"]) for rec in all_records]
        import numpy as np

        percentiles = [0, 25, 50,60, 75, 85,95]            
        quantile_values = np.percentile(lengths, percentiles)
     
        for p, v in zip(percentiles, quantile_values):
            print(f"{p}th percentile: {v:.0f} characters")
            
    statistics(all_records)
    # 2) 
    split_idx = int(len(shuffled_ds) * 0.8)   # 80%  train

    # 3) 
    train_ds = shuffled_ds.select(range(split_idx))          # 0 .. split_idx-1
    test_ds  = shuffled_ds.select(range(split_idx, len(shuffled_ds)))  # split_idx .. end

    print(f"train : {len(train_ds)}, test : {len(test_ds)}")
    dataset = DatasetDict({"train": train_ds,"test":test_ds})

    
   