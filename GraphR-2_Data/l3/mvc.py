from tqdm import tqdm
from multiprocessing import Pool
import json
from networkx.readwrite import json_graph
import networkx as nx
import itertools
import glob
from datasets import Dataset, DatasetDict
import random
import numpy as np
import os
from concurrent.futures import ProcessPoolExecutor, as_completed, TimeoutError

def load_graph(graph_path):
    with open(graph_path, "r") as f:
        graph_data = json.load(f)
    freebase_graph = json_graph.node_link_graph(graph_data)
    dirct_graph = nx.to_dict_of_lists(freebase_graph)
    return freebase_graph, dirct_graph


def find_min_vertex_cover_with_log(G):
    logs = []

    def log(msg):
        logs.append(msg)
    log("<thinking>A minimum vertex cover is exactly the complement of a maximum independent set. Finding a maximum clique in the complement graph gives that independent set, and removing its vertices yields the minimum vertex cover.</thinking>")
    # 1. Compute the complement graph
    log("<thinking>Step 1: Compute the complement graph (nodes same, edges = non-edges of G).</thinking>")
    CG = nx.complement(G)
    log(f"<step>Complement graph: {CG.number_of_nodes()} nodes, {CG.number_of_edges()} edges.</step>")

    # 2. Enumerate all maximal cliques in the complement (i.e. maximal independent sets in G)
    log("<thinking>Step 2: Enumerate all maximal cliques in the complement graph (all maximal independent sets in G).</thinking>")
    cliques = list(nx.find_cliques(CG))
    log(f"<step>Found {len(cliques)} maximal cliques in the complement graph.</step>")

    # 3. Identify the maximum clique size
    max_size = max(len(c) for c in cliques)
    log(f"<thinking>Step 3: Identify maximum clique size = {max_size}.</thinking>")
    max_cliques = [c for c in cliques if len(c) == max_size]
    log(f"<step>There are {len(max_cliques)} cliques of size {max_size}.</step>")

    # 4. Convert each maximum clique (independent set in G) into a minimum vertex cover
    log("<thinking>Step 4: For each maximum clique (independent set in G), take its complement to get a minimum vertex cover.</thinking>")
    V = set(G.nodes())
    all_covers = []
    for ind_set in max_cliques:
        mvc = V - set(ind_set)
        all_covers.append(mvc)

    # 5. Log one example to illustrate the process
    example_ind = max_cliques[0]
    example_cover = V - set(example_ind)
    log(f"<step>Example: independent set: {example_ind} -> cover: {sorted(example_cover)}</step>")

    # 6. Final answer
    # Note: JSON-serializing sorted lists for readability

 
    return all_covers, len(all_covers[0]),"\n".join(logs)


def process_graph(graph_path):
    G, _ = load_graph(graph_path)
    G_und = nx.to_undirected(G)
    # log_file_path = graph_path.replace('.json', '_vc_log.txt')

    min_covers, cover_num,logs = find_min_vertex_cover_with_log(G_und)

    if min_covers:
        instruction_prompt = (
        "Task: minimum vertex covers, NP-hard optimization problem. \n You are given an undirected graph G=(V,E) represented by edge pairs (i, j), and a positive integer k. "
        "Your task is to find all minimum vertex covers of G. "
        "A vertex cover is a subset V' of V such that every edge has at least one endpoint in V'. "
        "Return all minimum vertex covers."
        )

        question_prompt = (
            "Problem to Solve: Given an undirected graph with edges {graph}, find all minimum vertex covers. "
            "Provide a clear, step-by-step explanation of your reasoning.  Conclude your answer by listing all minimum vertex covers in the format  '##Final Answer: [[i, j,...], ...]' on the last line."
        )

        _reasoning_system_prompt = "Begin by enclosing all reasoning steps within <thinking> tags, exploring multiple angles and approaches. Break down the solution into clear steps within <step> tags."
        edges = list(G_und.edges())
        random.shuffle(edges)
        input_str = question_prompt.format(graph=json.dumps(edges))
        
        serialized = [sorted(list(c)) for c in min_covers]
        logs = logs + f"##Final Answer: {json.dumps(serialized, ensure_ascii=False)}"
        return [
            {
                "graph_index": graph_path,
                "_answer": str(min_covers),
                "_response_algorithm1": logs,
                "input": input_str,
                "instruction_prompt": instruction_prompt,
                "system_prompt": _reasoning_system_prompt,
                "task": "minimum vertex cover",
            }
        ]
    else:
        print(f"No vertex cover found for {graph_path}.")
        return []

def process_graph_desicion(graph_path):
    n_pos=3
    n_neg=3
    
    G, _ = load_graph(graph_path)
    G_und = nx.to_undirected(G)

    min_covers, min_size, logs = find_min_vertex_cover_with_log(G_und)
    edges = list(G_und.edges())
    random.shuffle(edges)
    V = list(G_und.nodes())

    instruction_prompt = (
        "Task: minimum vertex covers task, NP-complete decision problem. \n You are given an undirected graph G=(V,E) represented by edge pairs (i, j), and a positive integer k. "
        "Your task is to determine whether G has a vertex cover of size at most k. "
        "A vertex cover is a subset V' of V such that every edge has at least one endpoint in V'. "
        "Return True if such a vertex cover exists, otherwise return False."
    )

    question_prompt = (
        "Problem to Solve: Given an undirected graph with edges {graph} and an integer k={k}, "
        "determine if there exists a vertex cover of size at most k. "
        "Provide a clear, step-by-step explanation of your reasoning.  "
        "\n Conclude your answer in the formate '##Final Answer: True' or '##Final Answer: False' on the last line."
    )

    _reasoning_system_prompt = "Begin by enclosing all reasoning steps within <thinking> tags, exploring multiple angles and approaches. Break down the solution into clear steps within <step> tags."


    results = []
    N = len(V)
    # Positive ks: k >= min_size
    if min_size <= N:
        ks_true = list(range(min_size, N+1))
        random.shuffle(ks_true)
        ks_true = ks_true[:n_pos] if len(ks_true) >= n_pos else ks_true
    else:
        ks_true = []

    # Negative ks: k < min_size
    if min_size > 0:
        ks_false = list(range(0, min_size))
        random.shuffle(ks_false)
        ks_false = ks_false[:n_neg] if len(ks_false) >= n_neg else ks_false
    else:
        ks_false = []

    # For each sampled k, build a record
    for k in ks_true + ks_false:
        answer = (k >= min_size)
        serialized = [sorted(list(c)) for c in min_covers]
        logs = logs + f"All minimum vertex cover: {json.dumps(serialized, ensure_ascii=False)}"
        logs_decision = logs + f"\n<step>Minimum vertex cover size is {min_size}, k={k}. </step>\n" \
            f"## Final Answer: {'True' if answer else 'False'}"
        input_str = question_prompt.format(graph=json.dumps(edges), k=k)

        results.append({
            "graph_index": graph_path,
            "_answer": str(answer),
            "_response_algorithm1": logs_decision,
            "input": input_str,
            "instruction_prompt": instruction_prompt,
            "system_prompt": _reasoning_system_prompt,
            "task": "vertex cover decision",
        })
    return results

if __name__ == "__main__":
    DATA_DIR = ""
    paths = glob.glob(f"{DATA_DIR}/graphs_*.json")
    exclude_graphs = {
    "graphs_708.json", "graphs_4196.json", "graphs_2178.json", "graphs_1971.json",
    "graphs_3408.json", "graphs_827.json", "graphs_261.json", "graphs_685.json",
    "graphs_3781.json", "graphs_1128.json", "graphs_1619.json"
    } ### graphs with more than 250 nodes

    paths = [
        p for p in glob.glob(f"{DATA_DIR}/graphs_*.json")
        if os.path.basename(p) not in exclude_graphs
    ]   
    # with Pool() as pool:
    #     batched = list(tqdm(pool.imap_unordered(process_graph, paths), total=len(paths)))

    batched = []
    with ProcessPoolExecutor() as executor:
        futures = {executor.submit(process_graph, p): p for p in paths}
        for future in tqdm(as_completed(futures), total=len(futures)):
            path = futures[future]
            try:
                res = future.result(timeout=600)  # 
                if res:  # null list
                    batched.append(res)
            except TimeoutError:
                print(f"Timeout: {path} skipped.")
            except Exception as e:
                print(f"Error in {path}: {e}")
    
    all_records = [rec for batch in batched for rec in batch]
    dataset = Dataset.from_list(all_records)
    shuffled_ds = dataset.shuffle(seed=42)

    # Compute statistics of input+output lengths
    def statistics(records):
        lengths = [len(rec['input'] + rec['_response_algorithm1']) for rec in records]
        percentiles = [0, 25, 50, 60, 75, 85, 95]
        quantiles = np.percentile(lengths, percentiles)
        for p, v in zip(percentiles, quantiles):
            print(f"{p}th percentile: {v:.0f} characters")
    statistics(all_records)

    # Split into train/test
    split_idx = int(len(shuffled_ds) * 0.8)
    train_ds = shuffled_ds.select(range(split_idx))
    test_ds = shuffled_ds.select(range(split_idx, len(shuffled_ds)))
    print(f"train size: {len(train_ds)}, test size: {len(test_ds)}")

    dataset = DatasetDict({"train": train_ds, "test": test_ds})
    print("Saved successfully.")
