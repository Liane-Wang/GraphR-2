import logging
from networkx.readwrite import json_graph
import networkx as nx
from networkx.utils import UnionFind
import random
import json
import re
import ast 


logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s - %(name)s]  [%(levelname)s]- [%(filename)s Line:%(lineno)d] - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)

def get_logger(name: str, log_level: int = logging.INFO) -> logging.Logger:
    r"""
    Gets a standard logger with a stream hander to stdout.
    """
    logger = logging.getLogger(name)
    logger.setLevel(log_level)

    return logger

logger = get_logger(__name__)

def extract_DCD(text):
    marker = "Final Answer"
    if marker in text:
        split_result = text.split(marker, 1)[1]
    elif marker.lower() in text:
        split_result = text.split(marker.lower(), 1)[1]
    else:
        split_result = str(text.split("\n")[-5:])
        logger.warning(f"Could not find {marker}, extract the last 5 lines: {split_result}")
        logger.debug(f"Original Text: {text}")
    
    match = re.search(r'Final Answer:\s*(True|False)', text, re.IGNORECASE)
    try:
        if match:
            result = match.group(1)
        else:
            result = None
        
        if not result:
            logger.warning(f"Answer is None, extract text: {split_result}")
    except Exception as err:
        logger.error(f"Extract information error: {err}")
    return result


def extract_ORD(text):
    marker = "Final Answer"
    if marker in text:
        split_result = text.split(marker, 1)[1]
    elif marker.lower() in text:
        split_result = text.split(marker.lower(), 1)[1]
    else:
        split_result = str(text.split("\n")[-3:]) 
        logger.warning(f"Could not find {marker}, extract the last three lines: {split_result}")
        logger.debug(f"Original Text: {text}")
    
    match = re.search(r'Final Answer:\s*(True|False)', text, re.IGNORECASE)
    
    try:
        if match:
            result = match.group(1)
        else:
            result = None
            print("No Final Answer found.")
        
        if not result:
            logger.warning(f"No Final Answer found. Input text: {text}\nExtracted text: {split_result}")
    except Exception as err:
        logger.error(f"Extract information ORD error: {err}\nInput text: {text}\n")
    return result

def extract_MST(text):
    """Minimum Spanning Tree

    Args:
        text (_type_): _description_

    Returns:
        _type_: _description_
    """
    marker = "Final Answer"
    if marker in text:
        split_result = text.split(marker, 1)[1]
    elif marker.lower() in text:
        split_result = text.split(marker.lower(), 1)[1]
    else:
        split_result = str(text.split("\n")[-3:]) 
        logger.info(f"Original Text: {text}")
        logger.warning(f"Could not find {marker}, extract the last three lines: {split_result}")
        
    pattern = r"\((.*?),\s?(.*?),\s?(\d+)\)"

    matches = re.findall(pattern, split_result)
    try:
        if matches:
            edge_list = [(a.strip().replace("'","").replace('"',""), b.strip().replace("'","").replace('"',""), int(c)) for a, b, c in matches]
            logger.info(f"Extracted edges {edge_list}")
        else:
            edge_list = None

        if not edge_list:
            logger.info(f"LLM response: {text}")
            logger.warning(f"Answer is None, extract text: {split_result}")
        return edge_list
    except Exception as err:
        logger.info(f"LLM response: {text}")
        logger.warning(f"Answer is None, extract text: {split_result}")
        logger.error(f"Extract information error: {err}")
        return edge_list
    

def compare_MST(
    pred_edge_list, 
    gt_edge_list, 
    mode='strict',  # 'strict' / 'subset'
    directed=False
):
    """

    args:
        pred_edge_list: [(u, v, weight), ...]
        gt_edge_list: [(u, v, weight), ...]   
        mode: 'strict'/'subset'
        directed: if is DAG

    returns:
        bool, pred_edges, gt_edges
    """
    if directed:
        G_pred = nx.DiGraph()
        G_gt = nx.DiGraph()
    else:
        G_pred = nx.Graph()
        G_gt = nx.Graph()
    
    G_pred.add_weighted_edges_from(pred_edge_list)
    G_gt.add_weighted_edges_from(gt_edge_list)

    pred_edges = set(G_pred.edges(data='weight'))
    gt_edges = set(G_gt.edges(data='weight'))

    if mode == 'strict':
        result = pred_edges == gt_edges
    elif mode == 'subset':
        result = pred_edges.issubset(gt_edges)
    else:
        raise ValueError("Mode can only be 'strict' or 'subset'")

    return result


def evaluate_mst(gt_edge_list, pred_edge_list):
    """
    Evaluate the generated MST edges against the original graph. [(i,j,weight),(),...] 
    **only extract nodes from answer, similar to the original graph**
    
    Params:
    gt_edge_list: _answer
    pred_edge_list: llm response edges
    """

    G_gt = nx.Graph()
    G_gt.add_weighted_edges_from(gt_edge_list)
    
    T = nx.Graph()
    T.add_nodes_from(G_gt.nodes)
    for u, v,_ in pred_edge_list:
        try:
            w = G_gt[u][v]['weight']
        except KeyError:
            raise ValueError(f"Edge ({u} | {v}) is not in the original graph G")
        T.add_edge(u, v, weight=w)

    if not (nx.is_tree(T) and set(T.nodes)==set(G_gt.nodes)):
        logger.warning("❌ This is not a valid spanning tree (either wrong number of edges or not connected)")
        return False 

    w_T   = sum(d['weight'] for _,_,d in T.edges(data=True))

    MST0  = nx.minimum_spanning_tree(G_gt, weight='weight')
    w_mst = sum(d['weight'] for _,_,d in MST0.edges(data=True))

    if w_T == w_mst:
        return True
    else:
        logger.warning("❌ Weights are not equal. T is not a minimum spanning tree, or there exists a lighter solution in G")
        return False
    

def extract_SSSP(text):
    """
    Extract Final Answer JSON/dictionary content from text (automatically compatible with markdown code blocks and single/multi-line modes).
    """
    # Priority: find content in markdown code blocks immediately following "### Final Answer"
    code_block_pattern = r"Final Answer[：:]*\s*```python\s*({.*?})\s*```"
    match = re.search(code_block_pattern, text, re.DOTALL)
    if not match:
        # Find markdown code blocks (without python marker)
        code_block_pattern2 = r"Final Answer[：:]*\s*```[\w]*\s*({.*?})\s*```"
        match = re.search(code_block_pattern2, text, re.DOTALL)

    if not match:
        # Compatible with Final Answer: { ... } single line or multi-line
        pattern_multiline = r"Final Answer[：:]*\s*({[\s\S]*?})\s*(?:$|\n)"
        match = re.search(pattern_multiline, text, re.DOTALL)

    dict_str = None
    if match:
        dict_str = match.group(1)
    else:
        logger.warning("No Final Answer dictionary block found, trying fallback to last code block")
        # Fallback: last {...} code block
        all_braces = re.findall(r"{[\s\S]*?}", text)
        if all_braces:
            dict_str = all_braces[-1]

    try:
        if dict_str:
            dict_str = dict_str.strip()
            data = ast.literal_eval(dict_str)
            json_str = json.dumps(data, ensure_ascii=False, indent=4)
            logger.warning("Extracted and converted to JSON:")
            logger.warning(json_str)
        else:
            json_str = None
            logger.warning("No Final Answer dictionary found")
            logger.warning(f"Answer is None")
            
        return json_str
    except Exception as err:
        logger.error(f"Extract information error: {err}")
        return None
    

def evaluate_SSSP(pred_dict, gt_dict):
    """
    Return SSSP node accuracy and detailed comparison
    """
    def ensure_dict(obj):
        if isinstance(obj, str):
            return json.loads(obj)
        return obj
    
    pred_dict = ensure_dict(pred_dict)
    gt_dict = ensure_dict(gt_dict)
    
    right_nodes = []
    wrong_nodes = []
    for node in pred_dict:
        if node in gt_dict and pred_dict[node] == gt_dict[node]:
            right_nodes.append(node)
        else:
            wrong_nodes.append(node)
    
    right_count = len(right_nodes)
    wrong_count = len(wrong_nodes)
    total = len(gt_dict)
    accuracy = right_count / total if total else 0

    # Detailed error comparison
    wrong_details = [
        {
            "node": node,
            "pred_distance": pred_dict[node],
            "gt_distance": gt_dict.get(node, None)
        }
        for node in wrong_nodes
    ]
    logger.warning(f"Wrong details: {wrong_details}")
    logger.info(f"Total nodes: {total}")
    logger.info(f"Predicted nodes: {len(pred_dict)}")
    logger.info(f"Correctly predicted nodes: {right_count}")
    logger.info(f"Incorrectly predicted nodes: {wrong_count}")
    logger.info(f"Prediction/Total nodes accuracy: {accuracy:.2%}")

    if wrong_details:
        logger.info("Wrong node details:")
        for detail in wrong_details:
            logger.info(f"Node: {detail['node']}, Predicted distance: {detail['pred_distance']}, Ground truth distance: {detail['gt_distance']}")
    else:
        logger.info("All predicted node distances are correct.")
    
    return {
        "accuracy": accuracy,
        "pred_right_count": right_count,
        "pred_wrong_count": wrong_count,
        "ground_truth_count": total,
        "wrong_details": wrong_details,
    }


# L3
def extract_MC(text):
    marker = "Final Answer"
    # Case-insensitive search for all matching positions
    matches = list(re.finditer(marker, text, re.IGNORECASE))

    if matches:
        last_match = matches[-1]
        start_idx = last_match.end()  # Get position after the "last Final Answer"
        split_result = text[start_idx:].strip()
    else:
        # Fallback strategy: take last 3 lines
        split_result = "\n".join(text.strip().split("\n")[-3:])
        logger.warning(f"Could not find '{marker}' keyword. Using last 3 lines instead:\n{split_result}")
        logger.debug(f"Original Text:\n{text}")
    
    patterns = [
        r"[：:]?\s*(\[\[[\"\']?.*?\]\])",   # Regular multi-line
        r"[：:]?\s*```python\s*(\[\[.*?\]\])\s*```",      # Markdown + python
        r"[：:]?\s*```[\w]*\s*(\[\[.*?\]\])\s*```",       # Markdown without marker
        r"```python\s*(\[\[.*?\]\])\s*```",       # Lowercase hint + markdown
    ]

    list_str = None
    for idx, pat in enumerate(patterns):
        match = re.search(pat, split_result, re.DOTALL | re.IGNORECASE)
        if match:
            logger.info(f"Match pattern: {idx}")
            list_str = match.group(1).strip()
            break

    if not list_str:
        logger.warning("No Final Answer nested list found, trying fallback matching")
        all_lists = re.findall(r"\[\[.*?\]\]", split_result, re.DOTALL)
        if all_lists:
            list_str = all_lists[-1]
    try:
        if list_str:
            result = ast.literal_eval(list_str)
            return result  
        else:
            logger.warning(f"Split result: {split_result}")
            logger.warning("No valid structure extracted")
            return None
    except Exception as e:
        logger.error(f"Error parsing Final Answer: {e}")
        return None


def evaluate_MC(response, ground_truth):
    """
    Evaluate how many maximum cliques in response match exactly with ground_truth

    Parameters:
        ground_truth: List[List[str]], true maximum cliques, each is a node list
        response: List[List[str]], model-generated maximum clique predictions

    Returns:
        acc: float, accuracy = hit clique count / total response count
        hit_count: int, hit count
        total: int, total prediction count
    """
    if isinstance(ground_truth, str):
        ground_truth = ast.literal_eval(ground_truth) 
    
    if not response:
        return {
            "correct_number": 0,
            "ground_truth_number": 0,
            "llm_number": 0,
            "details": "LLM extract response is None",
        }
    
    # Use frozenset for deduplication and easy comparison
    gt_sets = set(frozenset(clique) for clique in ground_truth)
    res_sets = set(frozenset(clique) for clique in response)

    hit_sets = res_sets.intersection(gt_sets)
    hit_count = len(hit_sets)
    llm_total = len(res_sets)
    ground_truth_count = len(gt_sets)

    acc = hit_count / llm_total if llm_total > 0 else 0.0
    
    return {
        "correct_number": hit_count,
        "ground_truth_number": ground_truth_count,
        "llm_number": llm_total,
        "details": "",
    }


def extract_MVC(text):
    marker = "Final Answer"
    # Case-insensitive search for all matching positions
    matches = list(re.finditer(marker, text, re.IGNORECASE))

    if matches:
        last_match = matches[-1]
        start_idx = last_match.end()  # Get position after the "last Final Answer"
        split_result = text[start_idx:].strip()
    else:
        # Fallback strategy: take last 3 lines
        split_result = "\n".join(text.strip().split("\n")[-3:])
        logger.warning(f"Could not find '{marker}' keyword. Using last 3 lines instead:\n{split_result}")
        logger.debug(f"Original Text:\n{text}")

    split_result = re.sub(r'\[{3,}', '[[' , split_result)
    split_result = re.sub(r'\]{3,}', ']]', split_result)
    
    patterns = [
        r"[：:]?\s*(\[\[[\"\']?.*?\]\])",   # Regular multi-line
        r"[：:]?\s*```python\s*(\[\[.*?\]\])\s*```",      # Markdown + python
        r"[：:]?\s*```[\w]*\s*(\[\[.*?\]\])\s*```",       # Markdown without marker
        r"```python\s*(\[\[.*?\]\])\s*```",       # Lowercase hint + markdown
    ]

    list_str = None
    for idx, pat in enumerate(patterns):
        match = re.search(pat, split_result, re.DOTALL | re.IGNORECASE)
        if match:
            logger.info(f"Match pattern: {idx}")
            list_str = match.group(1).strip()
            break

    if not list_str:
        logger.warning("No Final Answer nested list found, trying fallback matching")
        all_lists = re.findall(r"\[\[.*?\]\]", split_result, re.DOTALL)
        if all_lists:
            list_str = all_lists[-1]
    try:
        if list_str:
            result = ast.literal_eval(list_str)
            return result
        else:
            logger.warning(f"Split result: {split_result}")
            logger.warning("No valid structure extracted")
            return None
    except Exception as e:
        print("list_str:", list_str)
        logger.error(f"Error parsing Final Answer: {e}")
        return None


def evaluate_MVC(response, ground_truth):
    """
    Evaluate Minimum Vertex Cover accuracy:
    - If a set in response completely equals any set in ground_truth, count as hit.

    Parameters:
        ground_truth: List[List[str]]
        response: List[List[str]]

    Returns:
        dict with counts
    """
    if isinstance(ground_truth, str):
        ground_truth = ast.literal_eval(ground_truth) 
        
    if not response:
        return {
            "correct_number": 0,
            "ground_truth_number": 0,
            "llm_number": 0,
            "details": "LLM extract response is None",
        }
        
    # Convert each set in ground_truth and response to set type for easy comparison
    gt_sets = set(frozenset(g) for g in ground_truth)
    res_sets = set(frozenset(r) for r in response)

    correct_sets = res_sets & gt_sets  # Intersection
    correct_count = len(correct_sets)

    return {
        "llm_number": len(res_sets),
        "ground_truth_number": len(gt_sets),
        "correct_number": correct_count,
        "details": "",
    }