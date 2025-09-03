import logging
from networkx.readwrite import json_graph
import networkx as nx
from networkx.utils import UnionFind
import json
import re
import ast

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s - %(name)s] - [%(levelname)s]- [%(filename)s %(funcName)s Line:%(lineno)d] - %(message)s",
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

def extract_Decision(text):
    marker = "Final Answer"
    # Prefer splitting by the explicit marker
    if marker in text:
        split_result = text.split(marker, 1)[1]
    elif marker.lower() in text:
        split_result = text.split(marker.lower(), 1)[1]
    else:
        try:
            # If the marker is not found, fall back to the last 5 lines
            split_result = "\n".join(text.splitlines()[-5:])
            logger.warning(f"Could not find '{marker}', extract the last 5 lines: {split_result}")
            logger.debug(f"Original Text: {text}")
        except Exception as err:
            logger.error(f"Error extracting last 5 lines: {err}")
            split_result = text
            logger.debug(f"Original Text: {text}")

    # Use findall to match all occurrences and take the last one
    pattern = r'[:：]?\s*(True|False|yes|no)'
    matches = re.findall(pattern, text, re.IGNORECASE)
    if matches:
        result = matches[-1]
    else:
        logger.warning(f"No match found for pattern '{pattern}', extracted text: {split_result}")
        return None

    # Optional: normalize the answer (e.g., casing)
    return result.strip()


def extract_ORD(text):
    marker = "Final Answer"
    if marker in text:
        split_result = text.split(marker, 1)[1]
    elif marker.lower() in text:
        split_result = text.split(marker.lower(), 1)[1]
    else:
        split_result = str(text.split("\n")[-3:])  # Take the last 3 lines
        logger.warning(f"Could not find {marker} , extract the last Three lines:{split_result}")
        logger.debug(f"Original Text:{text}")
    
    match = re.search(r'Final Answer:\s*(True|False|yes|no)', text, re.IGNORECASE)
    
    try:
        if match:
            result = match.group(1)
        else:
            result = None
            print("No Final Answer found.")
        
        if not result:
            logger.warning(f"No Final Answer found. Input text:{text}\n Extracted text:{split_result}")
    except Exception as err:
        logger.error(f"Extract infomation ORD error:{err}\nInput text:{text}\n")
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
        split_result = str(text.split("\n")[-3:])  # Take the last 3 lines
        logger.info(f"Original Text:{text}")
        logger.warning(f"Could not find {marker} , extract the last Three lines:{split_result}")
        
    pattern = r"\((.*?),\s?(.*?),\s?(\d+)\)"

    matches = re.findall(pattern, split_result)
    try:
        if matches:
            edge_list = [(a.strip().replace("'","").replace('"',""), b.strip().replace("'","").replace('"',""), int(c)) for a, b, c in matches]
            logger.info(f"extracted edge list:{edge_list}")
        else:
            edge_list = None

        if not edge_list:
            logger.info(f"llm response:{text}")
            logger.warning(f"answer is None , extract text:{split_result}")
        return edge_list
    except Exception as err:
        logger.info(f"llm response:{text}")
        logger.warning(f"answer is None , extract text:{split_result}")
        logger.error(f"extract infomation error:{err}")
        return edge_list
    

def compare_MST(
    pred_edge_list, 
    gt_edge_list, 
    mode='strict',  # 'strict' or 'subset'
    directed=False
):
    """
    Compare equality or subset relation between predicted edge set and ground-truth edge set.

    Args:
        pred_edge_list: [(u, v, weight), ...] predicted edges
        gt_edge_list: [(u, v, weight), ...]   ground-truth edges
        mode: 'strict' (exact match) or 'subset' (pred is subset of gt)
        directed: whether to treat graph as directed

    Returns:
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
        raise ValueError("mode must be 'strict' or 'subset'")

    return result


def evaluate_mst(gt_edge_list, pred_edge_list):
    """
    Evaluate the generated MST edges against the original graph. [(i,j,weight),(),...] 
    **only extract nodes from answer, similar to the original graph**
    
    Params:
    gt_edge_list: _answer
    pred_edge_list: llm response edges
    """

    try:
        G_gt = nx.Graph()
        G_gt.add_weighted_edges_from(gt_edge_list)
        
        T = nx.Graph()
        T.add_nodes_from(G_gt.nodes)
        for u, v,_ in pred_edge_list:
            # If edge exists in G, copy its weight; otherwise raise
            try:
                w = G_gt[u][v]['weight']
            except KeyError:
                raise ValueError(f"The edge ({u} / {v}) is not in the original graph G")
            T.add_edge(u, v, weight=w)

        # 2. Validate spanning tree property
        if not (nx.is_tree(T) and set(T.nodes)==set(G_gt.nodes)):
            logger.warning("This is not a legal spanning tree (either the number of edges is incorrect or it is not connected)")
            return False 

        # 3. Compare total weights
        w_T   = sum(d['weight'] for _,_,d in T.edges(data=True))
        # Choose one MST
        MST0  = nx.minimum_spanning_tree(G_gt, weight='weight')
        w_mst = sum(d['weight'] for _,_,d in MST0.edges(data=True))

        if w_T == w_mst:
            return True
        else:
            logger.warning("The weights are unequal. T is not the minimum spanning tree, or there exists a lighter solution in G")
            return False
        
    except Exception as err:
        logger.error(f"Extract error:{err}")
        return None
        

def extract_SSSP(text):
    """
    Extract the JSON/dict content after 'Final Answer' from text.
    Automatically supports markdown code blocks and single/multi-line cases.
    """
    
    marker = "Final Answer"
    if marker in text:
        split_result = text.split(marker, 1)[1]
    elif marker.lower() in text:
        split_result = text.split(marker.lower(), 1)[1]
    else:
        split_result = str(text.split("\n")[-3:])  # Take the last 3 lines
        logger.info(f"Original Text:{text}")
        logger.warning(f"Could not find {marker} , extract the last Three lines:{split_result}")
    
    # { ... } single-line or multi-line
    code_block_pattern = r"[：:]?\s*({[\s\S]*?})\s*(?:$|\n)"
    match = re.findall(code_block_pattern, split_result, re.DOTALL)
    
    if not match:
        # Try markdown code block (without python tag)
        code_block_pattern2 = r"[：:]*\s*```[\w]*\s*({.*?})\s*```"
        match = re.findall(code_block_pattern2, split_result, re.DOTALL)

    if not match:
        pattern_multiline = r"[：:]*\s*```python\s*({.*?})\s*```"
        match = re.findall(pattern_multiline, split_result, re.DOTALL)

    dict_str = None
    if match:
        dict_str = match[-1]
    else:
        logger.warning("Final Answer dict block not found, fallback to the last code block with braces")
        # Fallback: last {...} block
        all_braces = re.findall(r"{[\s\S]*?}", text)
        if all_braces:
            dict_str = all_braces[-1]

    try:
        if dict_str:
            dict_str = dict_str.strip()
            data = ast.literal_eval(dict_str)
            json_str = json.dumps(data, ensure_ascii=False, indent=4)
            logger.warning("Changed to JSON：")
            logger.warning(json_str)
        else:
            json_str = None
            logger.warning("not find Final Answer")
            logger.warning(f"answer is None")
            
        return json_str
    except Exception as err:
        logger.error(f"extract infomation error: {err}")
        return None
    

def evaluate_SSSP(pred_dict, gt_dict):
    """
    Return SSSP node-level accuracy and detailed comparison.
    """
    def ensure_dict(obj):
        if isinstance(obj, str):
            return json.loads(obj)
        return obj
    
    if not pred_dict:
        return {
            "accuracy": 0,
            "pred_right_count": 0,
            "pred_wrong_count": 0,
            "ground_truth_count": 0,
            "wrong_details": 0,
            "extract_ok": False
        }
    
    try:
        gt_dict = ensure_dict(gt_dict)
        total = len(gt_dict)
        
        pred_dict = ensure_dict(pred_dict)
        
        right_nodes = []
        wrong_nodes = []
        for node in pred_dict:
            if node in gt_dict and pred_dict[node] == gt_dict[node]:
                right_nodes.append(node)
            else:
                wrong_nodes.append(node)
        
        right_count = len(right_nodes)
        wrong_count = len(wrong_nodes)
        accuracy = right_count / total if total else 0

        # Detailed mismatch list
        wrong_details = [
            {
                "node": node,
                "pred_distance": pred_dict[node],
                "gt_distance": gt_dict.get(node, None)
            }
            for node in wrong_nodes
        ]
        logger.warning(f"wrong_details:{wrong_details}")

        if wrong_details:
            logger.info("Details of the erroneous node:")
            for detail in wrong_details:
                logger.info(f"node: {detail['node']}, Predicted distance: {detail['pred_distance']}, Standard distance: {detail['gt_distance']}")
        else:
            logger.info("The distances of all the predicted nodes are correct.")
        
        return {
            "accuracy": accuracy,
            "pred_right_count": right_count,
            "pred_wrong_count": wrong_count,
            "ground_truth_count": total,
            "wrong_details": wrong_details,
            "extract_ok": True,
        }
    except Exception as err:
        logger.error(err)
        return {
            "accuracy": 0,
            "pred_right_count": 0,
            "pred_wrong_count": 0,
            "ground_truth_count": total,
            "wrong_details": 0,
            "extract_ok": False,
        }

# L3
def extract_MC(text):
    """
    Extract a nested list (e.g., for Maximum Clique) after 'Final Answer'.
    Automatically supports markdown/non-markdown blocks.
    """
    marker = "Final Answer"
    # Case-insensitive search for all matches
    matches = list(re.finditer(marker, text, re.IGNORECASE))

    if len(matches) >= 2:
        # Take the second-to-last match
        second_last = matches[-2]
        start_idx = second_last.end()
        split_result = text[start_idx:].strip()

    elif matches:
        # Only one match: take the content after the last match
        last = matches[-1]
        start_idx = last.end()
        split_result = text[start_idx:].strip()
    else:
        # Fallback: last 5 lines
        split_result = "\n".join(text.strip().split("\n")[-5:])
        logger.warning(f"Could not find '{marker}' keyword. Using last 5 lines instead:\n{split_result}")
        logger.debug(f"Original Text:\n{text}")
    
    patterns = [
        r"[：:]?\s*(\[\[[\"\']?.*?\]\])",   # Plain multi-line
        r"[：:]?\s*```python\s*(\[\[.*?\]\])\s*```",      # Markdown + python
        r"[：:]?\s*```[\w]*\s*(\[\[.*?\]\])\s*```",       # Markdown without language tag
        r"```python\s*(\[\[.*?\]\])\s*```",               # Lowercase hint + markdown
    ]

    list_str = None
    for idx, pat in enumerate(patterns):
        match = re.search(pat, split_result, re.DOTALL | re.IGNORECASE)
        if match:
            logger.info(f"match pattern:{idx}")
            list_str = match.group(1).strip()
            break

    if not list_str:
        logger.warning("Final Answer nested list not found, try fallback")
        all_lists = re.findall(r"\[\[.*?\]\]", split_result, re.DOTALL)
        if all_lists:
            list_str = all_lists[-1]
    try:
        if list_str:
            result = ast.literal_eval(list_str)
            return result  
        else:
            logger.warning("No valid structure extracted")
            return None
    except Exception as e:
        logger.error(f"Error parsing Final Answer: {e}")
        return None



def evaluate_MC(response, ground_truth):
    """
    Evaluate how many maximum cliques in 'response' exactly match any in 'ground_truth'.

    Args:
        ground_truth: List[List[str]] — true maximum cliques
        response: List[List[str]] — predicted cliques

    Returns:
        acc: float — accuracy = hits / total predicted
        hit_count: int — number of matches
        total: int — total predicted
    """
    try:
        if isinstance(ground_truth, str):
            ground_truth = ast.literal_eval(ground_truth) 
            
        gt_sets = set(frozenset(clique) for clique in ground_truth)
        ground_truth_count = len(gt_sets)
        
        if not response:
            return {
                "llm_node_count": 0,
                "correct_node": 0,
                "ground_truth_node": 0,
                "details": "llm extract response is None",
                "extract_ok": False,
            }
        
        # Use frozenset for deduplication and comparison
        res_sets = set(frozenset(clique) for clique in response)

        hit_sets = res_sets.intersection(gt_sets)
        hit_count = len(hit_sets)
        llm_total = len(res_sets)
        

        acc = hit_count / llm_total if llm_total > 0 else 0.0
        
        return {
            "llm_node_count": llm_total,
            "correct_node": hit_count,
            "ground_truth_node": ground_truth_count,
            "details": "",
            "extract_ok": True,
        }
        
    except Exception as err:
        logger.error(err)
        return {
            "llm_node_count": 0,
            "correct_node": 0,
            "ground_truth_node": 0,
            "details": err,
            "extract_ok": False,
        }


def extract_MVC(text):
    marker = "Final Answer"
    # Case-insensitive search for all matches
    matches = list(re.finditer(marker, text, re.IGNORECASE))

    if len(matches) >= 2:
        # Take the second-to-last match
        second_last = matches[-2]
        start_idx = second_last.end()
        split_result = text[start_idx:].strip()

    elif matches:
        # Only one match: take the content after the last match
        last = matches[-1]
        start_idx = last.end()
        split_result =  text[start_idx:].strip()
    else:
        # Fallback: last 5 lines
        split_result = "\n".join(text.strip().split("\n")[-5:])
        logger.warning(f"Could not find '{marker}' keyword. Using last 5 lines instead:\n{split_result}")
        logger.debug(f"Original Text:\n{text}")
    
    try:
        # Normalize cases like '[[[' -> '[[' and ']]]' -> ']]'
        split_result = re.sub(r'\[{3,}', '[[' , split_result)
        split_result = re.sub(r'\]{3,}', ']]', split_result)
        
        patterns = [
            r"[：:]?\s*(\[\[[\"\']?.*?\]\])",   # Plain multi-line
            r"[：:]?\s*```python\s*(\[\[.*?\]\])\s*```",      # Markdown + python
            r"[：:]?\s*```[\w]*\s*(\[\[.*?\]\])\s*```",       # Markdown without language tag
            r"```python\s*(\[\[.*?\]\])\s*```",               # Lowercase hint + markdown
        ]

        list_str = None
        for idx, pat in enumerate(patterns):
            match = re.search(pat, split_result, re.DOTALL | re.IGNORECASE)
            if match:
                logger.info(f"match pattern:{idx}")
                list_str = match.group(1).strip()
                break

        if not list_str:
            logger.warning("Final Answer nested list not found, try fallback")
            all_lists = re.findall(r"\[\[.*?\]\]", split_result, re.DOTALL)
            if all_lists:
                list_str = all_lists[-1]
                
        if list_str:
            result = ast.literal_eval(list_str)
            return result
        
        else:
            logger.warning(f"extract_MVC split_result:{split_result}")
            logger.warning("extract_MVC:No valid structure extracted")
            return None
    except Exception as e:
        print("list_str:", list_str)
        logger.error(f"Error parsing Final Answer: {e}")
        return None


def evaluate_MVC(response, ground_truth):
    """
    Evaluate Minimum Vertex Cover accuracy:
    - If any set in 'response' is exactly equal to any set in 'ground_truth', count as a hit.

    Args:
        ground_truth: List[List[str]]
        response: List[List[str]]

    Returns:
        dict with counts
    """
    try:
        if isinstance(ground_truth, str):
            ground_truth = ast.literal_eval(ground_truth) 
        
        gt_sets = set(frozenset(g) for g in ground_truth)
        ground_truth_count = len(gt_sets)
        if not response:
            return {
                "llm_node_count": 0,
                "correct_node": 0,
                "ground_truth_node": 0,
                "details": "llm extract response is None",
                "extract_ok": False,
            }
            
        # Convert every set in ground_truth/response to 'set' for comparison
        gt_sets = set(frozenset(g) for g in ground_truth)
        res_sets = set(frozenset(r) for r in response)

        correct_sets = res_sets & gt_sets  # Intersection
        correct_count = len(correct_sets)

        return {
            "llm_node_count": len(res_sets),
            "correct_node": correct_count,
            "ground_truth_node": ground_truth_count,
            "details": "",
            "extract_ok": True,
        }
    except Exception as err:
        logger.error(err)
        return {
            "llm_node_count": 0,
            "correct_node": 0,
            "ground_truth_node": 0,
            "details": err,
            "extract_ok": False,
        }