import re
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import argparse
import json
from utils import (get_logger, extract_Decision, extract_ORD, extract_MST, compare_MST, extract_SSSP, evaluate_SSSP, evaluate_mst, extract_MC, extract_MVC, evaluate_MC, evaluate_MVC)
from tqdm import tqdm

import os
import ast 
import time
import hashlib

logger = get_logger(__name__)

def convert_sets_to_lists(obj):
    if isinstance(obj, set):
        return list(obj)
    elif isinstance(obj, list):
        return [convert_sets_to_lists(v) for v in obj]
    elif isinstance(obj, dict):
        return {k: convert_sets_to_lists(v) for k, v in obj.items()}
    else:
        return obj
    
def convert_ellipsis(obj):
    """
    Replace the Python Ellipsis object with the string '...'
    """
    if obj is Ellipsis:
        return "..."
    elif isinstance(obj, list):
        return [convert_ellipsis(i) for i in obj]
    elif isinstance(obj, dict):
        return {k: convert_ellipsis(v) for k, v in obj.items()}
    else:
        return obj

def get_md5(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()

def extract_result(json_id, text, args):
    if args.identifier in ["directed_cycle_detection", "ord", "mst_decision", "sssp_decision", "maximum_clique_decision", "vertex_cover_decision"]:
        # Boolean decision tasks
        answer = extract_Decision(text)
        if answer:
            answer = answer.lower() in ["true", "yes"]
        else:
            logger.warning(f'Answer is None\n ***LLM text:\n{text}')
            answer = None
            
    elif args.identifier == "mst":
        # MST extraction
        answer = extract_MST(text)
        
    elif args.identifier == "sssp":
        # SSSP extraction
        answer = extract_SSSP(text)
        
    elif args.identifier == "maximum_clique":
        # Max clique extraction
        answer = extract_MC(text)
        
    elif args.identifier == "minimum_vertex_cover":
        # Min vertex cover extraction
        answer = extract_MVC(text)
    
    answer = convert_sets_to_lists(answer)
    return answer
    
    
def check_result(llm_result, ground_truth, args):
    try:
        if args.identifier in ["directed_cycle_detection", "ord", "mst_decision", "sssp_decision", "maximum_clique_decision", "vertex_cover_decision"]:
            if isinstance(ground_truth, str):
                ground_truth = ground_truth.lower() in ["true", "yes"]
                
            if llm_result is None:
                return None  # cannot extract the result
            elif llm_result == ground_truth:
                return True
            else:
                return False
            
        elif args.identifier == "mst":
            _answer_list = ast.literal_eval(ground_truth)
            mst_result = evaluate_mst(llm_result, _answer_list)
            logger.info(f"mst_result:{mst_result}")
            return mst_result
            
        elif args.identifier == "sssp":
            sssp_result = evaluate_SSSP(llm_result, ground_truth)
            return sssp_result
        
        elif args.identifier == "maximum_clique":
            mc_result = evaluate_MC(llm_result, ground_truth)
            return mc_result
        
        elif args.identifier == "minimum_vertex_cover":
            logger.info(f"extract llm_result:{llm_result}")
            mvc_result = evaluate_MVC(llm_result, ground_truth)
            return mvc_result

    except Exception as err:
        logger.info(f"LLM rsp:{llm_result}")
        logger.info(f"Ground truth:{ground_truth_answer}")
        logger.error(f"{args.identifier} Error:{err}\n")
        return None


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Graph')
    parser.add_argument('--test_file', type=str, required=True, default='', help='Graph data file path')
    parser.add_argument('--output_path', type=str, default='result/eva_result/')
    parser.add_argument('--identifier', type=str, default='directed_cycle_detection')

    args = parser.parse_args()
    graph_data_result = args.test_file
    
    valid_identifier = ["directed_cycle_detection", "mst", "ord", "sssp", "maximum_clique", "minimum_vertex_cover", "mst_decision", "sssp_decision", "maximum_clique_decision", "vertex_cover_decision"]
    assert args.identifier in valid_identifier, f"Task key:{args.identifier} is not in valid key list {str(valid_identifier)}"
    
    os.makedirs(args.output_path, exist_ok=True)
    os.makedirs(os.path.join(args.output_path, "acc"), exist_ok=True)
    
    pred_labels = []
    result_distribution = {}
    cost_time = {}
    identifier_count = {}
    
    correct_results = []
    incorrect_results = []
    details_results = []
    
    model = graph_data_result.split("/")[-1].split(".json")[0].replace("_" + args.identifier, "")
    model = "".join(model)
    
    with open(graph_data_result, "r", encoding="utf-8") as file:
        for index, line in tqdm(enumerate(file), desc="Processing samples"):
            line_json = json.loads(line)

            ground_truth_answer = line_json["_answer"]
            llm_answer_text = line_json["llm_response"]
            
            if "close-source" in args.output_path:
                llm_answer_text = llm_answer_text['choices'][0]['message']['content']
                
            source_identifier = line_json["task"]
            source_identifier = source_identifier.replace(" ", "_")  

            assert args.identifier == source_identifier, f"args.identifier[{args.identifier}] does not match with source_identifier[{source_identifier}]!"

            llm_result = extract_result(index, llm_answer_text, args)
            pred_label = check_result(llm_result, ground_truth_answer, args)
            
            if "cost_time" in line_json:
                cost_time.setdefault(source_identifier, [])
                cost_time[source_identifier].append(line_json["cost_time"])
            
            identifier_count.setdefault(source_identifier, 0)
            
            if index >= identifier_count[source_identifier]:
                identifier_count[source_identifier] = index + 1
                
            result_entry = {
                "index": index,
                "index_md5": get_md5(line_json["input"]),
                "graph_index": line_json["graph_index"],
                "pred_result": pred_label,
                "ground_truth_answer": line_json["_answer"],
                "llm_extract_result": llm_result, 
                "llm_answer_text": llm_answer_text,
                "task": line_json["task"].replace(" ", "_"),
                "cost_time": line_json["cost_time"] if "cost_time" in line_json else 0
            }
            
            if args.identifier in ["directed_cycle_detection", "mst", "ord", "mst_decision", "sssp_decision", "maximum_clique_decision", "vertex_cover_decision"]:
                # Result distribution
                result_distribution.setdefault(source_identifier, [])
                result_distribution[source_identifier].append(pred_label)
                if pred_label:
                    correct_results.append(result_entry)
                else:
                    incorrect_results.append(result_entry)
                    
            else:
                details_results.append(result_entry)
    
    os.makedirs(args.output_path, exist_ok=True)
    
    acc_dir = os.path.join(args.output_path, "acc")
    os.makedirs(acc_dir, exist_ok=True)
    
    output_prefix = args.test_file.split("/")[-1].replace("RESULT_", "").replace(".jsonl", "")
    ACC_file = acc_dir + f"/{args.test_file.split('/')[-1].replace('.jsonl','')}"
    
    output_prefix = args.test_file.split("/")[-1].replace("RESULT_", "").replace(".jsonl", "")
    correct_file = f"correct_results_{output_prefix}.jsonl"
    incorrect_file = f"incorrect_results_{output_prefix}.jsonl"
    details_file = f'detail_{args.identifier.replace(" ", "_")}_results_{output_prefix}.jsonl'

    correct_file = os.path.join(args.output_path, correct_file)
    incorrect_file = os.path.join(args.output_path, incorrect_file)
    details_file = os.path.join(args.output_path, details_file)
        
        
    if args.identifier in ["directed_cycle_detection", "ord", "mst_decision", "sssp_decision", "maximum_clique_decision", "vertex_cover_decision", "mst"]:
        for identifier, pred_labels in result_distribution.items():
            avg_cost_time = []
            logger.info(f"pred_labels:{pred_labels}")
            
            pred_labels_list = [1 if label else 0 for label in pred_labels]
            invalid_count = sum([1 if label is None else 0 for label in pred_labels])
            ACC = sum(pred_labels_list) / (len(pred_labels_list) - invalid_count + 0.00000001)
            
            logger.info(f"{args.test_file} - {args.identifier}: {identifier}, size pred_labels: {len(pred_labels_list)}, Invalid extracts:{invalid_count}, ACC: {ACC}" )
            
            if cost_time:
                avg_cost_time.extend(cost_time[identifier])
                
            with open(ACC_file, "w", encoding="utf-8") as file:
                current_time = time.strftime("%Y-%m-%d %H:%M:%S")
                file.write(f"{current_time} - L2 task Type:{args.identifier}, Test file:{args.test_file}\n size pred_labels: {len(pred_labels_list)}\n")
                file.write(f"identifier_count:{identifier_count[identifier]}\nsize pred_labels: {len(pred_labels_list)}\nInvalid Extract Count:{invalid_count}\nACC: {ACC}\n")
                
                if avg_cost_time:
                    # file.write(f"Average Cost_time:{sum(avg_cost_time)/len(avg_cost_time)}" + "\n\n")
                    pass
        
        with open(correct_file, "w", encoding="utf-8") as cf:
            for item in correct_results:
                cf.write(json.dumps(item, ensure_ascii=False) + "\n")

        with open(incorrect_file, "w", encoding="utf-8") as inf:
            for item in incorrect_results:
                inf.write(json.dumps(item, ensure_ascii=False) + "\n")
        logger.info(f"Correct results saved to {correct_file}")
        logger.info(f"Incorrect results saved to {incorrect_file}")

    
    elif args.identifier == "sssp":
        sssp_acc = []
        avg_cost_time = []
        
        full_acc_count = 0
        error_count = 0  # exception answers
        
        full_right_count = 0
        wrong_node_count = 0
        right_node_count = 0
        ground_truth_node_count = 0
        
        validation_list = []

        with open(details_file, "w", encoding="utf-8") as inf:
            for item in details_results:
                try:
                    wrong_node_count += item["pred_result"]["pred_wrong_count"]
                    right_node_count += item["pred_result"]["pred_right_count"]
                    ground_truth_node_count += item["pred_result"]["ground_truth_count"]
                    sssp_acc.append(item["pred_result"]["accuracy"])
                    
                    cost_time = item["cost_time"]
                    
                    inf.write(json.dumps(item, ensure_ascii=False) + "\n")
                    
                    if item["pred_result"]["accuracy"] == 1:
                        full_right_count += item["pred_result"]["pred_right_count"]
                        full_acc_count += 1
                    avg_cost_time.append(cost_time)
                    validation_list.append(item["pred_result"]["extract_ok"])
                        
                except Exception as err:
                    validation_list.append(False)
                    error_count += 1
                    ground_truth_node_count += item["pred_result"]["ground_truth_count"]
                    print(f"err:{err}")
                    print("item:", json.dumps(item))
                    inf.write(json.dumps(item, ensure_ascii=False) + "\n")
                    
        valid_count = sum(validation_list)
        invalid_count = len(validation_list) - valid_count
        
        analyze_result = f"ground_truth_node_count:{ground_truth_node_count}\t full_right_count:{full_right_count}\twrong_node_count:{wrong_node_count}\tright_node_count:{right_node_count}\n"

        with open(ACC_file, "w", encoding="utf-8") as file:
            current_time = time.strftime("%Y-%m-%d %H:%M:%S")
            file.write(f"{current_time} -  L2 task Type:{args.identifier} Test file:{args.test_file}\n{sum(sssp_acc)/len(sssp_acc)}\n")
            file.write(f"{analyze_result}\n")
            file.write(f"identifier_count:{identifier_count['sssp']}\n size pred_labels: {len(details_results)}\nfull Acc: {full_acc_count/len(sssp_acc)}\n SSSP Avg ACC:{sum(sssp_acc)/valid_count}\n")
            file.write(f"Item statistic valid_count:{valid_count}, invalid_count:{invalid_count}\n")
            file.write(f"average cost time:{sum(avg_cost_time)/len(avg_cost_time)}")
    
    elif args.identifier in ["maximum_clique", "minimum_vertex_cover"]:
        llm_node_count = 0
        correct_node = 0
        correct_node_count = 0
        ground_truth_node = 0
        avg_cost_time = []
        validation_list = []
        
        with open(details_file, "w", encoding="utf-8") as inf:
            for item in details_results:
                try:
                    item = convert_ellipsis(item)
                    llm_node_count += item["pred_result"]["llm_node_count"]
                    correct_node += item["pred_result"]["correct_node"]
                    ground_truth_node += item["pred_result"]["ground_truth_node"]
                    cost_time = item["cost_time"]
                    avg_cost_time.append(cost_time)
                    inf.write(json.dumps(item, ensure_ascii=False) + "\n")
                    if item["pred_result"]["correct_node"] > 0:
                        correct_node_count += 1
                    if item["pred_result"]["llm_node_count"]:
                        logger.debug(f"pred_result:{item['pred_result']}")
                    else:
                        logger.warning(f"invalid LLM response data:{item['llm_answer_text']}")
    
                    validation_list.append(item["pred_result"]["extract_ok"])
                    
                except Exception as err:
                    validation_list.append(False)
                    logger.error(f"{args.identifier}: JSON dump:{item}, Error:{err}")
                        
            valid_count = sum(validation_list)
            invalid_count = len(validation_list) - valid_count
            
            with open(ACC_file, "w", encoding="utf-8") as file:
                current_time = time.strftime("%Y-%m-%d %H:%M:%S")
                file.write(f"{current_time} - Result saved to {details_file}\n  L3 task {args.identifier},\nsize pred_labels: {len(details_results)},\nvalid_item list:{validation_list}\n\n")
                file.write(f"identifier_count:{identifier_count[args.identifier]}\nllm_node_count:{llm_node_count}\n correct_node:{correct_node}\n ground_truth_node:{ground_truth_node}\n")
                file.write(f"valid_count:{valid_count}, invalid_count:{invalid_count}\n")
                file.write(f"correct_node_sample_count:{correct_node_count}\n")
                file.write(f"average cost time:{sum(avg_cost_time)/len(avg_cost_time)}")
