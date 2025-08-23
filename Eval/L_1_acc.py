import re
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import argparse
import json
from utils import get_logger
from tqdm import tqdm
# from tool.llm_tools import gpt_response
import os

logger = get_logger(__name__)



def extract_result_count(json_id, text, ground_truth, args):
    marker = "Final Answer"
    with_llm = False
    if marker in text:
        split_result = text.split(marker, 1)[1]
    elif marker.lower() in text:
        split_result = text.split(marker.lower(), 1)[1]
    else:
        split_result = str(text.split("\n")[-3:]) # 取最后3行
        logger.warning(f"Could not find {marker} , extract the last Three lines:{split_result}")
        logger.debug(f"Original Text:{text}")
    
    pattern = r'\s*\n{0,1}\s*([0-9]+)'
    m = re.search(pattern, split_result)
    
    answer = int(m.group(1)) if m else None
    
    if not answer:
        logger.warning(f"ground truth:{ground_truth}, llm answer is None , extract text {split_result}")

    logger.info(f"id:[{json_id}]: {answer}")
    
    return answer
    
def check_result(llm_result, ground_truth):
    logger.info(f"llm_result:{llm_result}\t ground truth:{ground_truth}")
    
    if llm_result == ground_truth:
        return True
    
    return False


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Graph')
    parser.add_argument('--test_file',type=str, required=True, default='', help='Oild grid data directory')
    parser.add_argument('--output_path', type=str, default='/hpc2hdd/home/pguo657/liane/GFM_LF/data/eva_result/')
    parser.add_argument('--identifier', type=str, default='degree_count')
    parser.add_argument('--model', type=str, default='Qwen/Qwen2.5-3B-Instruct', help='Model name for inference')
    
    args = parser.parse_args()
    graph_data_result = args.test_file
    
    valid_identifier = ["degree_count", "edges_count","node_count"]
    # assert args.identifier in valid_identifier, f"Seperate key:{args.identifier} is not in valid key list {str(valid_identifier)}"
    
    pred_labels = []
    result_distribution = {}
    cost_time = {}
    correct_results = []
    incorrect_results = []

    with open(graph_data_result, "r", encoding="utf-8") as file:
        for index, line in tqdm(enumerate(file), desc="Processing samples"):
            line_json = json.loads(line)

            ground_truth_answer = line_json["_answer"]
            llm_answer_text = line_json["llm_response"]
            
            if "close-source" in args.model:
                try:
                    llm_answer = line_json["llm_response"]
                    llm_answer_text = llm_answer['choices'][0]['message']['content']
                except Exception as e:
                    logger.error(f"index:{index} - Error parsing llm_answer: {llm_answer}, Error: {e}")
                    continue
            source_identifier = line_json["task"]

            # assert args.identifier == source_identifier, f"args.identifier[{args.identifier}] is not match with source_identifier[{source_identifier}]!"
            # 结果分布
            result_distribution.setdefault(source_identifier,[])

            llm_result = extract_result_count(index, llm_answer_text,ground_truth_answer, args)
            # pred_labels.append(pred_label)
            logger.debug("LLM rsp count:",llm_result)
            logger.debug("Ground truth:",ground_truth_answer)

            pred_label = check_result(llm_result, ground_truth_answer)
            result_distribution[source_identifier].append(pred_label)
            
            if "cost_time" in line_json:
                cost_time.setdefault(source_identifier,[])
                cost_time[source_identifier].append(line_json["cost_time"])
            
            result_entry = {
                "index": index,
                "graph_index":line_json["graph_index"],
                "pred_label": pred_label,
                "ground_truth_answer": line_json["_answer"],
                "llm_count_result": llm_result, 
                "llm_answer_text": llm_answer_text,
                "task": line_json["task"],
            }
            if pred_label:
                correct_results.append(result_entry)
            else:
                incorrect_results.append(result_entry)


    os.makedirs(args.output_path, exist_ok=True)
    acc_dir = os.path.join(args.output_path, "acc")
    os.makedirs(acc_dir,exist_ok=True)
    output_prefix = args.test_file.split("/")[-1].replace("RESULT_","").replace(".json","")
    
    logger.info(f"acc dir:{acc_dir}")
    for identifier, pred_labels in result_distribution.items():
        avg_acc = []
        avg_cost_time = []
        avg_acc.extend(pred_labels)
        
        if cost_time:
            avg_cost_time.extend(cost_time[identifier])
            
        info = f"{args.test_file} - {identifier}: {identifier},\n size pred_labels: {len(pred_labels)}\n ACC: {sum(pred_labels)/len(pred_labels)}\n"
        logger.info(info)
        
        acc_file = acc_dir + f"/{args.test_file.split('/')[-1].replace('.jsonl','')}"
        with open(acc_file, "w", encoding="utf-8") as cf:
            cf.write(f"{args.test_file}\n{identifier}: {identifier},\n size pred_labels: {len(pred_labels)}\n ACC: {sum(pred_labels)/len(pred_labels)}\n" + "\n\n")
            
        with open(acc_file, "a", encoding="utf-8") as cf:
            # cf.write(json.dumps(f"{output_prefix} \nAvg ACC:{sum(avg_acc)/len(avg_acc)}\n", ensure_ascii=False) + "\n\n")
            if avg_cost_time:
                cf.write(f"Average Cost_time:{sum(avg_cost_time)/len(avg_cost_time)}" + "\n\n")
                
    correct_file = f"correct_results_{output_prefix}.jsonl"
    incorrect_file = f"incorrect_results_{output_prefix}.jsonl"

    correct_file = os.path.join(args.output_path, correct_file)
    incorrect_file = os.path.join(args.output_path, incorrect_file)
    
    with open(correct_file, "w", encoding="utf-8") as cf:
        for item in correct_results:
            cf.write(json.dumps(item, ensure_ascii=False) + "\n")

    with open(incorrect_file, "w", encoding="utf-8") as inf:
        for item in incorrect_results:
            inf.write(json.dumps(item, ensure_ascii=False) + "\n")

    logger.info(f"Correct results saved to {correct_file}")
    logger.info(f"Incorrect results saved to {incorrect_file}")
    