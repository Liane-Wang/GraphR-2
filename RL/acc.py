import re
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import argparse
import json

from tqdm import tqdm

import os



def get_triplet(text):
    if "no path" in text:
        return "no path", []
    
    triples = re.findall(r'\((.*?)\)', text)
    extracted_triples = []

    for triple in triples:
        parts = [item.strip() for item in triple.split(',',2)]
        if len(parts) >= 3:
            extracted_triples.append(parts)
    entities = []
    for triple in extracted_triples:
        if triple[0] not in entities:
            entities.append(triple[0])
        
        if triple[2] not in entities:
            entities.append(triple[2])
    return triples, entities




def check_result(llm_result, ground_truth):
    # Change to lower() format
    llm_result = [rst.lower().replace("'","").replace('"',"").replace(")","").replace("‘","").replace("’","").replace("–","-") for rst in llm_result]
    ground_truth = [rst.lower().replace("'","").replace('"',"").replace(")","").replace("‘","").replace("’","").replace("–","-")  for rst in ground_truth]

    if llm_result == ground_truth:
        return True
    
    if len(llm_result) == len(ground_truth):
        #logger.warning(f"Attention to the list with the same length:\nllm_result:{str(llm_result)}\n ground_truth:{str(ground_truth)}")
        pass
    if len(llm_result) == 0 and len(ground_truth) == 1:
        return True

    if len(llm_result) != len(ground_truth):
        return False

    return False

def extract_entity_mini(text):
    marker = "Final Answer"
    if marker in text:
        split_result = text.split(marker, 1)[1]
    elif marker.lower() in text:
        split_result = text.split(marker.lower(), 1)[1]
    else:
        split_result = str(text.split("\n")[-3:]) 


    try:
        _ , entities = get_triplet(split_result)
        
        if len(entities) == 0:
            """
            ### Final Answer:
            Burundi, location.country.languages_spoken, French
            """

            if "no path" in split_result.lower():
                return []

            if len(entities) == 0:
                """
                Case:
                ### Final Answer:
                Burundi, location.country.languages_spoken, French
                """
                triples = split_result.split("\n")[-1].split(",")
                entities.append(triples[0].strip())
                entities.append(triples[2].strip())

        
        if len(entities) == 1:
            return entities
        
        if len(entities) == 0:
            #logger.warn(f"extract_entity len(entities) is 0\nText:{text}\n")
            return []
            
        #logger.debug(f"parse result entities:{str(entities)}")
        return entities
    
    except Exception as err:
        #logger.error(f"parse error, Error Info:{err}")
        return []

def extract_degree(text):
    marker = "Final Answer"
    if marker in text:
        split_result = text.split(marker, 1)[1]
    elif marker.lower() in text:
        split_result = text.split(marker.lower(), 1)[1]
    else:
        split_result = str(text.split("\n")[-3:]) 
    
    return re.sub(r'[^0-9]', '', split_result)

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Graph')
    parser.add_argument('--test_file',type=str, required=True, default='', help='Oild grid data directory')
    parser.add_argument('--output_path', type=str, default='./')
    parser.add_argument('--identifier', type=str, default='path_length')
    parser.add_argument('--with_llm', type=bool, default=False)

    args = parser.parse_args()
    graph_data_result = args.test_file
    
    pred_labels = []
    result_distribution = {}
    
    correct_results = []
    incorrect_results = []

    with open(graph_data_result, "r", encoding="utf-8") as file:
        for index, line in tqdm(enumerate(file), desc="Processing samples"):
            line_json = json.loads(line)

            ground_truth_answer = line_json["_answer"]
            llm_answer_text = line_json["llm_response"]
            source_identifier = line_json[args.identifier]

            result_distribution.setdefault(source_identifier,[])

            extract_with_llm, entity_list = extract_entity(index, llm_answer_text, args)
            #pred_labels.append(pred_label)
            logger.debug("LLM:",entity_list)
            logger.debug("Groundtruth:",ground_truth_answer)

            pred_label = check_result(entity_list, ground_truth_answer)
            result_distribution[source_identifier].append(pred_label)
            
            result_entry = {
                "index": index,
                "graph_index":line_json["graph_index"],
                "pred_label": pred_label,
                "ground_truth_answer": line_json["_answer"],
                "extracted_entities": entity_list, 
                "extract_with_llm" : extract_with_llm,
                "full_path": line_json["_full_path"],
                "llm_answer_text": llm_answer_text,
                args.identifier: line_json[args.identifier],
            }

            if pred_label:
                correct_results.append(result_entry)
            else:
                incorrect_results.append(result_entry)

    avg_acc = []
    for identifier, pred_labels in result_distribution.items():
        avg_acc.extend(pred_labels)
        logger.info(f"{args.identifier}: {identifier}, size pred_labels: {len(pred_labels)}, ACC: {sum(pred_labels)/len(pred_labels)}" )

    logger.info(f"Avg ACC:{sum(avg_acc)/len(avg_acc)}")
    
    output_prefix = args.test_file.split("/")[-1].replace("RESULT_","").replace(".json","")
    correct_file = f"ST_correct_results_{output_prefix}.jsonl"
    incorrect_file = f"ST_incorrect_results_{output_prefix}.jsonl"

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
    