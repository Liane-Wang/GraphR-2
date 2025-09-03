import argparse
import glob
import os
import re
import subprocess

l1_list = ["degree_count", "edges_count", "node_count"]
l2_list = ["directed_cycle_detection", "ord", "mst_decision", "sssp_decision", "mst", "sssp"]
l3_list = ["maximum_clique_decision", "vertex_cover_decision", "maximum_clique", "minimum_vertex_cover"]

keywords_list = l1_list + l2_list + l3_list

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, default="./")
    parser.add_argument("--output_dir", type=str, default="./result")
    parser.add_argument("--model_name", type=str, default="qwen2.5")
    parser.add_argument("--filter", type=str, default="")
    parser.add_argument("--aggregation_dir", type=str, default="aggregation")
    
    args = parser.parse_args()
    
    pattern = f"*Result*.jsonl"
    # output_file = os.path.join(args.model_name, args.aggregation_dir, pattern)
    output_file = os.path.join(args.input_dir, args.model_name, args.aggregation_dir, pattern)
    
    part_files = glob.glob(output_file)
    
    for target_file in part_files:
        if args.filter and args.filter not in str(target_file):
            continue
            
        aggregation_dir = os.path.join(args.model_name,args.aggregation_dir)
        os.makedirs(aggregation_dir, exist_ok=True)
        print('target_file',target_file)
        matched_keywords = [kw for kw in keywords_list if kw in target_file][0]

        task_type = ""
        # L1 task
        if matched_keywords in l1_list:
            task_type = "l1"
        # L2 task
        elif matched_keywords in l2_list:
            task_type = "l2"
        # L3 task
        elif matched_keywords in l3_list:
            task_type = "l3"
            
        output_path = os.path.join(args.output_dir, args.model_name, task_type, "evaluation")
        command = f"python eval_pipeline.py --test_file {target_file} --output_path {output_path} --identifier {matched_keywords}"
        subprocess.run(command, shell=True)
            