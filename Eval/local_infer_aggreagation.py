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
    parser.add_argument("--model_name", type=str, default="qwen2.5")
    parser.add_argument("--filter", type=str, default="")
    parser.add_argument("--aggregation_dir", type=str, default="aggregation")
    
    args = parser.parse_args()
    
    pattern = f"*Result*.jsonl"
    # output_file = os.path.join(args.model_name, args.aggregation_dir, pattern)
    output_file = os.path.join(args.model_name, args.aggregation_dir, pattern)
    print(args)

    part_files = glob.glob(output_file)
    print(part_files)
    for target_file in part_files:
        if args.filter and args.filter not in str(target_file):
            continue
            
        aggregation_dir = os.path.join(args.model_name,args.aggregation_dir)
        os.makedirs(aggregation_dir, exist_ok=True)
        print('target_file',target_file)
        matched_keywords = [kw for kw in keywords_list if kw in target_file][0]
 
        if matched_keywords in l1_list:
            print(f"\n\n📜 Match Task:[{matched_keywords}, level 1")
            command = f"python L_1_acc.py --test_file {target_file} --output_path ./{args.model_name}/l1/evaluation --identifier {matched_keywords}"
            subprocess.run(command, shell=True)
            print(f"✅ L1[{matched_keywords}] {target_file}")
        
        # L2 
        elif matched_keywords in l2_list:
            print(f"\n\n📜 Match Task:[{matched_keywords}, level 2")
            command = f"python L_23_acc.py --test_file {target_file} --output_path ./{args.model_name}/l2/evaluation --identifier {matched_keywords}"
            subprocess.run(command, shell=True)
            print(f"✅ L2:[{matched_keywords}] {target_file}")

        # L3 
        elif matched_keywords in l3_list:
            print(f"\n\n📜 Match Task:[{matched_keywords}, level 3")
            command = f"python L_23_acc.py --test_file {target_file} --output_path ./{args.model_name}/l3/evaluation --identifier {matched_keywords}"
            subprocess.run(command, shell=True)
            print(f"✅ L3:[{matched_keywords}] {target_file}")