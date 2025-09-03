#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Unified evaluation pipeline for L1 & L2/L3 graph tasks.
- L1:   degree_count / edges_count / node_count  (integer result extraction + equality comparison)
- L2/L3: directed_cycle_detection / ord / mst(_decision) / sssp(_decision) /
         maximum_clique(_decision) / minimum_vertex_cover(_decision)
         (extraction & evaluation following original logic)
Outputs:
- acc/ACC file (with sample count, invalid entries count, ACC, average cost time, etc.)
- correct_results_*.jsonl / incorrect_results_*.jsonl (for L1, L2 decision tasks, mst_decision, etc.)
- detail_*.jsonl (for sssp, maximum_clique, minimum_vertex_cover detailed structural evaluation)

Dependencies:
- Your existing utils.py functions:
  get_logger, extract_Decision, extract_ORD, extract_MST, compare_MST,
  extract_SSSP, evaluate_SSSP, evaluate_mst, extract_MC, extract_MVC, evaluate_MC, evaluate_MVC
"""

import re
import os
import ast
import json
import time
import argparse
import hashlib
from tqdm import tqdm

# sklearn is only imported to keep consistent dependencies (not strictly required)
from sklearn.metrics import accuracy_score, precision_recall_fscore_support  # noqa: F401

from utils import (
    get_logger,
    # L2/L3 extraction & evaluation functions (already implemented in your project)
    extract_Decision, extract_ORD, extract_MST, compare_MST,
    extract_SSSP, evaluate_SSSP, evaluate_mst,
    extract_MC, extract_MVC, evaluate_MC, evaluate_MVC,
)

logger = get_logger(__name__)

# ------------------------ General utilities ------------------------ #
def get_md5(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()

def safe_get_llm_text(raw_value, model_str: str, output_path: str) -> str:
    """
    Robust parsing of LLM responses:
    - If string, return directly
    - OpenAI compatible format: {'choices':[{'message':{'content': '...'}}]}
    - Legacy: when 'close-source' appears in model or output_path
    - Fallback: convert to str
    """
    if isinstance(raw_value, str):
        return raw_value

    try:
        return raw_value["choices"][0]["message"]["content"]
    except Exception:
        pass

    if ("close-source" in (model_str or "")) or ("close-source" in (output_path or "")):
        try:
            return raw_value["choices"][0]["message"]["content"]
        except Exception as e:
            logger.warning(f"Parse close-source content failed: {e}")

    return str(raw_value)

def convert_sets_to_lists(obj):
    """Recursively convert Python sets to lists (for JSON serialization)."""
    if isinstance(obj, set):
        return list(obj)
    elif isinstance(obj, list):
        return [convert_sets_to_lists(i) for i in obj]
    elif isinstance(obj, dict):
        return {k: convert_sets_to_lists(v) for k, v in obj.items()}
    return obj

def convert_ellipsis(obj):
    """Replace Python Ellipsis (`...`) with string '...' for JSON serialization."""
    if obj is Ellipsis:
        return "..."
    if isinstance(obj, list):
        return [convert_ellipsis(i) for i in obj]
    if isinstance(obj, dict):
        return {k: convert_ellipsis(v) for k, v in obj.items()}
    return obj

# ------------------------ L1: counting tasks ------------------------ #
_L1_IDENTIFIERS = {"degree_count", "edges_count", "node_count"}

def l1_extract_count(text: str) -> int | None:
    """
    Extraction rule (same as original L_1_acc.py):
    - Prefer to split by "Final Answer" and take the second half
    - Otherwise, take the last 3 lines
    - Then match the first integer with regex
    """
    marker = "Final Answer"
    if marker in text:
        segment = text.split(marker, 1)[1]
    elif marker.lower() in text:
        segment = text.split(marker.lower(), 1)[1]
    else:
        seg_lines = text.split("\n")[-3:]
        segment = "\n".join(seg_lines)
        logger.warning(f"Could not find '{marker}', using last 3 lines: {segment}")

    m = re.search(r'\s*\n{0,1}\s*([0-9]+)', segment)
    return int(m.group(1)) if m else None

def l1_check(pred: int | None, gt: int) -> bool | None:
    """Return True if prediction matches ground truth, None if extraction failed."""
    if pred is None:
        return None
    return pred == gt

# ------------------------ L2/L3: decision/structural tasks ------------------------ #
_L23_VALID_IDENTIFIERS = {
    "directed_cycle_detection",
    "ord",
    "mst", "sssp", "maximum_clique", "minimum_vertex_cover",
    "mst_decision", "sssp_decision", "maximum_clique_decision", "vertex_cover_decision",
}

def l23_extract(identifier: str, text: str):
    """Extract LLM result based on task type."""
    if identifier in {"directed_cycle_detection", "ord", "mst_decision", "sssp_decision", "maximum_clique_decision", "vertex_cover_decision"}:
        ans = extract_Decision(text)
        if ans is None:
            return None
        return (ans.lower() in ["true", "yes"])
    if identifier == "mst":
        return extract_MST(text)
    if identifier == "sssp":
        return extract_SSSP(text)
    if identifier == "maximum_clique":
        return extract_MC(text)
    if identifier == "minimum_vertex_cover":
        return extract_MVC(text)
    raise ValueError(f"Unknown identifier for L2/L3 extract: {identifier}")

def l23_check(identifier: str, llm_result, ground_truth):
    """Evaluate prediction vs ground truth for L2/L3 tasks."""
    if identifier in {"directed_cycle_detection", "ord", "mst_decision", "sssp_decision", "maximum_clique_decision", "vertex_cover_decision"}:
        if isinstance(ground_truth, str):
            ground_truth = ground_truth.lower() in ["true", "yes"]
        if llm_result is None:
            return None
        return llm_result == ground_truth

    if identifier == "mst":
        _answer_list = ast.literal_eval(ground_truth)
        return evaluate_mst(llm_result, _answer_list)
    if identifier == "sssp":
        return evaluate_SSSP(llm_result, ground_truth)
    if identifier == "maximum_clique":
        return evaluate_MC(llm_result, ground_truth)
    if identifier == "minimum_vertex_cover":
        return evaluate_MVC(llm_result, ground_truth)

    raise ValueError(f"Unknown identifier for L2/L3 check: {identifier}")

# ------------------------ Main ------------------------ #
def main():
    parser = argparse.ArgumentParser(description="Unified Graph Evaluation Pipeline")
    parser.add_argument("--test_file", type=str, required=True, help="Path to result .jsonl file")
    parser.add_argument("--output_path", type=str, default="./result/", help="Directory to save eval outputs")
    parser.add_argument("--identifier", type=str, required=True,
                        help=f"Task identifier. L1: {_L1_IDENTIFIERS} | L2/L3: {_L23_VALID_IDENTIFIERS}")
    parser.add_argument("--model", type=str, default="", help="Model name (optional; for close-source compatible parsing)")
    args = parser.parse_args()

    assert args.identifier in (_L1_IDENTIFIERS | _L23_VALID_IDENTIFIERS), \
        f"identifier={args.identifier} not in valid set: {_L1_IDENTIFIERS | _L23_VALID_IDENTIFIERS}"

    os.makedirs(args.output_path, exist_ok=True)
    acc_dir = os.path.join(args.output_path, "acc")
    os.makedirs(acc_dir, exist_ok=True)

    output_prefix = os.path.basename(args.test_file).replace("RESULT_", "").replace(".jsonl", "")
    ACC_file = os.path.join(acc_dir, os.path.basename(args.test_file).replace(".jsonl", ""))

    correct_results, incorrect_results, details_results = [], [], []

    result_distribution: dict[str, list] = {}
    cost_time: dict[str, list[float]] = {}
    identifier_count: dict[str, int] = {}

    with open(args.test_file, "r", encoding="utf-8") as f:
        for index, line in tqdm(enumerate(f), desc="Processing samples"):
            line_json = json.loads(line)

            gt_answer = line_json.get("_answer")
            raw_llm_rsp = line_json.get("llm_response")
            llm_text = safe_get_llm_text(raw_llm_rsp, args.model, args.output_path)

            task_name = line_json.get("task", "").replace(" ", "_")
            graph_index = line_json.get("graph_index")
            ctime = line_json.get("cost_time", 0)

            # L1: mixed identifiers may exist in the data; do NOT enforce a strict assertion here.
            # L2/L3: for safety, strictly assert a match with the original logic.
            if args.identifier in _L23_VALID_IDENTIFIERS:
                assert args.identifier == task_name, \
                    f"args.identifier[{args.identifier}] != source_identifier[{task_name}]!"

            # Extraction & evaluation
            if args.identifier in _L1_IDENTIFIERS:
                llm_count = l1_extract_count(llm_text)
                pred_label = l1_check(llm_count, gt_answer)

                # Record
                result_distribution.setdefault(task_name or args.identifier, []).append(pred_label)
                if ctime:
                    cost_time.setdefault(task_name or args.identifier, []).append(ctime)

                entry = {
                    "index": index,
                    "graph_index": graph_index,
                    "pred_label": pred_label,
                    "ground_truth_answer": gt_answer,
                    "llm_count_result": llm_count,
                    "llm_answer_text": llm_text,
                    "task": task_name or args.identifier,
                    "cost_time": ctime,
                }
                (correct_results if pred_label else incorrect_results).append(entry)

            else:
                # L2/L3
                try:
                    llm_result = l23_extract(args.identifier, llm_text)
                    llm_result = convert_sets_to_lists(llm_result)
                    pred_result = l23_check(args.identifier, llm_result, gt_answer)
                except Exception as err:
                    logger.error(f"[{args.identifier}] Parse/Eval error at index={index}: {err}")
                    llm_result, pred_result = None, None

                # Counting & latency
                if ctime:
                    cost_time.setdefault(task_name, []).append(ctime)
                identifier_count[task_name] = max(identifier_count.get(task_name, 0), index + 1)

                result_entry = {
                    "index": index,
                    "index_md5": get_md5(line_json.get("input", "")),
                    "graph_index": graph_index,
                    "pred_result": pred_result,            # bool/None or dict (structural statistics)
                    "ground_truth_answer": gt_answer,
                    "llm_extract_result": llm_result,
                    "llm_answer_text": llm_text,
                    "task": task_name,
                    "cost_time": ctime,
                }

                # Decision-type tasks (including mst_decision / sssp_decision / maximum_clique_decision / vertex_cover_decision)
                if args.identifier in {
                    "directed_cycle_detection", "mst", "ord",
                    "mst_decision", "sssp_decision", "maximum_clique_decision", "vertex_cover_decision"
                }:
                    result_distribution.setdefault(task_name, []).append(pred_result)
                    (correct_results if pred_result else incorrect_results).append(result_entry)
                else:
                    # Fine-grained results for sssp / maximum_clique / minimum_vertex_cover
                    details_results.append(convert_ellipsis(result_entry))

    # ------------------------ Write results to disk ------------------------ #
    # 1) L1 and L2 decision tasks / mst: output ACC + correct/incorrect samples
    if args.identifier in (_L1_IDENTIFIERS | {
        "directed_cycle_detection", "ord", "mst_decision", "sssp_decision",
        "maximum_clique_decision", "vertex_cover_decision", "mst"
    }):
        with open(ACC_file, "w", encoding="utf-8") as af:
            for ident, labels in result_distribution.items():
                # Exclude None (extraction failure) from the denominator (consistent with the original logic)
                bin_labels = [1 if x is True else 0 for x in labels if x is not None]
                invalid = sum(1 for x in labels if x is None)
                denom = max(1, len(labels) - invalid)  # guard against division by zero
                acc = sum(bin_labels) / denom

                avg_ct = None
                if ident in cost_time and len(cost_time[ident]) > 0:
                    avg_ct = sum(cost_time[ident]) / len(cost_time[ident])

                now = time.strftime("%Y-%m-%d %H:%M:%S")
                af.write(f"{now} - Task:{args.identifier}, Test file:{args.test_file}\n")
                af.write(f"identifier:{ident}\nsize pred_labels: {len(labels)}\n")
                if ident in identifier_count:
                    af.write(f"identifier_count:{identifier_count[ident]}\n")
                af.write(f"Invalid Extract Count:{invalid}\nACC: {acc}\n")
                if avg_ct is not None:
                    # af.write(f"Average Cost_time:{avg_ct}\n")
                    pass
                af.write("\n")

        # Correct/incorrect samples
        opfx = os.path.basename(args.test_file).replace("RESULT_", "").replace(".jsonl", "")
        correct_file = os.path.join(args.output_path, f"correct_results_{opfx}.jsonl")
        incorrect_file = os.path.join(args.output_path, f"incorrect_results_{opfx}.jsonl")

        with open(correct_file, "w", encoding="utf-8") as cf:
            for item in correct_results:
                cf.write(json.dumps(item, ensure_ascii=False) + "\n")
        with open(incorrect_file, "w", encoding="utf-8") as inf:
            for item in incorrect_results:
                inf.write(json.dumps(item, ensure_ascii=False) + "\n")

        logger.info(f"ACC saved to {ACC_file}")
        logger.info(f"Correct results saved to {correct_file}")
        logger.info(f"Incorrect results saved to {incorrect_file}")

    # 2) sssp: fine-grained statistics + ACC
    elif args.identifier == "sssp":
        sssp_acc = []
        full_acc_count = 0
        error_count = 0

        wrong_node_count = 0
        right_node_count = 0
        ground_truth_node_count = 0

        avg_cost_time = []
        validation_list = []

        details_file = os.path.join(
            args.output_path, f"detail_{args.identifier}_results_{output_prefix}.jsonl"
        )
        with open(details_file, "w", encoding="utf-8") as df:
            for item in details_results:
                try:
                    pr = item["pred_result"]
                    wrong_node_count += pr["pred_wrong_count"]
                    right_node_count += pr["pred_right_count"]
                    ground_truth_node_count += pr["ground_truth_count"]

                    sssp_acc.append(pr["accuracy"])
                    if pr["accuracy"] == 1:
                        full_acc_count += 1

                    avg_cost_time.append(item.get("cost_time", 0))
                    validation_list.append(pr["extract_ok"])
                    df.write(json.dumps(item, ensure_ascii=False) + "\n")
                except Exception as err:
                    error_count += 1
                    validation_list.append(False)
                    ground_truth_node_count += item.get("pred_result", {}).get("ground_truth_count", 0)
                    df.write(json.dumps(item, ensure_ascii=False) + "\n")

        valid_count = sum(validation_list)
        invalid_count = len(validation_list) - valid_count
        analyze = (
            f"ground_truth_node_count:{ground_truth_node_count}\t"
            f"wrong_node_count:{wrong_node_count}\t"
            f"right_node_count:{right_node_count}\n"
        )

        with open(ACC_file, "w", encoding="utf-8") as af:
            now = time.strftime("%Y-%m-%d %H:%M:%S")
            af.write(f"{now} - L2 task Type:{args.identifier} Test file:{args.test_file}\n")
            af.write(f"{analyze}\n")
            af.write(f"identifier_count:{identifier_count.get('sssp', len(details_results))}\n")
            if sssp_acc:
                af.write(f"full Acc: {full_acc_count/len(sssp_acc):.6f}\n")
                af.write(f"SSSP Avg ACC (valid only): {sum(sssp_acc)/max(1, valid_count):.6f}\n")
                af.write(f"SSSP Avg ACC (all): {sum(sssp_acc)/len(sssp_acc):.6f}\n")
            af.write(f"Item statistic valid_count:{valid_count}, invalid_count:{invalid_count}\n")
            if avg_cost_time:
                pass
                # af.write(f"Average Cost_time:{sum(avg_cost_time)/len(avg_cost_time):.6f}\n")

        logger.info(f"Details saved to {details_file}")
        logger.info(f"ACC saved to {ACC_file}")

    # 3) maximum_clique / minimum_vertex_cover: fine-grained statistics + summary
    elif args.identifier in {"maximum_clique", "minimum_vertex_cover"}:
        details_file = os.path.join(
            args.output_path, f"detail_{args.identifier}_results_{output_prefix}.jsonl"
        )
        llm_node_count = 0
        correct_node = 0
        ground_truth_node = 0
        correct_node_sample_count = 0
        validation_list = []
        avg_cost_time = []

        with open(details_file, "w", encoding="utf-8") as df:
            for item in details_results:
                try:
                    pr = item["pred_result"]
                    llm_node_count += pr["llm_node_count"]
                    correct_node += pr["correct_node"]
                    ground_truth_node += pr["ground_truth_node"]
                    if pr["correct_node"] > 0:
                        correct_node_sample_count += 1
                    avg_cost_time.append(item.get("cost_time", 0))
                    validation_list.append(pr["extract_ok"])
                except Exception as err:
                    validation_list.append(False)
                    logger.error(f"{args.identifier}: JSON dump err at index {item.get('index')}: {err}")
                df.write(json.dumps(item, ensure_ascii=False) + "\n")

        valid_count = sum(validation_list)
        invalid_count = len(validation_list) - valid_count

        with open(ACC_file, "w", encoding="utf-8") as af:
            now = time.strftime("%Y-%m-%d %H:%M:%S")
            af.write(f"{now} - Result saved to {details_file}\n")
            af.write(f"L3 task {args.identifier}, size pred_labels: {len(details_results)}\n")
            af.write(f"valid_item list:{validation_list}\n\n")
            af.write(f"identifier_count:{identifier_count.get(args.identifier, len(details_results))}\n")
            af.write(f"llm_node_count:{llm_node_count}\ncorrect_node:{correct_node}\n")
            af.write(f"ground_truth_node:{ground_truth_node}\n")
            af.write(f"valid_count:{valid_count}, invalid_count:{invalid_count}\n")
            af.write(f"correct_node_sample_count:{correct_node_sample_count}\n")
            if avg_cost_time:
                pass
                #af.write(f"Average Cost_time:{sum(avg_cost_time)/len(avg_cost_time)}\n")

        logger.info(f"Details saved to {details_file}")
        logger.info(f"ACC saved to {ACC_file}")

    else:
        raise ValueError(f"Unknown identifier branch: {args.identifier}")


if __name__ == "__main__":
    main()
