import os
import json
import random
import argparse
from tqdm import tqdm

import logging
from collections import defaultdict
import uuid
import time
import glob

import torch
from transformers import GenerationConfig, AutoModelForCausalLM, AutoTokenizer

import hashlib

logger = None 

def get_md5(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()

def get_logger(name: str, log_level: int = logging.INFO, log_file: str = "app.log"):
    _logger = logging.getLogger(name)
    _logger.setLevel(log_level)

    formatter = logging.Formatter(
        "[%(asctime)s - %(name)s] - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Add console handler (StreamHandler)
    if not any(isinstance(h, logging.StreamHandler) for h in _logger.handlers):
        stream_handler = logging.StreamHandler()
        stream_handler.setLevel(log_level)
        stream_handler.setFormatter(formatter)
        _logger.addHandler(stream_handler)

    # Add file handler (FileHandler)
    if not any(isinstance(h, logging.FileHandler) for h in _logger.handlers):
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(log_level)
        file_handler.setFormatter(formatter)
        _logger.addHandler(file_handler)

    return _logger

def get_model_and_tokenizer(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map='auto',
        trust_remote_code=True
    )
    model.eval()
    return model, tokenizer


@torch.no_grad()
def batch_inference(model, tokenizer, prompts, max_new_tokens=100):
    # Use model.device directly
    inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(model.device)

    outputs = model.generate(
        input_ids=inputs.input_ids,
        attention_mask=inputs.attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=True,
    )

    results = []
    for i, output in enumerate(outputs):
        prompt_len = inputs.input_ids[i].shape[0]
        result = tokenizer.decode(output[prompt_len:], skip_special_tokens=True)
        results.append(result)
    return results


def main(args):
    global logger
    test_uuid = uuid.uuid4()
    os.makedirs(args.output_path, exist_ok=True)
    os.makedirs("log", exist_ok=True)
    output_tag = ""
    if args.is_dev:
        output_tag = "dev"
    
    log_file = f"Eva_{args.model_name.split('/')[-1]}.log"
    output_tag = ""
    
    if args.is_dev:
        output_tag = "dev"
        
    if not args.no_reasoning_prompt:
        output_tag += "_Reasoning_Prompt_"
        log_file = "reasoning_" + log_file

    log_file = os.path.join("log", log_file)
    logger = get_logger("main", log_file=log_file)

    # Load model and tokenizer

    model, tokenizer = get_model_and_tokenizer(args.model_name)
    # Load data and group by task
    with open(args.input_file, 'r', encoding='utf-8') as f:
        raw_data = [json.loads(line) for line in f]
    
    logger.info(f"Loaded {len(raw_data)} total samples.")
    
    task_data = defaultdict(list)
    
    for id, item in enumerate(raw_data):
        item_task = item["task"].replace(" ","_")
        if args.is_dev and len(task_data[item_task]) > 8:
            continue
        
        if args.task == "all":
            task_data[item_task].append(item)
        elif args.task == item_task:
            task_data[item_task].append(item)
        else:
            pass
            
    logger.info(f"Loaded {len(raw_data)} total samples.")
    for task, items in task_data.items():
        logger.info(f"UUID:{test_uuid} - {task}: {len(items)} samples")

    # prompt template
    instruction_template = """{instruction}\n{question}\n"""
    
    # Iterate over each task, run inference in batches
    for task, items in task_data.items():
        start_time = time.time()
        task = task.replace(" ","_")
        output_file = os.path.join(
            args.output_path,
            f"{output_tag}Result_{args.model_name.replace('/', '_')}_{task}.jsonl"
        )
        part_output_file = output_file
        
        # 1. If continue_previous is enabled, read old files and skip already processed items
        processed_hashes = set()

        # If continue_previous is enabled, collect hashes of already processed inputs
        if not args.not_continue_previous:
            pattern = output_file
            part_files = glob.glob(pattern)
            
            logger.info(f"🔍 Found {len(part_files)} part files for continue_previous.")
                
            for part_file in part_files:
                try:
                    with open(part_file, 'r', encoding='utf-8') as f:
                        logger.info(f"open part_file: {part_file}")
                        for line in f:
                            try:
                                item = json.loads(line)
                                h = get_md5(item["input"])
                                processed_hashes.add(h)
                            except Exception as e:
                                logger.warning(f" Failed to parse line from {part_file}: {line[:50]}")
                except Exception as e:
                    logger.warning(f" Failed to read {part_file}: {e}")
                        
            logger.info(f"{len(processed_hashes)} cases are already processed samples.")
        
        if os.path.exists(part_output_file) and args.not_continue_previous:
            os.remove(part_output_file)
            logger.info(f"Remove old file:{part_output_file}")
                
        original_nums = len(items)
        items = [item for item in items if get_md5(item["input"]) not in processed_hashes]
        my_items = [item for item in items if len(item["input"]) < args.cut_off_length ]
        if args.question_num:
            logger.info(f"\n Sampling: {args.question_num} questions.")
            my_items = random.sample(my_items, args.question_num)

        cut_off_nums = len(my_items)
        
        logger.info(f"\n Processing task: {task}, output to {part_output_file}")
        logger.info(f" - Skipped {len(processed_hashes)} already processed samples.")
        logger.info(f" - Remaining {len(my_items)} to process.")
        logger.info(f" - Original: {original_nums}  After cut-off: {cut_off_nums}")
        logger.info(f"UUID:{test_uuid}\t, Original items:{original_nums}, Filtered items: {len(my_items)}")
            
        for i in tqdm(range(0, len(my_items), args.batch_size), desc=f"Task: {task}"):
            start_time = time.time()
            batch = my_items[i:i + args.batch_size]
            prompts = []
            for item in batch:
                instruction_prompt = instruction_template.format(
                    instruction=item["instruction_prompt"],
                    question=item["input"]
                )
                if not args.no_reasoning_prompt and "system_prompt" in item:
                    instruction_prompt += item["system_prompt"]
                prompts.append(instruction_prompt)
                
            batch_outputs = batch_inference(model, tokenizer, prompts, max_new_tokens=args.max_tokens)
            
            # Save results incrementally
            for item, output in zip(batch, batch_outputs):
                item["llm_response"] = output
                item["test_uuid"] = str(test_uuid)
                item["cost_time"] = time.time() - start_time

                logger.info(f"UUID:[{test_uuid}] Task [{get_md5(item['input'])}]: {item['input'][:50]} .....\n Response → {item['llm_response'][:50]}....")
                    
                with open(part_output_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
                
    logger.info(f"Process - Task:[{task}], my_items length: {len(my_items)}, Cost_time:{time.time() - start_time}")
    logger.info(f"All tasks finished!")
    
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--input_file", type=str, default="./data/degree_count_test.jsonl")
    parser.add_argument("--output_path", type=str, default="./result/")
    parser.add_argument("--task", type=str, default="all")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_tokens", type=int, default=4096)
    parser.add_argument("--cut_off_length", type=int, default=10240)
    parser.add_argument("--no_reasoning_prompt", action="store_true")
    parser.add_argument('--is_dev', action="store_true", help="dev mode")
    parser.add_argument('--not_continue_previous', action="store_true", help="do not reuse previous results")
    parser.add_argument("--question_num", type=int, default=0)
    args = parser.parse_args()

    main(args)
