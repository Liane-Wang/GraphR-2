#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
PPO Reward API Server
This server is used to receive PPO training requests from LlamaFactory and return scores
"""

import json
import logging
from typing import List, Dict, Any, Union
import re
from flask import Flask, request, jsonify
import torch
import pickle
import hashlib
from acc import extract_entity_mini, check_result, extract_degree
from utils import (get_logger, extract_DCD, extract_ORD, 
                       extract_MST, compare_MST, 
                       extract_SSSP, evaluate_SSSP,
                       extract_MC,evaluate_MC,
                       evaluate_MVC, extract_MVC)
from prompt import PROMPT
import os
from hash_data import use_keys
import random
import requests
import openai
import editdistance
import ast


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = Flask(__name__)

calling_record_dir = './calling_record_{suffix}.jsonl'

MODEL = "MODEL"
USE_LLM = False
LLM = None

with open('./hash_dict_l3.pkl', 'rb') as f:
    hash_dict = pickle.load(f)

def extract_result(text, args):
    if args == "directed_cycle_detection":
        answer = extract_DCD(text)
        answer = answer.lower() == "true"
        
    elif args == "ord":
        answer = extract_ORD(text)
        answer = answer.lower() == "true"
        
    elif args == "mst":
        answer = extract_MST(text)
        
    elif args == "sssp":
        answer = extract_SSSP(text)
    
    elif args == "maximum clique":
        answer = extract_MC(text)

    elif args == "minimum vertex cover":
        answer = extract_MVC(text)
        
    return answer


def check_result(llm_result, ground_truth, args):
    if llm_result is None or ground_truth is None:
        return 0
    try:
        if args == "directed_cycle_detection":
            ground_truth = ground_truth.lower() == "true"
            if llm_result == ground_truth:
                return True
            return False
        
        elif args == "ord":
            ground_truth = ground_truth.lower() == "true"
            if llm_result == ground_truth:
                return True
            return False
            
        elif args == "mst":
            _answer_list = ast.literal_eval(ground_truth) 
            _answer_list = [(re.sub(r'[^a-zA-Z0-9]', '', a), re.sub(r'[^a-zA-Z0-9]', '', b),c) for (a, b,c) in _answer_list]
            llm_result = [(re.sub(r'[^a-zA-Z0-9]', '', a), re.sub(r'[^a-zA-Z0-9]', '', b),c) for (a, b,c) in llm_result]
            mst_result = compare_MST(llm_result, _answer_list)
            #logger.info(f"mst_result:{mst_result}")
            return mst_result
            
        elif args == "sssp":
            sssp_result = evaluate_SSSP(llm_result, ground_truth)
            return sssp_result >= (1 - 1e6) 

        elif args == "maximum clique":
            res_dict = evaluate_MC(llm_result, ground_truth)
            return min(1,max(0, res_dict['correct_number']/max(res_dict['ground_truth_number'],res_dict['llm_number'])))

        elif args == "minimum vertex cover":
            res_dict = evaluate_MVC(llm_result, ground_truth)
            return min(1,max(0, res_dict['correct_number']/max(res_dict['ground_truth_number'],res_dict['llm_number'])))

    except Exception as err:
        logger.error(f"{args} Error:{err}\n llm_result:{llm_result}\n ground_truth: {ground_truth}")
        
    return 0

def if_answer_match(llm_response, ans, _type):
    '''
    reward: 0/1
    '''
    res = check_result(extract_result(llm_response, _type), ans['_answer'], _type)
    
    with open(calling_record_dir, 'a') as f:
        f.write(json.dumps({
            'hash_key': ans['hash_key'],
            'func': 'if_answer_match',
            'llm_response': llm_response,
            'reward': res,
        }) + '\n')
        
    return {"if_answer_match": res}

def llm_for_reasoning_quality(llm_response, ans, _type, llm_url='http://localhost:8080/v1', key='mdi'):
    keys = [
        'KEY'
    ]
    key = random.choice(keys)
    client = openai.OpenAI(
        base_url=llm_url,
        api_key=key,
        timeout=3000,
    )
    try:
        rd = random.randint(1, 2)
        grd = ans['_response_algorithm' + str(rd)] if '_response_algorithm' + str(rd) in ans else ans['_response_algorithm1']
        
        grd_thinking = []
        search = re.findall(r'<thinking>(.*?)</thinking>', grd, re.DOTALL)
        if search:
            for s in search:
                content = s
                # content = content.replace('<thinking>', ' ')
                # content = content.replace('</thinking>', '. ')
                grd_thinking.append(content)
        grd_thinking = ' '.join(grd_thinking)
        model_thinking = []
        search = re.findall(r'thinking(.*?)/thinking', llm_response, re.DOTALL)
        if search:
            for s in search:
                content = s
                # content = content.replace('<thinking>', ' ')
                # content = content.replace('</thinking>', '. ')
                model_thinking.append(content)
        model_thinking = ' '.join(model_thinking)
        
        
        problem = ans['input']
        cont = PROMPT.format(
            problem=problem,
            answer=grd_thinking,
            context=model_thinking,
        )
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful assistant."
                },
                {
                    "role": "user",
                    "content": cont
                },
            ],
            n=1,
            max_tokens=16384,
            extra_body={
            "top_k": 20, 
            #"chat_template_kwargs": {"enable_thinking": False},
        },
        )
        responses = response.choices[0].message.content
        
        with open(calling_record_dir, 'a') as f:
            f.write(json.dumps({
                'hash_key': ans['hash_key'],
                'func': 'llm_for_reasoning_quality',
                'llm_response': llm_response,
                'reward': responses,
                'grd_thinking': grd_thinking,
                'model_thinking': model_thinking,
                'query': cont,
                'gpt_response': responses
            }) + '\n')
        
        scores = responses.split(',')
        scores = [float(score.strip()) for score in scores if score.strip().replace('.', '', 1).isdigit()]
    except Exception as e:
        logger.error(f"Error in llm_for_reasoning_quality: {e}")
        scores = [0, 0, 0]
        
    return {'llm_for_reasoning_quality': sum(scores)/len(scores) if scores else 0}

def edit_distance_for_reward(llm_response, ans, _type):

    rd = random.randint(1, 2)
    grd = ans['_response_algorithm' + str(rd)] if '_response_algorithm' + str(rd) in ans else ans['_response_algorithm1']
    problem = ans['input']
    _grd = grd.replace('\n', ' ')
    _grd = _grd.replace(',', '')
    _grd = _grd.replace('.', '')
    _llm_response = llm_response.replace('\n', ' ')
    _llm_response = _llm_response.replace(',', '')
    _llm_response = _llm_response.replace('.', '')

    distance = editdistance.eval(_grd, _llm_response)
    max_len = max(len(_grd), len(_llm_response))
    if max_len == 0:
        return {'edit_distance_for_reward': 0}
    else:
        return {'edit_distance_for_reward': 1 - distance / max_len}



def reward_fuse(reward_dict):
    temp_reward = 0
    for k, v in reward_dict.items():
        temp_reward += v
    return temp_reward


def calculate_rewards(messages: List[str]) -> List[float]:

    logger.info(f"Received {len(messages)} messages for scoring")
    logger.info(f"Message content: {messages}")
    reward_func_list = [
        if_answer_match,
        #llm_for_reasoning_quality,
        #edit_distance_for_reward
    ]
    if USE_LLM:
        reward_func_list.append(llm_for_reasoning_quality)
        
    rewards = []
    for msg in messages:
        try:
            # find content bewteen <|im_start>user -- <im_end> and remove \s, calculate hash
            # response = re.search(r'<\|im_start\>user(.*?)<\|im_end\>', msg, re.DOTALL)
            # ans = hash_dict.get(hash_key)
            if LLM == 'Gemma':
                response = re.search(r'\n\nTask(.*?)\<end_of_turn\>', msg, re.DOTALL)
                #response = re.search(r'\<\|start_header_id\|\>user\<\|end_header_id\|\>(.*?)\<\|eot_id\|\>', msg, re.DOTALL)
                response = 'Task'+response.group(1)
                
            elif LLM == 'Llama':
                response = re.search(r'\<\|start_header_id\|\>user\<\|end_header_id\|\>(.*?)\<\|eot_id\|\>', msg, re.DOTALL)
                response = response.group(1)

            elif LLM == 'Qwen':
                response = re.search(r'<\|im_start\>user(.*?)<\|im_end\>', msg, re.DOTALL)
                response = response.group(1)

            response = re.sub(r'\s+', '', response)
            response = re.sub(r"[^a-zA-Z0-9\-\.\'\"\_<>,:!&?#/{}()]",'',response)

            # Hash the input and instruction prompt
            hash_key = hashlib.sha256((response).encode()).hexdigest()
            if hash_key not in hash_dict.keys():
                logger.warning("no match")

            ans, _type = hash_dict.get(hash_key, (None, None))
            ans.update({'hash_key': hash_key})
            

            if LLM == 'Gemma':
                llm_response = re.search(r'\<start_of_turn\>model(.*?)$', msg, re.DOTALL)
            elif LLM == 'Llama':
                llm_response = re.search(r'\<\|start_header_id\|\>assistant\<\|end_header_id\|\>(.*?)$', msg, re.DOTALL)
            elif LLM == 'Qwen':
                llm_response = re.search(r'\<\|im_start\|\>assistant(.*?)$', msg, re.DOTALL)

            try:
                llm_response = llm_response.group(1)
            except:
                llm_response = ''
            # if '<|im_end|>' in llm_response:
            #     llm_response = re.sub(r'<|im_end|>', '', llm_response)
            # else:
            #     logger.warning(f"truncated llm_response")
            if '<end_of_turn>' in llm_response:
                llm_response = re.sub(r'\<end_of_turn\>', '', llm_response)
            else:
                logger.warning(f"truncated llm_response")
            
            #llm_response = llm_response.group(1)
            _temp = {}
            
            for reward_func in reward_func_list:
                # Calculate reward
                _temp.update(reward_func(llm_response, ans, _type))

            corr = reward_fuse(_temp)

            rewards.append(float(corr))
        except:
            rewards.append(0.0)
    return rewards

def _calculate_rewards(messages: List[str]) -> List[float]:
    """
    Calculate reward scores
    
    Parameters:
        messages: List of model-generated responses
    
    Returns:
        A list containing the reward score corresponding to each message
    """
    # Call scoring function
    pass



@app.route('/reward', methods=['POST'])
def reward():
    """Handle reward calculation requests"""
    try:
        data = request.json
        model = data.get('model', 'unknown')
        messages = data.get('messages', [])
        
        logger.info(f"Received reward calculation request from model {model}, with {len(messages)} messages")
        
        # Calculate reward scores
        scores = calculate_rewards(messages)
        
        # Return scores
        response = {
            "model": model,
            "scores": scores
        }
        
        return jsonify(response)
    
    except Exception as e:
        logger.error(f"Error processing request: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({"status": "healthy"}), 200

def start_server(host: str = '0.0.0.0', port: int = 8000):
    """Start server"""
    logger.info(f"Starting PPO reward server, listening on: {host}:{port}")
    app.run(host=host, port=port)

if __name__ == "__main__":
    # Default listening on port 8000 on all network interfaces
    import argparse
    import time
    parser = argparse.ArgumentParser(description="Start PPO reward API server")
    parser.add_argument('--model', type=str, default="gpt-3.5-turbo",
                        help="used reward model")
    
    parser.add_argument('--use-llm', action='store_true',
                        help="if use LLM as reward model")
    
    parser.add_argument('--llm', type=str, default='Qwen',
                        help="trained LLM type: Qwen, Llama, Gemma")
    
    args = parser.parse_args()
    date = time.strftime("%Y-%m-%d", time.localtime())
    MODEL = args.model
    calling_record_dir = calling_record_dir.format(suffix=MODEL + '_' + date)
    USE_LLM =  args.use_llm
    LLM = args.llm
    start_server(port=8001)