# hash 'input' + 'instruction_prompt', reflect to '_answer'
import hashlib
import re
import tqdm
import json
import pickle
datapath = ['./GraphR-2/GraphR-2_Data/l3/l3_decision_test.jsonl', './GraphR-2/GraphR-2_Data/l3/l3_decision_train.jsonl',
            './GraphR-2/GraphR-2_Data/l3/l3_search_test.jsonl', './GraphR-2/GraphR-2_Data/l3/l3_search_train.jsonl',]

use_keys = ['_answer','_response_algorithm1','_response_alogrithm2']

#stream reading & hashing 
hash_dict = {}
if __name__ == '__main__':
    for path in datapath:
        with open(path, 'r') as f:
            for line in tqdm.tqdm(iter(f.readline, '')):
                data = json.loads(line)
                _type = data['task']
                input_text = data['input']
                instruction_prompt = data['instruction_prompt'] 
                text = instruction_prompt + input_text 
                text = re.sub(r'\s+', '', text)
                text = re.sub(r"[^a-zA-Z0-9\-\.\'\"\_<>,:!&?#/{}()]", '', text)
                # Hash the input and instruction prompt
                hash_key = hashlib.sha256((text).encode()).hexdigest()
                base = (
                    {
                        key: data[key]
                        for key in use_keys if key in data
                    }
                    , _type)
                base[0]['instruction_prompt'] = instruction_prompt
                base[0]['input'] = input_text
                # Store the hash key and corresponding answer
                if hash_key in hash_dict:
                    assert base[0] == hash_dict[hash_key][0], f"Hash collision detected for key {hash_key}: {base[0]} vs {hash_dict[hash_key][0]}"
                hash_dict[hash_key] = base

    # Save the hash dictionary to a file
    with open('hash_dict_l3.pkl', 'wb') as f:
        pickle.dump(hash_dict, f)