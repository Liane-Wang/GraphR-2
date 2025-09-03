## Inference

### Aggregation Inference


### L1

```bash
python ./inference.py \
    --model_name "Qwen/Qwen2.5-3B-Instruct" \
    --input_file ./data/l1_test.jsonl \
    --output_path ./result/qwen2.5/aggregation \
    --cut_off_length 10240 \
    --batch_size 4 \
    --question_num 10
```

### L2

* Decision task

```bash
python ./inference.py \
    --model_name "Qwen/Qwen2.5-3B-Instruct" \
    --input_file ./data/l2_decision_test.jsonl \
    --output_path ./result/qwen2.5/aggregation \
    --cut_off_length 10240 \
    --batch_size 4
```

* Search task

```bash
python ./inference.py \
    --model_name "Qwen/Qwen2.5-3B-Instruct" \
    --input_file ./data/l2_search_test.jsonl \
    --output_path ./result/qwen2.5/aggregation \
    --cut_off_length 10240 \
    --batch_size 4
    
```

### L3

* Decision task

```bash
python ./inference.py \
    --model_name "Qwen/Qwen2.5-7B-Instruct" \
    --input_file ./data/l3_decision_test.jsonl \
    --output_path ./result/qwen2.5/aggregation \
    --cut_off_length 10240 \
    --batch_size 4
```

* Search task

```bash
python ./inference.py \
    --model_name "Qwen/Qwen2.5-7B-Instruct" \
    --input_file ./data/l3_search_test.jsonl \
    --output_path ./result/qwen2.5/aggregation \
    --cut_off_length 10240 \
    --batch_size 4
```


## Aggregation Evaluation

Evaluate the inference results of the model under the **aggregation** directory.

### evaluation pipline
```python
python eva_aggregation.py  --input_dir ${inference_result_dir} --model_name qwen3 --output_dir "./eva_result"
```

### local inference
```shell
cd old
python local_eva_aggreagation.py  --input_dir ${inference_result_dir} --model_name qwen3 --output_dir "./eva_result"
```
