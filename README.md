# GraphR²: Complexity-Aligned Hierarchical Learning for Generalizable and Compositional Graph Reasoning

Towards advancing LLMs’ ability to understand graph structures and generalize this reasoning ability to unseen graph tasks and real-world reasoning tasks.

1. We establish a **theoretically grounded graph task stratification** with a **rigorous alignment** from graph algorithmic complexity to corresponding tuning paradigms, offering theoretical guarantees for within-level generalization.

2. Building on the complexity-aware alignment, we introduce a **hierarchical training pipeline** that progressively develops compositional graph reasoning.

3. We construct **GraphR$^2$- Benchmark**, an MDP-grounded graph reasoning benchmark with high-quality reasoning and reflective annotations.

4. We release our graph reasoning model, **GraphR$^2$- LLM**. Experiments confirm that our method enhances LLMs’ reasoning abilities on graph tasks and enables generalization to unseen graph tasks and real-world reasoning tasks.


We release the codes, datasets, and trained graph reasoning LLMs in this project.

## **GraphR² Framework**

![GraphR² Framework](fig/pipline.png)

## **Usage & Download**
Our checkpoints and dataset are available at HuggingFace. You can directly download them according to the following links:

**🤖 GraphR²-LLM**

(Models ...)

**📑 GraphR²-Benchmark**

*Due to GitHub space limitations, the complete data and models will be made available for download via an alternative link after publication.*
(*Some sample results are listed in [File](Eval/pipeline_result/Samples/))

## **Results** 
![Results](fig/result1.png)



## **Quick Start**

### Initialization
```shell
git clone 
conda create --name graphR2 --file requirements.txt
conda activate graphR2
```
### Local Inference

```shell
cd Eval/old
python local_eva_aggreagation.py  --input_dir ${inference_result_dir} --model_name GraphR2 --output_dir "./eva_result"
```

### Evaluation Pipline
```python
python Eval/eva_aggregation.py  --input_dir ${inference_result_dir} --model_name GraphR2 --output_dir "./eva_result"
```
*Please check details for inference and evaluation pipline in [README](Eval/READEME.md)*

