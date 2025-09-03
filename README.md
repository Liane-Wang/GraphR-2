# GraphR²: A Hierarchical Learning Framework for Generalizable Graph Reasoning in LLMs Driven by MPC Complexity Alignment

Towards advancing LLMs’ ability to understand graph structures and generalize this reasoning ability to unseen graph tasks and real-world reasoning tasks.

This paper proposed **GraphR²**: a hierarchical learning framework for generalizable graph reasoning in LLMs driven by massively parallel computations (MPC) complexity alignment. Specifically, we:

1. Introduce a theoretically grounded taxonomy that enables LLMs to generalize across classes of graph tasks, thereby removing the need for task-specific fine-tuning; 

2. Propose a taxonomy-driven hierarchical learning pipeline that combines graph-specific supervised fine-tuning (SFT) and reinforcement learning (RL) to enhance compositional reasoning by leveraging algorithmic knowledge acquired from simpler classes; 

3. Introduce GraphR²-Data, a high-quality dataset with stepwise reasoning and reflective thinking annotations to advance LLMs’ complex reasoning capabilities on fundamental graph problems.


We release the codes, datasets, and trained graph reasoning LLMs in this project.

## **GraphR² Framework**

![GraphR² Framework](fig/pipline.jpg)

## **Usage & Download**
Our checkpoints and dataset are available at HuggingFace. You can directly download them according to the following links:

**🤖 GraphR²-LLM (Models)**

**📑 GraphR²-Data (Datasets)**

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

## **Your Own GraphR²-Data Generation**


1. Set up Freebase database
> Freebase database set up can refer to this [link](https://github.com/DataArcTech/ToG/tree/main/Freebase)
2. Sampling your own subgraphs
3. Running code for each graph algorithm in the file GraphR-2_Data 