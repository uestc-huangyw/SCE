# 🔍Overview

The official code for the paper 📃:

<p align="center">
<a href="https://aclanthology.org/2025.findings-emnlp.289.pdf">《SCE: Semantic Consistency Enhanced Reinforcement Learning for Multi-Hop Knowledge Graph Reasoning》</a>
<img src="assets/model.png">



# 🎯 Quick Start

## :one: Clone this repo

```sh
git clone https://github.com/uestc-huangyw/SCE.git
cd SCE
```



## :two: Install dependencies

```sh
# step 1: create a virtual environment
conda create -n sce python=3.8

# step 2: activate the virtual environment
conda activate sce

# step 3: install dependencies from requirements.txt
python -m pip install -r requirements.txt
```



## :three: Unzip data

UMLS, Kinship, FB15K-237, and WN18RR datasets are sourced from [MultiHop](https://github.com/salesforce/MultiHopKG), and the WD15K dataset is sourced from [BIMR](https://github.com/THU-KEG/BIMR). These datasets have been preprocessed in advance, following the methods referenced in [MultiHop](https://github.com/salesforce/MultiHopKG).

```sh
tar -xvzf data.tgz
```



## :four: ​Train models

The following commands can be used to train the proposed models and the baselines described in the paper. By default, dev set evaluation results will be printed when training terminates.

1. Train **embedding-based** models
```
./experiment-emb.sh configs/<dataset>-<emb_model>.sh --train <gpu-ID>
```
The following embedding-based models are implemented: `distmult`, `complex` and `conve`.

2. Train **RL** models (with relation semantic consistency and entity semantic consistency)
```
./experiment-rs.sh configs/<dataset>-rs.sh --train <gpu-ID> --rel --ent
```



## :five: ​Evaluate pretrained models

To evaluate a pre-trained model, simply change the `--train` flag in the commands above to `--inference`. 

For example, the following command performs inference with the RL models (policy gradient + reward shaping) and prints the evaluation results (on both dev and test sets).
```
./experiment-rs.sh configs/<dataset>-rs.sh --inference <gpu-ID> --rel --ent
```



# 📌 Citation

If you find the repository or paper helpful, please cite our work:

```sh
@inproceedings{huang-etal-2025-sce,
    title = "{SCE}: Semantic Consistency Enhanced Reinforcement Learning for Multi-Hop Knowledge Graph Reasoning",
    author = "Huang, Yanwen  and
      Liu, Yao  and
      Liu, Qiao  and
      Hou, Rui  and
      Dai, Tingting",
    booktitle = "Findings of the Association for Computational Linguistics: EMNLP 2025",
    month = nov,
    year = "2025",
    address = "Suzhou, China",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2025.findings-emnlp.289/",
    pages = "5413--5425",
    ISBN = "979-8-89176-335-7",
}
```



# 🤝 Acknowledgments

Our implementation is based on official codes of [MultiHop](https://github.com/salesforce/MultiHopKG). We sincerely appreciate their contribution.

