# Project Index

This repository contains CS224W-style graph learning practice projects.

## 1. Graph Structure Analysis

Path:

```text
graph-structure-analysis/
```

Core files:

```text
graph_analysis.py
graph_analysis.ipynb
README.md
```

Run:

```powershell
cd graph-structure-analysis
python graph_analysis.py --dataset karate
```

## 2. Random Walk

Path:

```text
random-walk/
```

Core files:

```text
random_walk.py
random_walk.ipynb
README.md
```

Run:

```powershell
cd random-walk
python random_walk.py --dataset karate --num-walks 3 --walk-length 10
```

## 3. DeepWalk

Path:

```text
deepwalk/
```

Core files:

```text
deepwalk.py
deepwalk.ipynb
README.md
```

Run:

```powershell
cd deepwalk
python deepwalk.py --dataset karate --epochs 5
```

## 4. GNN Node Classification

Path:

```text
gnn-node-classification/
```

Core files:

```text
train.py
eval.py
visualize.py
models.py
gnn_node_classification.ipynb
README.md
```

Run:

```powershell
cd gnn-node-classification
python train.py --model gcn --epochs 200
```

Current Cora results:

| Model | Val Acc | Test Acc |
|---|---:|---:|
| MLP | 0.616 | 0.580 |
| GCN | 0.810 | 0.829 |
| GraphSAGE | 0.800 | 0.813 |
| GAT | 0.814 | 0.835 |

## Suggested Next Projects

```text
link-prediction
graph-classification
knowledge-graph-completion
heterogeneous-graph-learning
food-risk-hetero-gnn
```
