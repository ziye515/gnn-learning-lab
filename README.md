# GNN Learning Lab

图神经网络代码实践仓库，按照 CS224W 学习路线逐步完成：

```text
Graph structure analysis -> Random walk -> DeepWalk -> GNN node classification
```

当前仓库重点不是堆模型名字，而是训练自己独立完成图学习项目的能力：

- 能构建图数据
- 能分析图结构
- 能实现随机游走
- 能理解并实现 DeepWalk
- 能使用 PyTorch Geometric 复现节点分类
- 能整理实验表格、曲线和 README

## Projects

| Project | Topic | Main Output |
|---|---|---|
| `graph-structure-analysis` | 图结构分析 | centrality, community, graph summary |
| `random-walk` | 随机游走 | walk sequences, visit frequency |
| `deepwalk` | 节点嵌入 | node embeddings, PCA visualization |
| `gnn-node-classification` | Cora 节点分类 | MLP vs GCN vs GraphSAGE vs GAT |

## Environment

Recommended:

```powershell
python -m venv .venv-pytorch
.\.venv-pytorch\Scripts\activate
python -m pip install -U pip
```

Install dependencies for each project:

```powershell
pip install -r graph-structure-analysis\requirements.txt
pip install -r random-walk\requirements.txt
pip install -r deepwalk\requirements.txt
pip install -r gnn-node-classification\requirements.txt
```

## Quick Start

Graph structure analysis:

```powershell
cd graph-structure-analysis
python graph_analysis.py --dataset karate
```

Random walk:

```powershell
cd random-walk
python random_walk.py --dataset karate --num-walks 3 --walk-length 10
```

DeepWalk:

```powershell
cd deepwalk
python deepwalk.py --dataset karate --epochs 5
```

GNN node classification:

```powershell
cd gnn-node-classification
python train.py --model gcn --epochs 200
```

## Cora Results

Current Cora node classification results:

| Model | Val Acc | Test Acc |
|---|---:|---:|
| MLP | 0.616 | 0.580 |
| GCN | 0.810 | 0.829 |
| GraphSAGE | 0.800 | 0.813 |
| GAT | 0.814 | 0.835 |

## Next Steps

Planned CS224W-style projects:

- link prediction
- graph classification
- knowledge graph completion
- heterogeneous graph learning
- food safety risk prediction prototype
