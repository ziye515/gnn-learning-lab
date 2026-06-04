# GNN Node Classification on Cora

本项目复现 CS224W 中最核心的节点分类任务：在 Cora 引文网络上对比 `MLP / GCN / GraphSAGE / GAT`。

## 任务目标

Cora 是一个论文引用网络：

- 节点：论文
- 边：论文之间的引用关系
- 节点特征：词袋特征
- 标签：论文主题类别

模型任务是根据图结构和节点特征预测论文类别。

## 项目结构

```text
gnn-node-classification/
  README.md
  config.yaml
  dataset.py
  models.py
  metrics.py
  train.py
  eval.py
  visualize.py
  gnn_node_classification.ipynb
  requirements.txt
  checkpoints/
  results/
```

## 环境

推荐使用工作区已有环境：

```powershell
cd D:\图神经网络代码实践
.\.venv-pytorch\Scripts\activate
```

安装依赖：

```powershell
pip install -r gnn-node-classification\requirements.txt
```

## 训练

训练 GCN：

```powershell
cd D:\图神经网络代码实践\gnn-node-classification
..\.venv-pytorch\Scripts\python.exe train.py --model gcn --epochs 200
```

训练四个模型：

```powershell
..\.venv-pytorch\Scripts\python.exe train.py --model mlp --epochs 200
..\.venv-pytorch\Scripts\python.exe train.py --model gcn --epochs 200
..\.venv-pytorch\Scripts\python.exe train.py --model sage --epochs 200
..\.venv-pytorch\Scripts\python.exe train.py --model gat --epochs 200
```

也可以直接使用配置文件默认参数：

```powershell
..\.venv-pytorch\Scripts\python.exe train.py --config config.yaml --model gcn
```

## 评估

```powershell
..\.venv-pytorch\Scripts\python.exe eval.py --model gcn --checkpoint checkpoints\best_gcn.pt
```

## 可视化

可视化节点 embedding：

```powershell
..\.venv-pytorch\Scripts\python.exe visualize.py --model gcn --checkpoint checkpoints\best_gcn.pt
```

输出：

```text
results/embedding_gcn.png
results/embedding_gcn.csv
```

## 输出结果

训练后会生成：

```text
checkpoints/best_{model}.pt
results/history_{model}.csv
results/curve_{model}.png
results/summary.csv
```

## 实验表格

| Model | Val Acc | Test Acc | Notes |
|---|---:|---:|---|
| MLP | 0.616 | 0.580 | 只使用节点特征，不使用图结构 |
| GCN | 0.810 | 0.829 | 平滑聚合邻居信息 |
| GraphSAGE | 0.800 | 0.813 | 邻居采样/聚合思想 |
| GAT | 0.814 | 0.835 | 注意力加权邻居信息 |

当前结果来自 CPU 环境下的 Cora 训练，参数为 `hidden_dim=64`、`dropout=0.5`、`lr=0.01`、`weight_decay=0.0005`，最多 200 epoch，并使用 validation accuracy 做 early stopping。

## 核心理解

四个模型的区别：

- `MLP`：只看节点特征，不看边
- `GCN`：平均式聚合邻居特征
- `GraphSAGE`：学习式邻居聚合，适合归纳学习
- `GAT`：用 attention 学习不同邻居的重要性

这个项目完成后，就可以继续做：

```text
link-prediction
graph-classification
heterogeneous-graph-learning
```
