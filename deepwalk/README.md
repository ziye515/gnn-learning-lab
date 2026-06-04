# DeepWalk Node Embedding

本项目实现一个轻量版 DeepWalk，用于理解“随机游走 + Skip-gram”如何把图结构学习成节点向量。

## 目标

- 从图中生成随机游走序列
- 根据 walk 序列构造 Skip-gram 训练样本
- 使用 PyTorch 实现 negative sampling 训练节点 embedding
- 保存节点向量
- 使用 PCA 可视化 embedding
- 输出相似节点结果

## 文件结构

```text
deepwalk/
  README.md
  deepwalk.py
  deepwalk.ipynb
  requirements.txt
  results/
```

## 快速运行

使用 Karate Club 示例图：

```powershell
cd D:\图神经网络代码实践\deepwalk
..\.venv-pytorch\Scripts\python.exe deepwalk.py --dataset karate --epochs 5
```

使用三国关系数据：

```powershell
..\.venv-pytorch\Scripts\python.exe deepwalk.py --dataset triples --input ..\data\openkg_sanguoyanyi\triples_clean.csv --max-edges 3000 --max-nodes 500 --epochs 3
```

## DeepWalk 核心思想

DeepWalk 将图上的随机游走序列看成句子，将节点看成词：

```text
图结构 -> 随机游走序列 -> Skip-gram 训练 -> 节点 embedding
```

例如一条 walk：

```text
刘备 -> 关羽 -> 张飞 -> 刘备 -> 诸葛亮
```

就可以类比为自然语言中的一句话。经常出现在相似上下文中的节点，会被学习成相近的向量。

## 输出结果

```text
results/walks.txt
results/embeddings.csv
results/embedding_2d.csv
results/embedding_pca.png
results/nearest_neighbors.csv
```

## 和 GNN 的关系

DeepWalk 不是 GNN，因为它没有显式的神经网络 message passing 层。但它是图表示学习的重要基础，有助于理解：

- 图结构如何转成训练样本
- 节点 embedding 是什么
- 为什么邻域结构会影响表示
- 后续 GCN/GAT 的节点表示学习和它有什么区别
