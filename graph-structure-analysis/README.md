# Graph Structure Analysis

本项目用于完成图神经网络学习前的图结构分析基本功：会建图、会计算网络统计指标、会做中心性分析、会画图、会导出实验结果。

## 目标

- 从边列表或三元组数据构建图
- 统计节点数、边数、密度、连通分量等基础指标
- 计算 degree、betweenness、closeness、eigenvector、PageRank
- 进行简单社区发现
- 输出 CSV 表格和可视化图片

## 文件结构

```text
graph-structure-analysis/
  README.md
  graph_analysis.py
  graph_analysis.ipynb
  requirements.txt
  results/
```

## 环境

推荐使用工作区中的 PyTorch 环境：

```powershell
cd D:\图神经网络代码实践
.\.venv-pytorch\Scripts\activate
```

安装依赖：

```powershell
pip install -r graph-structure-analysis\requirements.txt
```

## 快速运行

使用内置 Karate Club 示例图：

```powershell
cd D:\图神经网络代码实践\graph-structure-analysis
..\.venv-pytorch\Scripts\python.exe graph_analysis.py --dataset karate
```

使用当前工作区已有的三国关系数据：

```powershell
..\.venv-pytorch\Scripts\python.exe graph_analysis.py --dataset triples --input ..\data\openkg_sanguoyanyi\triples_clean.csv
```

## 输出结果

运行后会生成：

```text
results/graph_summary.csv
results/centrality.csv
results/communities.csv
results/degree_distribution.png
results/network_overview.png
```

## 核心理解

图结构分析不是 GNN，但它是 GNN 的前置能力。进入 GCN、GAT、GraphSAGE 之前，至少要能回答：

- 图里有多少节点和边？
- 哪些节点最重要？
- 图是否连通？
- 是否存在明显社区？
- 节点度分布是否长尾？

这些问题会影响后续模型选择、采样策略和结果解释。
