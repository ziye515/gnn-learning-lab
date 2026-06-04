# Random Walk on Graphs

本项目用于练习图表示学习中的随机游走。DeepWalk、Node2Vec 等方法都依赖随机游走把图结构转成节点序列，再把节点序列当作“句子”来学习 embedding。

## 目标

- 构建图数据
- 实现普通随机游走
- 实现带 `p/q` 参数的 node2vec 风格偏置随机游走
- 保存游走序列
- 统计节点访问频率
- 可视化访问频率最高的节点

## 文件结构

```text
random-walk/
  README.md
  random_walk.py
  random_walk.ipynb
  requirements.txt
  results/
```

## 快速运行

使用 Karate Club 示例图：

```powershell
cd D:\图神经网络代码实践\random-walk
..\.venv-pytorch\Scripts\python.exe random_walk.py --dataset karate --num-walks 10 --walk-length 20
```

使用三国人物关系数据：

```powershell
..\.venv-pytorch\Scripts\python.exe random_walk.py --dataset triples --input ..\data\openkg_sanguoyanyi\triples_clean.csv --num-walks 5 --walk-length 20 --max-edges 3000
```

## 关键参数

- `--num-walks`: 每个节点作为起点生成多少条 walk
- `--walk-length`: 每条 walk 的长度
- `--p`: 返回上一节点的惩罚参数
- `--q`: 向外探索的控制参数

直观理解：

```text
p 小：更容易回到上一个节点
q 小：更倾向向远处探索，类似 DFS
q 大：更倾向在局部邻域游走，类似 BFS
```

## 输出结果

```text
results/walks.txt
results/visit_frequency.csv
results/visit_frequency.png
```

## 和 DeepWalk 的关系

DeepWalk 的核心流程是：

```text
图 -> 随机游走序列 -> Skip-gram -> 节点向量
```

本项目完成的是前半部分：从图生成节点序列。
