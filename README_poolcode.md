# poolcode · 多站共享码字的最小经验熵归档

各站只持有本地原始样本与候选清单，联合学习**一套**共享编码模型：从未在同一张
候选清单内共现的符号可以共用同一个码字，使全批样本编码后的码字经验熵最低。
模型随多帧归档携带；读者任选一帧，只凭归档与自己掌握的该帧逐位置候选清单，
就能按原顺序无损还原符号。实现只依赖 Python 3.11 标准库。

## 问题如何变成图着色

若两个符号至少在一张候选清单内同时出现，它们必须能彼此区分，于是在**共现图**
中连一条边。可以共用码字的符号恰是图中的一个独立集，即同一种“颜色”。因此：

- 合法编码 ⇔ 共现图的正常着色；
- 颜色类数的最小值 = 色数 χ；
- 目标 = 在所有 χ 色着色中，让各类全局计数分布的经验熵
  `H = -Σ (n_k/N) log2(n_k/N)` 最小。

最优着色总能用恰好 χ 种颜色达到：任何能用更少颜色合并的两类之间没有边，合并
只会因熵的凹性把经验熵进一步降低（论证见 `PROJECT_SPEC.md`）。

求解分两步，全部规则确定：DSATUR 分支限界求 χ，再枚举规范 χ 色着色取熵最低者，
浮点分接近平局时切换 60 位十进制算术，完全相等的目标值按规范颜色向量字典序
打破。因此**同一批样本无论怎样分站、合并顺序如何，模型逐字节相同**。

## 数据不出站的工作流

```sh
# 每个站点本地执行，只导出聚合计数与清单（不含任何位置信息）
python3 -I -m poolcode localstats --symbols siteA.txt --lists lists.txt --output a.pcs
python3 -I -m poolcode localstats --symbols siteB.txt --lists lists.txt --output b.pcs

# 任意一方合并并训练
python3 -I -m poolcode merge a.pcs b.pcs --output all.pcs
python3 -I -m poolcode train --stats all.pcs --output model.pcm

# 写入端：模型 + 原符号 + 逐位置清单 -> 随附模型的多帧归档
python3 -I -m poolcode encode --model model.pcm --output archive.pca \
  --frame one:f1_sym.txt:f1_lists.txt \
  --frame two:f2_sym.txt:f2_lists.txt

# 读者：任选一帧，凭归档与该帧逐位置清单还原
python3 -I -m poolcode decode --archive archive.pca --frame 1 \
  --lists f2_lists.txt --output f2_back.txt

# 检查与模型查看
python3 -I -m poolcode inspect --archive archive.pca
python3 -I -m poolcode model --model model.pcm
```

文本格式：样本文件每行一个整数符号；清单文件每个非空行是一张清单，行内符号以
空白分隔。归档内的清单是去重排序的**清单集合**；编解码使用保留行序与重复行的
**逐位置清单序列**。

## 库 API

```python
from poolcode import (local_stats, merge_stats, train, write_archive,
                      open_archive, decode_archive, decode_frame)

stats = merge_stats([local_stats(site_a_symbols, lists),
                     local_stats(site_b_symbols, lists)])
result = train(stats)
blob = write_archive(result.model, [('one', symbols, position_lists)])
archive = open_archive(blob)
frame = archive.frame(0)
recovered = decode_frame(archive.model, frame.payload,
                         frame.valid_bits, position_lists)
```

## 验证

```sh
python3 -m compileall -q poolcode tests
python3 -m unittest -v tests.test_poolcode
```

测试含对小图的全枚举暴力对照：色数、最小熵值与平局选择都与穷举结果逐例一致，
并覆盖分站不变性、未观测符号、空帧、单符号字母表、损坏归档拒绝与求解预算。

## 安全说明

样本与清单属于不可信输入，应放在独立目录并以隔离模式运行
（`python3 -I`），库本身只从显式路径读取数据，不会把数据目录加入模块搜索路径。
