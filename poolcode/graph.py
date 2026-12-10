"""候选清单导出的共现图。

若两个符号至少在一张候选清单内同时出现，它们必须能彼此区分，因此对应顶点
之间连一条边。图的顶点集合是全部清单的并集；只在样本里出现、从未进入任何
清单的符号没有合法位置，构建统计时即被拒绝。

内部使用整数位掩码表示邻接集合与禁用集合，供精确着色的分支限界使用。
"""
from collections.abc import Iterator, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class CoGraph:
    """以固定符号序排列的共现图。

    ``order`` 是按序号排序的全部符号；``neighbors[i]`` 是 ``order[i]`` 的
    邻接顶点在位掩码中的集合。
    """

    order: tuple[int, ...]
    neighbors: tuple[int, ...]

    @property
    def vertex_count(self) -> int:
        return len(self.order)

    def index_of(self, symbol: int) -> int:
        # 顶点规模有限，直接定位；调用方通常已经持有该下标。
        return self.order.index(symbol)


def build_graph(symbols: Sequence[int], lists: Sequence[Sequence[int]]) -> CoGraph:
    """根据候选清单集合构建共现图。

    样本中出现的每个符号都必须属于至少一张清单，否则写入端永远无法为它选择
    合法位置，这里提前拒绝。清单之间互为子集时自动合并边集。
    """
    order = tuple(sorted(symbols))
    position = {symbol: index for index, symbol in enumerate(order)}
    adjacency = [0] * len(order)
    covered = [False] * len(order)
    for candidate in lists:
        indices = []
        for symbol in candidate:
            if symbol not in position:
                raise ValueError(
                    f'候选清单包含未知符号 {symbol}，请先把它纳入清单并集后再学习模型')
            indices.append(position[symbol])
        for vertex in indices:
            covered[vertex] = True
        for left in indices:
            for right in indices:
                if left != right:
                    adjacency[left] |= 1 << right
    missing = [order[index] for index, seen in enumerate(covered) if not seen]
    if missing:
        raise ValueError(
            f'符号 {missing} 出现在样本中但不属于任何候选清单，无法保证可区分性')
    return CoGraph(order=order, neighbors=tuple(adjacency))


def _bits(mask: int) -> Iterator[int]:
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low


# 便于其它模块复用的位迭代器。
bits = _bits
