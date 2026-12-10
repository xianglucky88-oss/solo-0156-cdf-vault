"""χ 色规范着色的精确枚举与最小熵选择。

枚举按固定的全局顶点下标顺序（即符号字典序）逐个着色：

* 新颜色只能是“当前已用颜色数”这一个编号，因此每个颜色划分恰好生成一次，
  颜色编号天然规范（颜色 k 的首点下标严格递增），不存在重复划分；
* 超过 χ 色立即剪枝；尝试新颜色前用贪心团下界确认剩余未着色顶点仍能在剩余
  颜色内完成，否则该分支无解；
* 叶子上计算各类权重的经验熵，严格更优才替换；熵完全相等时按规范颜色向量
  的字典序取较小者，保证同样最优时模型唯一。

完全无边的图（χ=1）直接给全零着色；孤立点在一般图中照常参与枚举，由于它不
阻断任何颜色，搜索只会在线性规模的分支中进行，并自然落入对熵最优的类。
"""
from collections.abc import Sequence

from .chromatic import SolverLimit, greedy_clique
from .entropy import prefer
from .graph import CoGraph, bits


def minimum_entropy_coloring(graph: CoGraph, weights: Sequence[int],
                             chromatic: int, max_nodes: int
                             ) -> tuple[tuple[int, ...], int]:
    """返回 ``(每个顶点的规范颜色编号, 搜索节点数)``。

    ``weights[i]`` 是顶点 ``graph.order[i]`` 的全局出现次数，允许为零
    （清单中声明但本批未出现的符号）。
    """
    n = graph.vertex_count
    if n == 0:
        return (), 0
    if chromatic == 1:
        return tuple(0 for _ in range(n)), 1
    search = _Enumeration(graph, weights, chromatic, (1 << n) - 1, max_nodes)
    search.run()
    # best_vector 在叶子接收时即为不可变副本，回溯撤回不影响它。
    return search.best_vector, search.nodes


class _Enumeration:
    __slots__ = ('graph', 'weights', 'chromatic', 'vertices', 'max_nodes', 'nodes',
                 'color_of', 'class_members', 'class_weights', 'class_count',
                 'best_vector', 'best_weights')

    def __init__(self, graph: CoGraph, weights: Sequence[int], chromatic: int,
                 vertex_mask: int, max_nodes: int):
        self.graph = graph
        self.weights = weights
        self.chromatic = chromatic
        self.vertices = tuple(bits(vertex_mask))
        self.max_nodes = max_nodes
        self.nodes = 0
        self.color_of = [-1] * graph.vertex_count
        self.class_members = [0] * graph.vertex_count
        self.class_weights = [0] * graph.vertex_count
        self.class_count = 0
        self.best_vector: tuple[int, ...] | None = None
        self.best_weights: tuple[int, ...] | None = None

    def run(self) -> None:
        self._expand(0)
        if self.best_vector is None:
            raise SolverLimit('未在预算内找到合法着色，请提高 --max-nodes')

    def _expand(self, position: int) -> None:
        self.nodes += 1
        if self.nodes > self.max_nodes:
            raise SolverLimit(f'搜索节点超过预算 {self.max_nodes}')
        if position == len(self.vertices):
            self._consider_leaf()
            return
        vertex = self.vertices[position]
        blocked = self._blocked_colors(vertex)
        for color in range(self.class_count):
            if blocked & (1 << color):
                continue
            self._assign(vertex, color)
            self._expand(position + 1)
            self._withdraw(vertex, color)
        if self.class_count < self.chromatic:
            # 新颜色编号只能是当前用色数（规范编号）。安全性剪枝：剩余顶点
            # 诱导子图中的任意团都需要等量的两两不同全局类，而全局类总数
            # 固定为 χ；贪心团下界超过 χ 时该分支必然无解。剩余顶点可以复用
            # 包括新类在内的已有类，因此这里只比较总预算 χ。
            remaining = self._remaining_mask(position)
            if greedy_clique(self.graph.neighbors, remaining) <= self.chromatic:
                color = self.class_count
                self.class_count += 1
                self._assign(vertex, color)
                self._expand(position + 1)
                self._withdraw(vertex, color)
                self.class_count -= 1

    def _remaining_mask(self, position: int) -> int:
        mask = 0
        for index in range(position + 1, len(self.vertices)):
            mask |= 1 << self.vertices[index]
        return mask

    def _blocked_colors(self, vertex: int) -> int:
        forbidden = 0
        adjacent = self.graph.neighbors[vertex]
        members = self.class_members
        for color in range(self.class_count):
            if members[color] & adjacent:
                forbidden |= 1 << color
        return forbidden

    def _assign(self, vertex: int, color: int) -> None:
        self.color_of[vertex] = color
        self.class_members[color] |= 1 << vertex
        self.class_weights[color] += self.weights[vertex]

    def _withdraw(self, vertex: int, color: int) -> None:
        self.color_of[vertex] = -1
        self.class_members[color] ^= 1 << vertex
        self.class_weights[color] -= self.weights[vertex]

    def _consider_leaf(self) -> None:
        if self.class_count != self.chromatic:
            return
        vector = tuple(self.color_of[vertex] for vertex in self.vertices)
        current = tuple(self.class_weights[:self.class_count])
        incumbent = self.best_weights
        if incumbent is None:
            self._accept(vector, current)
            return
        if prefer(current, incumbent):
            self._accept(vector, current)
        elif current == incumbent or not prefer(incumbent, current):
            # 目标值完全相等：取规范颜色向量字典序较小者，模型保持唯一。
            if vector < self.best_vector:
                self._accept(vector, current)

    def _accept(self, vector: tuple[int, ...], weights: tuple[int, ...]) -> None:
        self.best_vector = vector
        self.best_weights = weights
