"""DSATUR 分支限界求共现图的色数 χ。

最小熵着色的最优解总能用恰好 χ 种颜色达到（见 ``docs/PROJECT_SPEC.md`` 的
证明），因此先精确求色数，再在 χ 色规范着色中枚举熵最低者。

DSATUR 每次选择饱和度（已用邻色数）最大、平局时度数最大、再平局时全局下标
最小的顶点；该顶点优先尝试已存在的颜色（按颜色首次出现顺序），最后尝试一个
新颜色。下界取当前用色数与剩余诱导子图贪心团规模的较大值。全部规则均确定，
节点预算耗尽时抛出 ``SolverLimit``。
"""
from .graph import CoGraph, bits


class SolverLimit(RuntimeError):
    """精确求解的搜索节点超过预算时抛出。"""


def chromatic_number(graph: CoGraph, max_nodes: int) -> tuple[int, int]:
    """返回 ``(色数, 实际访问的搜索节点数)``。"""
    n = graph.vertex_count
    if n == 0:
        return 0, 0
    neighbors = graph.neighbors
    all_vertices = (1 << n) - 1
    greedy = _greedy_color_count(graph)
    state = _SearchState(neighbors, greedy, max_nodes)
    state.color_of = [-1] * n
    state.blocked = [0] * n
    state.used = 0
    state.remaining = all_vertices
    state.dsaturn(0)
    return state.best, state.nodes


class _SearchState:
    __slots__ = ('neighbors', 'best', 'max_nodes', 'nodes', 'color_of',
                 'blocked', 'used', 'remaining')

    def __init__(self, neighbors: tuple[int, ...], upper_bound: int, max_nodes: int):
        self.neighbors = neighbors
        self.best = upper_bound
        self.max_nodes = max_nodes
        self.nodes = 0
        self.color_of: list[int] = []
        self.blocked: list[int] = []
        self.used = 0
        self.remaining = 0

    def dsaturn(self, depth: int) -> None:
        self.nodes += 1
        if self.nodes > self.max_nodes:
            raise SolverLimit(f'搜索节点超过预算 {self.max_nodes}')
        if not self.remaining:
            if self.used < self.best:
                self.best = self.used
            return
        if self.used >= self.best:
            return
        if self.used + greedy_clique(self.neighbors, self.remaining) >= self.best:
            return
        vertex = self._pick_vertex()
        vertex_mask = 1 << vertex
        self.remaining ^= vertex_mask
        forbidden = self.blocked[vertex]
        neighbor_mask = self.neighbors[vertex] & self.remaining
        # 先试已有颜色（规范顺序即颜色创建顺序），再试新颜色。
        for color in range(self.used):
            if forbidden & (1 << color):
                continue
            self._apply(vertex, color, neighbor_mask)
            self.dsaturn(depth + 1)
            self._revert(vertex, color, neighbor_mask)
            if self.used >= self.best:
                self.remaining |= vertex_mask
                return
        new_color = self.used
        self.used += 1
        self._apply(vertex, new_color, neighbor_mask)
        self.dsaturn(depth + 1)
        self._revert(vertex, new_color, neighbor_mask)
        self.used -= 1
        self.remaining |= vertex_mask

    def _apply(self, vertex: int, color: int, neighbor_mask: int) -> None:
        self.color_of[vertex] = color
        bit = 1 << color
        for neighbor in bits(neighbor_mask):
            self.blocked[neighbor] |= bit

    def _revert(self, vertex: int, color: int, neighbor_mask: int) -> None:
        self.color_of[vertex] = -1
        bit = 1 << color
        for neighbor in bits(neighbor_mask):
            self.blocked[neighbor] ^= bit

    def _pick_vertex(self) -> int:
        best_vertex = -1
        best_saturation = -1
        best_degree = -1
        for vertex in bits(self.remaining):
            saturation = self.blocked[vertex].bit_count()
            degree = (self.neighbors[vertex] & self.remaining).bit_count()
            if (saturation > best_saturation
                    or (saturation == best_saturation and degree > best_degree)):
                best_vertex = vertex
                best_saturation = saturation
                best_degree = degree
        return best_vertex


def greedy_clique(neighbors: tuple[int, ...], vertices: int) -> int:
    """顶点子集诱导子图的确定性贪心团规模，是色数的合法下界。

    每轮加入与当前团完全相邻、平局时下标最小的顶点。结果一定是团，因此其大小
    不超过该诱导子图的真实色数，可安全用于剪枝；贪心性质只会让下界偏弱，不会
    破坏正确性。
    """
    if not vertices:
        return 0
    size = 0
    common = vertices
    while common:
        choice = (common & -common).bit_length() - 1
        common ^= 1 << choice
        size += 1
        common &= neighbors[choice]
    return size


def _greedy_color_count(graph: CoGraph) -> int:
    """DSATUR 贪心给一个确定的初始上界。"""
    n = graph.vertex_count
    if n == 0:
        return 0
    neighbors = graph.neighbors
    remaining = (1 << n) - 1
    color_of = [-1] * n
    blocked = [0] * n
    used = 0
    while remaining:
        choice = -1
        choice_key = (-1, -1)
        for vertex in bits(remaining):
            key = (blocked[vertex].bit_count(),
                   (neighbors[vertex] & remaining).bit_count())
            if key > choice_key:
                choice_key = key
                choice = vertex
        remaining ^= 1 << choice
        color = 0
        while blocked[choice] & (1 << color):
            color += 1
        color_of[choice] = color
        if color == used:
            used += 1
        bit = 1 << color
        for neighbor in bits(neighbors[choice] & remaining):
            blocked[neighbor] |= bit
    return used
