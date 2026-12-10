"""从全局统计学习唯一的共享编码模型。

流程完全由合并后的全局计数与候选清单集合决定：

1. 清单并集构成共现图（同清单共现即连边），顶点权重是全局出现次数；
2. DSATUR 分支限界求色数 χ；
3. 枚举规范 χ 色着色，取码字经验熵最低者，平局按规范颜色向量字典序打破；
4. 按各类权重构造确定性的规范 Huffman 码字。

因此同一批样本无论怎样分站，只要合并后的计数与清单集合相同，学到的模型逐字节
相同。
"""
from collections.abc import Sequence

from .chromatic import SolverLimit, chromatic_number
from .codebook import Model, canonical_codewords
from .coloring import minimum_entropy_coloring
from .graph import build_graph
from .stats import SiteStats

DEFAULT_MAX_NODES = 2_000_000


class TrainingResult:
    """训练产物与可审计的求解指标。"""

    __slots__ = ('model', 'class_weights', 'chromatic', 'search_nodes', 'entropy_bits')

    def __init__(self, model: Model, class_weights: tuple[int, ...],
                 chromatic: int, search_nodes: int, entropy_bits: float):
        self.model = model
        self.class_weights = class_weights
        self.chromatic = chromatic
        self.search_nodes = search_nodes
        self.entropy_bits = entropy_bits

    def __repr__(self) -> str:
        return (f'TrainingResult(chromatic={self.chromatic}, '
                f'classes={self.model.class_count}, entropy={self.entropy_bits:.6f}, '
                f'nodes={self.search_nodes})')


def train(stats: SiteStats, max_nodes: int = DEFAULT_MAX_NODES) -> TrainingResult:
    """根据合并后的站点统计训练模型。"""
    symbols = tuple(sorted(stats.counts))
    if not symbols:
        raise ValueError('清单并集为空，没有可学习的符号')
    graph = build_graph(symbols, stats.lists)
    weights = tuple(stats.counts[symbol] for symbol in graph.order)
    chromatic, phase_one_nodes = chromatic_number(graph, max_nodes)
    remaining_budget = max(1, max_nodes - phase_one_nodes)
    coloring, phase_two_nodes = minimum_entropy_coloring(
        graph, weights, chromatic, remaining_budget)
    class_weights = _collect_weights(coloring, weights, chromatic)
    codewords = canonical_codewords(class_weights)
    model = Model(symbols=graph.order, class_of=coloring,
                  codewords=codewords, lists=stats.lists)
    from .codebook import model_entropy
    return TrainingResult(model=model, class_weights=class_weights,
                          chromatic=chromatic,
                          search_nodes=phase_one_nodes + phase_two_nodes,
                          entropy_bits=model_entropy(model, class_weights))


def _collect_weights(coloring: Sequence[int], weights: Sequence[int],
                     class_count: int) -> tuple[int, ...]:
    totals = [0] * class_count
    for vertex, color in enumerate(coloring):
        totals[color] += weights[vertex]
    return tuple(totals)


__all__ = ['SolverLimit', 'TrainingResult', 'train', 'DEFAULT_MAX_NODES']
