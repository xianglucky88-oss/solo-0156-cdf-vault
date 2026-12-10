"""规范 Huffman 叶子码、模型与前缀树。

着色确定了“哪些符号共用一个码字”。码字本身取一棵全局前缀树的叶子：任何候选
清单内的符号分属不同颜色，因此它们的叶子码在该清单内天然前缀无关，逐位置解码
不会产生歧义。码长不影响经验熵目标，只影响物理位流，故按各类权重做规范
Huffman，并对一切平局使用固定的类编号顺序，保证同一份着色与权重只能生成同一
套码字。
"""
import heapq
from collections.abc import Sequence
from dataclasses import dataclass

from .entropy import empirical_entropy


@dataclass(frozen=True)
class Model:
    """随归档携带的共享编码模型。

    ``symbols`` 是全局符号字典序，``class_of`` 是每个符号的颜色类编号，
    ``codewords`` 是按类编号排列的规范二进制码字（``str`` 仅由 0/1 组成）。
    同一张候选清单内的符号必属不同类，因此其码字两两前缀无关。
    """

    symbols: tuple[int, ...]
    class_of: tuple[int, ...]
    codewords: tuple[str, ...]
    lists: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        if len(self.symbols) != len(self.class_of):
            raise ValueError('符号与颜色向量长度必须一致')
        if self.symbols != tuple(sorted(self.symbols)) or len(set(self.symbols)) != len(self.symbols):
            raise ValueError('模型符号必须唯一且按字典序排列')
        class_count = len(self.codewords)
        if any(not 0 <= color < class_count for color in self.class_of):
            raise ValueError('颜色编号必须落在码字表范围内')
        if any(not code or any(bit not in '01' for bit in code) for code in self.codewords):
            raise ValueError('码字必须是非空的 0/1 串')
        if len(set(self.codewords)) != class_count:
            raise ValueError('码字必须两两不同')
        _ensure_prefix_free(self.codewords)
        _ensure_lists_respected(self)

    @property
    def class_count(self) -> int:
        return len(self.codewords)

    def codeword_for(self, symbol: int) -> str:
        position = self._position(symbol)
        return self.codewords[self.class_of[position]]

    def class_for(self, symbol: int) -> int:
        return self.class_of[self._position(symbol)]

    def _position(self, symbol: int) -> int:
        try:
            return self.symbols.index(symbol)
        except ValueError as exc:
            raise ValueError(f'符号 {symbol} 不在模型字母表内') from exc

    def trie(self) -> 'PrefixTrie':
        return PrefixTrie.build(self)


def _ensure_prefix_free(codewords: Sequence[str]) -> None:
    seen: set[str] = set()
    for code in codewords:
        for length in range(1, len(code)):
            if code[:length] in seen:
                raise ValueError('码字表不满足前缀无关')
        seen.add(code)


def _ensure_lists_respected(model: Model) -> None:
    position = {symbol: index for index, symbol in enumerate(model.symbols)}
    for candidate in model.lists:
        classes = [model.class_of[position[symbol]] for symbol in candidate]
        if len(set(classes)) != len(classes):
            raise ValueError('同一张候选清单内存在共用码字的符号，可区分性被破坏')


def canonical_codewords(class_weights: Sequence[int]) -> tuple[str, ...]:
    """按类权重构造规范 Huffman 码，全部平局按类编号打破。

    堆元素为 ``(权重, 类编号元组, 子树结构)``：权重小的优先，权重相等时类编号
    元组字典序小的优先，结果完全确定。单类时码字固定为 ``"0"``。
    """
    class_count = len(class_weights)
    if class_count == 0:
        return ()
    if class_count == 1:
        return ('0',)
    heap: list[tuple[int, tuple[int, ...], object]] = []
    for index, weight in enumerate(class_weights):
        heapq.heappush(heap, (max(weight, 0), (index,), index))
    depth = [0] * class_count
    while len(heap) > 1:
        left_weight, left_classes, left_tree = heapq.heappop(heap)
        right_weight, right_classes, right_tree = heapq.heappop(heap)
        for color in left_classes:
            depth[color] += 1
        for color in right_classes:
            depth[color] += 1
        merged = (left_weight + right_weight,
                  tuple(sorted(left_classes + right_classes)),
                  (left_tree, right_tree))
        heapq.heappush(heap, merged)
    return _canonical_from_depths(depth)


def _canonical_from_depths(depths: Sequence[int]) -> tuple[str, ...]:
    """由码长生成规范码字：同长度按类编号升序，码字整体数值连续递增。"""
    order = sorted(range(len(depths)), key=lambda color: (depths[color], color))
    codewords = [''] * len(depths)
    code = 0
    previous_length = 0
    for color in order:
        length = depths[color]
        if previous_length:
            code = (code + 1) << (length - previous_length)
        else:
            code = 0
        codewords[color] = format(code, f'0{length}b')
        previous_length = length
    return tuple(codewords)


@dataclass(frozen=True)
class PrefixTrie:
    """逐位解码用的前缀树节点；内部节点的两个子节点下标或 -1。"""

    left: tuple[int, ...]
    right: tuple[int, ...]
    leaf_class: tuple[int, ...]

    @staticmethod
    def build(model: Model) -> 'PrefixTrie':
        left: list[int] = []
        right: list[int] = []
        leaf: list[int] = []

        def new_node(is_leaf: bool, color: int = -1) -> int:
            index = len(left)
            left.append(-1)
            right.append(-1)
            leaf.append(color if is_leaf else -1)
            return index

        root = new_node(False)
        for color, code in enumerate(model.codewords):
            node = root
            for bit in code[:-1]:
                children = left if bit == '0' else right
                if children[node] == -1:
                    children[node] = new_node(False)
                node = children[node]
            terminal = new_node(True, color)
            children = left if code[-1] == '0' else right
            if children[node] != -1:  # 前缀无关已在模型校验阶段保证
                raise ValueError('码字表不满足前缀无关')
            children[node] = terminal
        return PrefixTrie(tuple(left), tuple(right), tuple(leaf))

    def class_from_bits(self, bits: str) -> int:
        """仅供测试与诊断：按完整比特串走到叶子。"""
        node = 0
        for bit in bits:
            node = (self.left if bit == '0' else self.right)[node]
            if node == -1:
                raise ValueError('比特串在模型前缀树中没有对应叶子')
        if self.leaf_class[node] < 0:
            raise ValueError('比特串停在内部节点，不是完整码字')
        return self.leaf_class[node]


def model_entropy(model: Model, class_weights: Sequence[int]) -> float:
    """模型在给定类权重下的码字经验熵。"""
    if len(class_weights) != model.class_count:
        raise ValueError('类权重数量必须与模型码字数一致')
    return empirical_entropy(class_weights)
