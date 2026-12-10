"""逐位置候选清单约束下的帧编码与无损解码。

写入端只凭模型、原符号序列与该帧的逐位置清单生成位流；读取端只凭归档里的
模型、位流和自己掌握的同一份逐位置清单还原。每一步都校验“当前符号确实属于
当前清单、且清单内符号在模型下两两可区分”，清单与模型或样本不一致时直接
拒绝，而不是猜测。
"""
from collections.abc import Sequence

from .bit_reader import BitReader, validate_bits
from .bit_writer import BitWriter
from .codebook import Model, PrefixTrie
from .symbols import normalize_stream


def encode_frame(model: Model, symbols: Sequence[int],
                 lists: Sequence[Sequence[int]]) -> tuple[bytes, int]:
    """编码一帧，返回 ``(负载字节, 有效位数)``。

    位流本身不含清单：清单由读者在解码时逐位置提供，写入端只用它做合法性与
    可区分性校验。
    """
    stream = normalize_stream(symbols)
    if len(lists) != len(stream):
        raise ValueError(
            f'逐位置清单数 {len(lists)} 与符号数 {len(stream)} 不一致')
    position = {symbol: index for index, symbol in enumerate(model.symbols)}
    writer = BitWriter()
    for index, (symbol, candidate) in enumerate(zip(stream, lists)):
        members = tuple(candidate)
        if symbol not in members:
            raise ValueError(f'位置 {index} 的符号 {symbol} 不在该位置候选清单内')
        allowed_classes = _allowed_classes(model, position, members, index)
        color = model.class_for(symbol)
        if color not in allowed_classes:
            raise ValueError(
                f'位置 {index} 的候选清单在模型下不可区分，拒绝生成归档')
        writer.write_bits(model.codeword_for(symbol))
    return writer.finish()


def decode_frame(model: Model, payload: bytes, valid_bits: int,
                 lists: Sequence[Sequence[int]]) -> tuple[int, ...]:
    """按逐位置清单还原一帧的原始符号顺序。"""
    validate_bits(payload, valid_bits)
    if len(lists) < 0:  # pragma: no cover - 长度恒非负，防御性校验
        raise ValueError('清单数量非法')
    trie = model.trie()
    reader = BitReader(payload, valid_bits)
    position = {symbol: index for index, symbol in enumerate(model.symbols)}
    recovered: list[int] = []
    for index, candidate in enumerate(lists):
        members = tuple(candidate)
        allowed = _allowed_classes(model, position, members, index)
        color = _walk_to_leaf(trie, reader)
        if color not in allowed:
            raise ValueError(
                f'位置 {index} 解码出的码字不在候选清单可区分范围内，帧或清单错误')
        recovered.append(_symbol_of_class(model, color, members))
    reader.expect_end()
    if len(recovered) != len(lists):  # pragma: no cover - 循环保证
        raise ValueError('还原符号数与清单数不一致')
    return tuple(recovered)


def _allowed_classes(model: Model, position: dict[int, int],
                     members: Sequence[int], index: int) -> frozenset[int]:
    classes: set[int] = set()
    for symbol in members:
        if symbol not in position:
            raise ValueError(
                f'位置 {index} 的清单包含模型字母表外符号 {symbol}')
        color = model.class_for(symbol)
        if color in classes:
            raise ValueError(
                f'位置 {index} 的清单内 {symbol} 与另一符号共用码字，无法彼此区分')
        classes.add(color)
    return frozenset(classes)


def _walk_to_leaf(trie: PrefixTrie, reader: BitReader) -> int:
    node = 0
    while trie.leaf_class[node] < 0:
        bit = reader.read_bit()
        node = (trie.left if bit == 0 else trie.right)[node]
        if node == -1:
            raise ValueError('位流在模型前缀树中没有对应叶子，帧已损坏')
    return trie.leaf_class[node]


def _symbol_of_class(model: Model, color: int,
                     members: Sequence[int]) -> int:
    for symbol in members:
        if model.class_for(symbol) == color:
            return symbol
    raise ValueError('解码颜色在候选清单中没有对应符号')  # pragma: no cover
