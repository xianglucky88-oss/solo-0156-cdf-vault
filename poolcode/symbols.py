"""离散符号的确定性表示与解析。

符号对外使用整数序号（零起、无需连续）。文本文件使用 UTF-8：

* 样本文件：每行一个符号；空行忽略。
* 候选清单文件：非空行是一张清单，行内以空白分隔若干符号；
  清单内部去重并按序号排序，顺序不影响模型与归档。

所有解析错误都抛出 ``ValueError``，保证非法输入被显式拒绝。
"""
from collections.abc import Iterable, Iterator, Sequence

SYMBOL_MIN = 0
SYMBOL_MAX = (1 << 32) - 1


def normalize_symbol(value: object) -> int:
    """校验并返回一个合法符号序号。"""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f'符号必须是整数序号，得到 {type(value).__name__}')
    if value < SYMBOL_MIN or value > SYMBOL_MAX:
        raise ValueError(f'符号 {value} 超出合法范围 [{SYMBOL_MIN}, {SYMBOL_MAX}]')
    return value


def normalize_stream(symbols: Iterable[int]) -> tuple[int, ...]:
    """把任意可迭代符号物化为有序元组并逐项校验。"""
    return tuple(normalize_symbol(symbol) for symbol in symbols)


def parse_symbol(token: str) -> int:
    """解析单个符号文本记号。"""
    token = token.strip()
    if not token:
        raise ValueError('空记号不是合法符号')
    try:
        return normalize_symbol(int(token, 10))
    except ValueError as exc:
        raise ValueError(f'非法符号记号 {token!r}: {exc}') from exc


def parse_stream_text(text: str) -> tuple[int, ...]:
    """解析样本文本，空行忽略。"""
    symbols: list[int] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        token = line.strip()
        if not token:
            continue
        if any(ch.isspace() for ch in token):
            raise ValueError(f'第 {line_number} 行含多个记号，样本文件每行只能有一个符号')
        symbols.append(parse_symbol(token))
    return tuple(symbols)


def normalize_lists(lists: Iterable[Iterable[int]]) -> tuple[tuple[int, ...], ...]:
    """校验候选清单集合。

    每张清单去重、按序号排序；完全重复的清单只保留一份，最终按字典序排序，
    使结果只依赖清单内容而与输入顺序无关。空清单没有可区分对象，直接拒绝。
    这里服务于共现图与模型：图只关心“哪些符号共现过”，重复清单不增加约束。
    """
    normalized: set[tuple[int, ...]] = set()
    for index, candidate in enumerate(lists):
        members = {normalize_symbol(symbol) for symbol in candidate}
        if not members:
            raise ValueError(f'第 {index} 张候选清单为空，空清单无法区分任何符号')
        normalized.add(tuple(sorted(members)))
    return tuple(sorted(normalized))


def normalize_position_lists(lists: Iterable[Iterable[int]]
                             ) -> tuple[tuple[int, ...], ...]:
    """校验逐位置清单序列，保留每个位置（含完全重复的清单）。

    与 :func:`normalize_lists` 的区别在于不去重、不重排：第 i 行必须对应第 i
    个符号位置，重复行代表不同位置恰好允许同一组符号。
    """
    normalized: list[tuple[int, ...]] = []
    for index, candidate in enumerate(lists):
        members = {normalize_symbol(symbol) for symbol in candidate}
        if not members:
            raise ValueError(f'位置 {index} 的候选清单为空，无法区分任何符号')
        normalized.append(tuple(sorted(members)))
    return tuple(normalized)


def parse_lists_text(text: str) -> tuple[tuple[int, ...], ...]:
    """解析逐位置清单文本：每个非空行一张清单，保留行序与重复行。"""
    rows: list[Iterable[int]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        token = line.strip()
        if not token:
            continue
        rows.append(parse_symbol(part) for part in token.split())
    try:
        return normalize_position_lists(rows)
    except ValueError as exc:
        raise ValueError(f'第 {line_number} 行候选清单非法: {exc}') from exc


def universe_of(lists: Sequence[Sequence[int]]) -> tuple[int, ...]:
    """清单集合中出现过的全部符号，按序号排序。"""
    return tuple(sorted({symbol for candidate in lists for symbol in candidate}))
