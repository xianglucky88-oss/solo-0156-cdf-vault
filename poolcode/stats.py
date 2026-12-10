"""站点本地统计与全局合并。

原始样本不离开各站：站点只导出可公开的两类聚合信息——

1. 每个符号在本站样本中的出现次数（零计数也可出现，对应清单声明但未观测）；
2. 本站掌握的候选清单集合。

合并只是逐项相加与集合并，因此结果只依赖全批样本的总计数与清单并集，
与分站方式、站点数量、合并顺序全部无关，这是模型站点划分不变性的根。
"""
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .symbols import normalize_lists, normalize_stream, normalize_symbol, universe_of

STATS_FORMAT = 'poolcode-stats/1'


@dataclass(frozen=True)
class SiteStats:
    """单个站点导出的聚合统计，不含任何位置信息。"""

    counts: dict[int, int]
    lists: tuple[tuple[int, ...], ...]

    def packed(self) -> dict[str, object]:
        return {
            'format': STATS_FORMAT,
            'counts': [list(item) for item in sorted(self.counts.items())],
            'lists': [list(candidate) for candidate in self.lists],
        }


def local_stats(symbols: Iterable[int],
                lists: Iterable[Iterable[int]]) -> SiteStats:
    """在站点本地计算统计。

    样本中的每个符号都必须被至少一张清单覆盖；清单允许包含本站从未观测的
    符号，这些符号照样进入全局字母表并参与着色约束。
    """
    stream = normalize_stream(symbols)
    normalized = normalize_lists(lists)
    covered = set(universe_of(normalized))
    counts: dict[int, int] = {symbol: 0 for symbol in covered}
    for symbol in stream:
        if symbol not in counts:
            raise ValueError(
                f'符号 {symbol} 出现在样本中但不属于任何候选清单，无法保证可区分性')
        counts[symbol] += 1
    return SiteStats(counts=counts, lists=normalized)


def merge_stats(parts: Iterable[SiteStats]) -> SiteStats:
    """合并任意数量的站点统计，合并顺序不影响结果。"""
    total: dict[int, int] = {}
    list_union: set[tuple[int, ...]] = set()
    for part in parts:
        for symbol, count in part.counts.items():
            normalize_symbol(symbol)
            if count < 0:
                raise ValueError(f'符号 {symbol} 的计数为负: {count}')
            total[symbol] = total.get(symbol, 0) + count
        list_union.update(part.lists)
    return SiteStats(counts=dict(sorted(total.items())),
                     lists=tuple(sorted(list_union)))


def pack_stats(stats: SiteStats) -> bytes:
    """规范 JSON 序列化：键序固定、无多余空白，字节级可复现。"""
    return json.dumps(stats.packed(), ensure_ascii=False,
                      separators=(',', ':'), sort_keys=True).encode('utf-8')


def unpack_stats(data: bytes | str) -> SiteStats:
    """解析站点统计并完整校验。"""
    if isinstance(data, bytes):
        text = data.decode('utf-8')
    else:
        text = data
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f'统计文件不是合法 JSON: {exc}') from exc
    if not isinstance(payload, dict) or payload.get('format') != STATS_FORMAT:
        raise ValueError(f'统计文件格式标识应为 {STATS_FORMAT!r}')
    raw_counts = payload.get('counts')
    raw_lists = payload.get('lists')
    if not isinstance(raw_counts, list) or not isinstance(raw_lists, list):
        raise ValueError('统计文件的 counts 与 lists 必须是数组')
    counts: dict[int, int] = {}
    for item in raw_counts:
        if not isinstance(item, list) or len(item) != 2:
            raise ValueError('counts 项必须是 [符号, 计数] 二元组')
        symbol = normalize_symbol(item[0])
        count = item[1]
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f'符号 {symbol} 的计数必须是非负整数')
        counts[symbol] = count
    try:
        lists = normalize_lists(item for item in raw_lists)
    except ValueError as exc:
        raise ValueError(f'统计文件清单非法: {exc}') from exc
    missing = [symbol for symbol in counts if symbol not in set(universe_of(lists))]
    if missing:
        raise ValueError(f'计数符号 {missing} 未被任何候选清单覆盖')
    return SiteStats(counts=dict(sorted(counts.items())), lists=lists)
