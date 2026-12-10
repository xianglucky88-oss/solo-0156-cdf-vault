"""poolcode 命令行：联邦统计、训练、归档写入与任选帧还原。

所有文件路径都以参数传入，解释器不从数据目录加载代码；处理外部数据时
建议使用 ``python3 -I -m poolcode ...``。

子命令：

``localstats``  站点本地：样本 + 清单 -> 站点统计（原始样本不外传）
``merge``       合并任意数量站点统计
``train``       全局统计 -> 模型
``encode``      模型 + 多帧（每帧样本与逐位置清单）-> 多帧归档
``decode``      归档 + 帧编号 + 该帧逐位置清单 -> 原始符号文本
``inspect``     打印归档结构与计费信息
``model``       打印模型的符号/颜色/码字与清单
"""
import argparse
import json
import sys
from collections.abc import Sequence

from .archive import decode_archive, open_archive, write_archive
from .codec import decode_frame
from .inspection import inspect_archive
from .stats import merge_stats, pack_stats, unpack_stats, local_stats
from .symbols import normalize_lists, parse_lists_text, parse_stream_text
from .training import DEFAULT_MAX_NODES, train
from .wire import unpack_model


def _read_text(path: str) -> str:
    with open(path, encoding='utf-8') as handle:
        return handle.read()


def _read_bytes(path: str) -> bytes:
    with open(path, 'rb') as handle:
        return handle.read()


def _write_bytes(path: str, blob: bytes) -> None:
    with open(path, 'wb') as handle:
        handle.write(blob)


def _write_text(path: str, text: str) -> None:
    with open(path, 'w', encoding='utf-8') as handle:
        handle.write(text)


def _load_position_lists(path: str) -> tuple[tuple[int, ...], ...]:
    """逐位置清单：保留行序与重复行，供编解码逐位置对照。"""
    return parse_lists_text(_read_text(path))


def _load_list_set(path: str) -> tuple[tuple[int, ...], ...]:
    """清单集合：去重排序，供站点统计建立共现约束。"""
    return normalize_lists(_load_position_lists(path))


def cmd_local_stats(args: argparse.Namespace) -> int:
    stats = local_stats(parse_stream_text(_read_text(args.symbols)),
                        _load_list_set(args.lists))
    _write_bytes(args.output, pack_stats(stats))
    return 0


def cmd_merge(args: argparse.Namespace) -> int:
    merged = merge_stats(unpack_stats(_read_bytes(path)) for path in args.inputs)
    _write_bytes(args.output, pack_stats(merged))
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    stats = unpack_stats(_read_bytes(args.stats))
    result = train(stats, max_nodes=args.max_nodes)
    from .wire import pack_model
    _write_bytes(args.output, pack_model(result.model))
    print(json.dumps({
        'chromatic': result.chromatic,
        'classes': result.model.class_count,
        'entropy_bits': result.entropy_bits,
        'search_nodes': result.search_nodes,
        'class_weights': list(result.class_weights),
    }, ensure_ascii=False), file=sys.stdout)
    return 0


def _frame_specs(specs: Sequence[str]) -> list[tuple[str, str, str]]:
    parsed: list[tuple[str, str, str]] = []
    for spec in specs:
        parts = spec.split(':', 2)
        if len(parts) != 3 or not all(parts):
            raise ValueError(f'帧参数必须是 名字:样本文件:清单文件，得到 {spec!r}')
        parsed.append((parts[0], parts[1], parts[2]))
    names = [item[0] for item in parsed]
    if len(set(names)) != len(names):
        raise ValueError('帧名必须在归档内唯一')
    return parsed


def cmd_encode(args: argparse.Namespace) -> int:
    model = unpack_model(_read_bytes(args.model))
    frames = []
    for name, symbol_path, list_path in _frame_specs(args.frames):
        symbols = parse_stream_text(_read_text(symbol_path))
        lists = _load_position_lists(list_path)
        frames.append((name, symbols, lists))
    blob = write_archive(model, frames)
    _write_bytes(args.output, blob)
    print(json.dumps({'frames': len(frames), 'archive_bytes': len(blob)},
                     ensure_ascii=False), file=sys.stdout)
    return 0


def cmd_decode(args: argparse.Namespace) -> int:
    archive = open_archive(_read_bytes(args.archive))
    lists = _load_position_lists(args.lists)
    if args.frame is None:
        # 整档模式：清单文件按帧顺序拼接，行数等于全部帧的位置总数，
        # 具体切分与数量一致性由 _split_lists_per_frame 校验。
        frame_lists = _split_lists_per_frame(archive, lists)
        decoded = decode_archive(archive, frame_lists)
        text = ''.join(str(symbol) + '\n' for frame in decoded for symbol in frame)
    else:
        frame = archive.frame(args.frame)
        if len(lists) != frame.symbol_count:
            raise ValueError(
                f'帧 {args.frame} 有 {frame.symbol_count} 个位置，清单行数为 {len(lists)}')
        decoded = decode_frame(archive.model, frame.payload,
                               frame.valid_bits, lists)
        text = ''.join(str(symbol) + '\n' for symbol in decoded)
    _write_text(args.output, text)
    return 0


def _split_lists_per_frame(archive, lists: Sequence[Sequence[int]]
                           ) -> list[tuple[Sequence[int], ...]]:
    frame_lists: list[tuple[Sequence[int], ...]] = []
    cursor = 0
    for index in range(archive.frame_count()):
        count = archive.frame(index).symbol_count
        frame_lists.append(tuple(lists[cursor:cursor + count]))
        cursor += count
    if cursor != len(lists):
        raise ValueError('清单行数与全部帧的位置总数不一致')
    return frame_lists


def cmd_inspect(args: argparse.Namespace) -> int:
    archive = open_archive(_read_bytes(args.archive))
    summary = inspect_archive(archive)
    payload = {
        'class_count': summary.class_count,
        'symbol_universe': summary.symbol_universe,
        'list_count': summary.list_count,
        'frames': [{
            'index': frame.index, 'name': frame.name,
            'symbols': frame.symbols, 'valid_bits': frame.valid_bits,
            'payload_bytes': frame.payload_bytes, 'wire_bytes': frame.wire_bytes,
        } for frame in summary.frames],
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2), file=sys.stdout)
    return 0


def cmd_model(args: argparse.Namespace) -> int:
    model = unpack_model(_read_bytes(args.model))
    payload = {
        'classes': model.class_count,
        'codewords': list(model.codewords),
        'symbols': [
            {'symbol': symbol, 'class': color,
             'codeword': model.codewords[color]}
            for symbol, color in zip(model.symbols, model.class_of)
        ],
        'lists': [list(candidate) for candidate in model.lists],
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2), file=sys.stdout)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='poolcode', description='多站共享码字的最小经验熵编码工具')
    sub = parser.add_subparsers(dest='command', required=True)

    local = sub.add_parser('localstats', help='站点本地统计，原始样本不外传')
    local.add_argument('--symbols', required=True, help='样本文本（每行一个符号）')
    local.add_argument('--lists', required=True, help='候选清单文本（每行间空白分隔）')
    local.add_argument('--output', required=True)
    local.set_defaults(func=cmd_local_stats)

    merge = sub.add_parser('merge', help='合并站点统计')
    merge.add_argument('inputs', nargs='+')
    merge.add_argument('--output', required=True)
    merge.set_defaults(func=cmd_merge)

    trainer = sub.add_parser('train', help='从合并统计学习共享编码模型')
    trainer.add_argument('--stats', required=True)
    trainer.add_argument('--output', required=True)
    trainer.add_argument('--max-nodes', type=int, default=DEFAULT_MAX_NODES)
    trainer.set_defaults(func=cmd_train)

    encode = sub.add_parser('encode', help='生成随附模型的多帧归档')
    encode.add_argument('--model', required=True)
    encode.add_argument('--output', required=True)
    encode.add_argument('--frame', dest='frames', action='append', required=True,
                        help='可重复：名字:样本文件:逐位置清单文件')
    encode.set_defaults(func=cmd_encode)

    decode = sub.add_parser('decode', help='任选一帧（或整档）无损还原')
    decode.add_argument('--archive', required=True)
    decode.add_argument('--lists', required=True, help='该帧逐位置清单；整档模式按帧顺序拼接')
    decode.add_argument('--frame', type=int, default=None, help='帧编号；省略则还原整档')
    decode.add_argument('--output', required=True)
    decode.set_defaults(func=cmd_decode)

    inspect = sub.add_parser('inspect', help='检查归档结构')
    inspect.add_argument('--archive', required=True)
    inspect.set_defaults(func=cmd_inspect)

    model = sub.add_parser('model', help='打印模型内容')
    model.add_argument('--model', required=True)
    model.set_defaults(func=cmd_model)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, OSError) as exc:
        parser.exit(2, f'poolcode: {exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
