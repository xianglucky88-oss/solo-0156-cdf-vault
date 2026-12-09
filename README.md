# CDF Vault

模型打包工程师输入离散符号与逐位置上下文，使用固定或按上下文学习的整数频数表进行范围编码。帧显式携带符号总数和有效位，容器可按帧读取并逐符号恢复。

## Linux 快速开始

需要 Python 3.11.2。实现只使用标准库。在仓库根目录运行全部样例，或传入一个工作流名称。

```sh
python3 --version
python3 -m compileall -q cdfvault example.py
python3 -B example.py
python3 -B example.py learned_tables
```

应用可以从 `cdfvault` 导入公开 API。`example.py` 展示输入对象的构建与输出解释，结果以 JSON 打印。

## 可运行工作流

| 标识 | 场景 | 可观察结果 |
| --- | --- | --- |
| `learned_tables` | 学习条件频数 | 上下文分开学习并统一量化总量 |
| `model_roundtrip` | 模型序列化 | 模型序列化可往返并拒绝非法数据 |
| `bit_roundtrip` | 范围编码位流 | 非整字节有效位的帧能往返 |
| `sparse_alphabet` | 退化字母表 | 单符号字母表和空序列能无损往返 |
| `wrong_context` | 上下文身份 | 上下文错序时拒绝解码 |
| `block_roundtrip` | 分块归档 | 按固定分块恢复全部符号并返回位数目录 |
| `lazy_range` | 目录与懒加载 | 按编号读取选中帧并校验该帧 |
| `truncated_archive` | 损坏归档拒绝 | 识别被截断的归档 |
| `bill_bits` | 实际位数计费 | 报告有效位、物理负载和封装开销 |
| `precision_sweep` | 精度试算 | 在多个精度上估算并执行实际编码 |

字母表是零起的连续整数序号。归档携带模型及每个帧的上下文身份，解码时由调用方提供上下文序列。上下文数最多 4096，全部频数表单元合计最多 1048576。

## 计数组合归档（狄利克雷–多项）

除逐符号序列归档外，`cdfvault` 还提供按组保存精确频数组合的归档。同一组可由多个工作端提交计数分片；`aggregate_group_counts` 按组 ID 精确求和，`aggregate_symbol_reports` 也可直接统计各端保留的原始符号序列。

候选是有序的狄利克雷参数向量；`select_dirichlet_model` 按全批完整组频数的联合对数似然选择，严格使用 `>` 更新，因此同分时保留调用方顺序中最靠前的候选。归档使用获选模型的条件 β-二项分解，对整组计数组合做精确区间算术编码；每个组都是独立帧，可按组 ID 或位置单独取回精确频数，并校验载荷 CRC 与目录 CRC。

```python
from cdfvault import (
    aggregate_group_counts, select_dirichlet_model, write_count_archive,
    open_count_archive, read_group_counts,
)

workers = [
    {"endpoint-1": [("group-a", (12, 3, 0, 7))]},
    [("group-a", (1, 2, 3, 4)), ("group-b", (9, 9, 9, 9))],
    [("group-a", (0, 1, 1, 0))],
]
candidates = [(1, 1, 1, 1), (2, 1, 1, 1), (1, 2, 1, 1)]

groups = aggregate_group_counts(workers, 4)
selection = select_dirichlet_model(candidates, groups)
raw = write_count_archive(groups, selection)

archive = open_count_archive(raw)
counts_a = read_group_counts(archive, "group-a")  # (13, 6, 4, 11)
```

可运行完整示例与回归测试：

```sh
python3 -B count_archive_example.py
python3 -B -m unittest discover -s tests -v
```

新模块包括 `dirichlet.py`、`group_counts.py`、`count_codec.py`、`count_wire.py`、`count_archive.py`，并通过 `cdfvault` 顶层导出；`calibration.py`、`archive_counts.py`、`counts.py`、`dirichlet_multinomial.py` 提供同义入口。

模块职责与接口见 [PROJECT_SPEC.md](PROJECT_SPEC.md)。
