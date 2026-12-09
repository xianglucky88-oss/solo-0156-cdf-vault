# CDF Vault

模型打包工程师输入离散符号与逐位置上下文，使用固定或按上下文学习的整数频数表进行范围编码。帧显式携带符号总数和有效位，容器可按帧读取并逐符号恢复。实值特征由归档工具之外的量化器转成整数码字：各站带上下文的标定数据共同学习一组有序量化区间，每区间对应一个重建值，归档里同时携带该轮的整数频数表和重建值。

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
| `quantizer_learning` | 学习有序量化 | 各站标定数据共同学习有序区间与重建值 |
| `quantizer_partition_invariance` | 分站方式无关 | 合并或重排标定数据仍得同一量化模型 |
| `quantized_model_wire` | 量化模型序列化 | 区间、重建值与频数表往返并拒绝非法数据 |
| `quantized_archive_roundtrip` | 量化归档懒读 | 只凭归档即可选取任一帧并读回重建值 |
| `quantizer_budget` | 权重与码字数取舍 | 不同权重下各模型在实际权重下不劣于对方 |

字母表是零起的连续整数序号。归档携带模型及每个帧的上下文身份，解码时由调用方提供上下文序列。上下文数最多 4096，全部频数表单元合计最多 1048576。

模块职责与接口见 [PROJECT_SPEC.md](PROJECT_SPEC.md)。
