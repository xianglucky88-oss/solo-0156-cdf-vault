# CDF Vault · 项目规格

模型打包工程师输入离散符号与逐位置上下文，使用固定或按上下文学习的整数频数表进行范围编码。帧显式携带符号总数和有效位，容器可按帧读取并逐符号恢复。

## API 与数据

字母表是零起的连续整数序号。归档携带模型及每个帧的上下文身份，解码时由调用方提供上下文序列。上下文数最多 4096，全部频数表单元合计最多 1048576。

公开入口为 `Alphabet`、`decode_archive`、`open_archive`、`write_archive`、`decode_frame`、`bit_budget`、`encode_frame`、`pack_frame`、`unpack_frame`、`inspect_archive`、`pack_model`、`unpack_model`、`decode_frames`、`precision_trials`、`train`。

## 生产工作流

### 学习条件频数

可通过 `python3 -B example.py learned_tables` 执行。上下文分开学习并统一量化总量。
边界与不变量。过小的精度不足以覆盖字母表。正频数必须覆盖全部合法符号。

### 模型序列化

可通过 `python3 -B example.py model_roundtrip` 执行。模型序列化可往返并拒绝非法数据。
边界与不变量。同一频数表必须绑定到原符号顺序。指纹同时依赖表内容和符号映射。

### 范围编码位流

可通过 `python3 -B example.py bit_roundtrip` 执行。非整字节有效位的帧能往返。
边界与不变量。截断或错误有效位必须可识别。物理字节长度不能推断有效位数。

### 退化字母表

可通过 `python3 -B example.py sparse_alphabet` 执行。单符号字母表和空序列能无损往返。
边界与不变量。字母表外的符号不能编码。终止位开销不会因符号确定而消失。

### 上下文身份

可通过 `python3 -B example.py wrong_context` 执行。上下文错序时拒绝解码。
边界与不变量。模型或上下文序列变化不能沿用帧身份。相同符号总数可能有不同上下文路径。

### 分块归档

可通过 `python3 -B example.py block_roundtrip` 执行。按固定分块恢复全部符号并返回位数目录。
边界与不变量。空或尾部短块需要明确边界。局部帧的偏移与全局符号序号不同。

### 目录与懒加载

可通过 `python3 -B example.py lazy_range` 执行。按编号读取选中帧并校验该帧。
边界与不变量。未访问帧的载荷不应被解码。目录访问与帧体确认是独立步骤。

### 损坏归档拒绝

可通过 `python3 -B example.py truncated_archive` 执行。识别被截断的归档。
边界与不变量。声明范围必须位于实际字节区间内。目录正确不代表帧协议边界有效。

### 实际位数计费

可通过 `python3 -B example.py bill_bits` 执行。报告有效位、物理负载和封装开销。
边界与不变量。估计熵不能替代实际字节。尾部填补和目录都占用物理空间。

### 精度试算

可通过 `python3 -B example.py precision_sweep` 执行。在多个精度上估算并执行实际编码。
边界与不变量。不足以覆盖字母表的精度不可选。码长、表成本和解码过程受精度影响。

## 源码职责

- `cdfvault/__init__.py`。公开 API 导出。
- `cdfvault/alphabet.py`。实现 Alphabet。
- `cdfvault/archive_decode.py`。实现 decode_archive。
- `cdfvault/archive_read.py`。实现 Archive、open_archive。
- `cdfvault/archive_write.py`。实现 write_archive。
- `cdfvault/bit_reader.py`。实现 validate_bits、BitReader。
- `cdfvault/bit_writer.py`。实现 BitWriter。
- `cdfvault/blocks.py`。实现 pair_blocks。
- `cdfvault/cdf.py`。实现 CDF。
- `cdfvault/context.py`。实现 context_ids、context_digest。
- `cdfvault/decode.py`。实现 decode_frame。
- `cdfvault/decoder.py`。实现 decode_payload。
- `cdfvault/directory.py`。实现 build_directory、read_directory。
- `cdfvault/economics.py`。实现 BitBudget、bit_budget。
- `cdfvault/encode.py`。实现 encode_frame。
- `cdfvault/encoder.py`。实现 encode_payload。
- `cdfvault/entropy.py`。实现 expected_bits。
- `cdfvault/frame.py`。实现 Frame。
- `cdfvault/frame_wire.py`。实现 pack_frame、unpack_frame。
- `cdfvault/histogram.py`。实现 histogram。
- `cdfvault/inspection.py`。实现 FrameSummary、inspect_archive。
- `cdfvault/interval.py`。实现 narrow、target、region、expand。
- `cdfvault/limits.py`。定义有限计算的协议常量。
- `cdfvault/model.py`。实现 Model。
- `cdfvault/model_identity.py`。实现 model_digest。
- `cdfvault/model_wire.py`。实现 pack_model、unpack_model。
- `cdfvault/quantization.py`。实现 quantize。
- `cdfvault/range_read.py`。实现 decode_frames。
- `cdfvault/search_precision.py`。实现 Trial、precision_trials。
- `cdfvault/symbols.py`。实现 frame_symbols。
- `cdfvault/training.py`。实现 train。

### 软上下文混合编解码

识别器输出类别概率而非单一类别。各端保留 `(符号, 类别概率向量)` 原始记录，`train_soft`/`fit_soft_model` 集中运行 EM，最大化全批边缘对数似然加正伪计数的对数先验项。逐位置编码分布由 `soft_mixture` 用整数加权混合确定，概率向量经 `soft_weights` 做 16 位定点规范化并随帧携带，无需预先登记。归档随附模型，模型指纹、概率序列摘要与完整性封签不符即拒绝。

- `cdfvault/soft_weights.py`。概率向量校验、定点规范化、打包/解包与摘要。
- `cdfvault/soft_training.py`。SoftModel、集中 MAP/EM 训练 fit_soft_model。
- `cdfvault/soft_train.py`。train_soft 入口。
- `cdfvault/soft_mixture.py`。逐位置整数混合表 mixture_counts、mixture_table。
- `cdfvault/soft_encoder.py`/`soft_decoder.py`。混合范围编码/解码载荷。
- `cdfvault/soft_encode.py`/`soft_decode.py`。encode_soft_frame、decode_soft_frame、read_soft_frame。
- `cdfvault/soft_frame.py`/`soft_frame_wire.py`。SoftFrame、打包/解包与完整性封签。
- `cdfvault/soft_model_wire.py`/`soft_model_meta.py`。软模型序列化与指纹。
- `cdfvault/soft_archive_write.py`/`soft_archive_read.py`/`soft_range_read.py`。write/open/decode 软归档。
- `cdfvault/soft_entropy.py`/`soft_economics.py`/`soft_inspection.py`。交叉熵、位数计费与检视。

## 验证边界

编译检查和十条生产工作流基于公开 API。工作流内的有限输入和断言用于本地复现。
