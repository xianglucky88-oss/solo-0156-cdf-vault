# CDF Vault · 项目规格

模型打包工程师输入离散符号与逐位置上下文，使用固定或按上下文学习的整数频数表进行范围编码。帧显式携带符号总数和有效位，容器可按帧读取并逐符号恢复。

实值特征必须先由归档工具之外的量化器转成整数码字：各站的带上下文标定数据共同学习一组有序量化区间，每个区间配一个重建值。模型以全批平方重建误差与条件码长估计（各上下文经验熵）的加权和最小为准，且同一批数据换一种分站方式得到同一个最优模型。归档沿用本轮标定的条件分布，读者只凭归档即可选取任一帧并读回写入时对应的重建值。

## API 与数据

字母表是零起的连续整数序号。归档携带模型及每个帧的上下文身份，解码时由调用方提供上下文序列。上下文数最多 4096，全部频数表单元合计最多 1048576。

公开入口为 `Alphabet`、`decode_archive`、`open_archive`、`write_archive`、`decode_frame`、`bit_budget`、`encode_frame`、`pack_frame`、`unpack_frame`、`inspect_archive`、`pack_model`、`unpack_model`、`decode_frames`、`precision_trials`、`train`、`Quantizer`、`Samples`、`aggregate_samples`、`learn_quantizer`、`quantizer_from_samples`、`quantization_cost`、`train_quantizer`、`pack_quantized_model`、`unpack_quantized_model`、`write_quantized_archive`、`open_quantized_archive`、`decode_quantized_archive`、`decode_quantized_frames`、`inspect_quantized_archive`。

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

### 学习有序量化

可通过 `python3 -B example.py quantizer_learning` 执行。从各站留存的实值标定数据学习共用的有序量化区间，每个区间对应一个重建值。
边界与不变量。码字数不能超过相异标定值数。区间必须有序且重建值落在本区间内。

### 分站方式无关

可通过 `python3 -B example.py quantizer_partition_invariance` 执行。同一批数据合并、拆分或改变站内顺序后重新训练，得到同一个量化模型。
边界与不变量。目标函数只依赖（特征值，上下文）的计数全批聚合。全批平方重建误差与条件经验熵的加权和按整数最优求解。

### 量化模型序列化

可通过 `python3 -B example.py quantized_model_wire` 执行。区间、重建值与各上下文的整数频数表可往返并拒绝非法数据。
边界与不变量。每个码字都必须由正频数覆盖。截断或畸形数据必须识别。

### 量化归档懒读

可通过 `python3 -B example.py quantized_archive_roundtrip` 执行。特征先量化成整数码字再按上下文范围编码；读者只凭归档即可选取任一帧并读回写入时的重建值。
边界与不变量。归档只认整数码字与有效位。模型块内自带重建值，无需原始标定数据。

### 权重与码字数取舍

可通过 `python3 -B example.py quantizer_budget` 执行。不同权重下学到的区间不同，各自在实际权重下不劣于对方。
边界与不变量。码字数按给定值固定；权重为零时退化为纯平方误差。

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
- `cdfvault/quantizer.py`。实现 Quantizer、Samples、learn_quantizer、train 用的有序量化目标。
- `cdfvault/quantized_model.py`。实现 QuantizedModel、train_quantizer、pack_quantized_model、unpack_quantized_model。
- `cdfvault/quantized_archive.py`。实现 QuantizedArchive、write_quantized_archive、open_quantized_archive、decode_quantized_archive、decode_quantized_frames、inspect_quantized_archive。
- `cdfvault/range_read.py`。实现 decode_frames。
- `cdfvault/search_precision.py`。实现 Trial、precision_trials。
- `cdfvault/symbols.py`。实现 frame_symbols。
- `cdfvault/training.py`。实现 train。

## 验证边界

编译检查和十五条生产工作流基于公开 API。工作流内的有限输入和断言用于本地复现。
