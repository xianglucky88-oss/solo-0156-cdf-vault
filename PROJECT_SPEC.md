# CDF Vault · 项目规格

模型打包工程师输入离散符号与逐位置上下文，使用固定或按上下文学习的整数频数表进行范围编码。帧显式携带符号总数和有效位，容器可按帧读取并逐符号恢复。

## API 与数据

字母表是零起的连续整数序号。归档携带模型及每个帧的上下文身份，解码时由调用方提供上下文序列。上下文数最多 4096，全部频数表单元合计最多 1048576。

公开入口为 `Alphabet`、`decode_archive`、`open_archive`、`write_archive`、`decode_frame`、`bit_budget`、`encode_frame`、`pack_frame`、`unpack_frame`、`inspect_archive`、`pack_model`、`unpack_model`、`decode_frames`、`precision_trials`、`train`，以及候选清单编码入口 `learn_candidate_codes`、`encode_candidate_frame`、`decode_candidate_frame`、`write_candidate_archive`、`open_candidate_archive`、`decode_candidate_archive`、`decode_candidate_frames`、`inspect_candidate_archive`、`pack_candidate_model`、`unpack_candidate_model`。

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

### 候选清单共用编码

可通过 `python3 -B example.py candidate_shared_code` 执行。跨站样本先汇总为原始符号计数，并由所有逐位置候选清单构造冲突图：同一张清单中的任意两个符号之间有边。共用编码是把原符号分区为码字类；每个码字类必须是冲突图独立集，因此同一张候选清单内的符号仍映射到不同码字。

优化目标是全批码字类计数的经验熵 `H = -Σ W_c/N log2(W_c/N)`。小规模字母表使用独立集子集 DP 求精确最优分区；平局依次按目标值、类数和规范映射确定性选择。站边界只决定输入如何分组，不参与计数、冲突图或 tie-break，所以同一批样本的任意分站方式产生字节相同的模型序列化。码字类再由 `quantize` 和 CDF 范围编码承载；解码时先恢复码字类，再用该位置候选清单选出类中唯一原符号。候选归档使用 `CCV1` 容器，内嵌 `CCM1` 模型与既有 `RNG1` 帧；帧的 `context_id` 字段承载规范化候选清单流摘要，候选清单错序或被替换时拒绝解码。

边界与不变量。实际符号必须属于其候选清单。候选清单对共用映射必须单射。空批、单符号字母表和单元素候选清单可退化往返；此时终止位开销仍存在。损坏或截断的候选模型、目录和帧校验必须拒绝。

## 源码职责

- `cdfvault/__init__.py`。公开 API 导出。
- `cdfvault/alphabet.py`。实现 Alphabet。
- `cdfvault/archive_decode.py`。实现 decode_archive。
- `cdfvault/archive_read.py`。实现 Archive、open_archive。
- `cdfvault/archive_write.py`。实现 write_archive。
- `cdfvault/bit_reader.py`。实现 validate_bits、BitReader。
- `cdfvault/bit_writer.py`。实现 BitWriter。
- `cdfvault/blocks.py`。实现 pair_blocks。
- `cdfvault/candidate_codes.py`。实现候选清单规范化、跨站汇总、冲突图、最小经验熵共用分区、候选帧和候选归档。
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

## 验证边界

编译检查和十条生产工作流基于公开 API。工作流内的有限输入和断言用于本地复现。
