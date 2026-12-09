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

模块职责与接口见 [PROJECT_SPEC.md](PROJECT_SPEC.md)。

## 短语共用模型与切分归档（phrasevault）

在逐符号范围编码之外，仓库新增了一层短语模型：给定覆盖全部单符号的词表与各端未切分原始符号串，按**给定初始模型下的后验期望频数 + 正伪计数**估计共用短语分布，迭代到重分片同模；归档保存该模型（调用方指定精度的正整数频数）下概率最高的合法切分，任选一帧即可无损还原原始符号串。实现为标准库-only 的 `phrasevault` 包，并从 `cdfvault` 顶层导出同名 API；完整规格见 [PHRASE_SPEC.md](PHRASE_SPEC.md)。

```sh
python3 -B test_phrasevault.py          # 23 个用例（含暴力枚举对拍与随机压力）
python3 -B phrase_example.py            # 九条断言式工作流，JSON 输出
python3 -B phrase_example.py fit_shared_model archive_roundtrip
```

| 标识 | 场景 | 可观察结果 |
| --- | --- | --- |
| `posterior_formula` | 后验期望频数手算 | E=(2/3,2/3)，精度 10 下频数 (5,5) |
| `fit_shared_model` | 三端共用拟合 | 频数正且和为精度；更新/重拟合同模；重复短语占最高份额 |
| `viterbi_optimal` | 最高概率切分 | Viterbi 与暴力枚举最优分一致且覆盖原串 |
| `archive_roundtrip` | 短语归档 | 全部帧与任意单帧独立无损还原，返回位数/短语数目录 |
| `precision_sweep` | 精度试算 | 多精度频数求和正确；小于词表的精度被拒绝 |
| `resegment_stable` | 重分片同模 | 重复切分确定，更新与重拟合频数不变 |
| `corrupt_archive` | 损坏拒绝 | 截断/翻转/追加均识别 |
| `degenerate_alphabet` | 退化字母表 | 单符号词表与空帧无损往返 |
| `json_archive_roundtrip` | JSON 交换 | 模型与帧切分往返一致 |

