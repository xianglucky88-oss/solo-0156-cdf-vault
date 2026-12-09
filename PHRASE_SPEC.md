# Phrase Vault · 短语共用模型与切分归档规格

符号串中反复出现的短语需要一份各端共用的短语模型：模型分布由**给定初始模型**下各短语的**后验期望频数**加上调用方指定的**正伪计数**决定；初始模型中每个短语概率均为正；重分片（用该模型重新求后验/重新估计）必须得到相同模型。归档保存该共用模型下概率最高的合法切分；频数按调用方指定的精度表示；任选一帧即可无损还原该帧原始符号串。

实现为标准库-only 的 `phrasevault` 包，并从 `cdfvault` 顶层 re-export 同一套公开 API。可运行的断言式工作流在 `phrase_example.py`，独立验证套件在 `test_phrasevault.py`。

## 快速运行

```sh
python3 -m compileall -q phrasevault phrase_example.py test_phrasevault.py
python3 -B test_phrasevault.py
python3 -B phrase_example.py                 # 全部九条工作流，JSON 输出
python3 -B phrase_example.py fit_shared_model
```

原有 CDF Vault 十条工作流保持不变：`python3 -B example.py`。

## 数据模型与不变量

- 符号是零起连续整数序号（与 `cdfvault.Alphabet` 一致），字母表大小 `V >= 1`。
- 词表 `phrases` 是有序、唯一的非空符号元组序列；短语编号即其在序列中的位置。
- **词表必须包含全部单符号** `(0,), ..., (V-1,)`。这保证任意原始串（含空串）都至少有一条合法切分（全单符号切分）。缺失单符号、重复短语、越界符号、空短语均抛 `ValueError`。
- 一帧 `frame` 是一条未切分的原始符号序列；多帧构成各端汇总的语料。空帧合法，其切分为空序列、还原为空串。
- 初始模型 `initial` 与词表等长，每个短语权重/概率严格为正（可为 `PhraseModel`、等长正数序列、或 `{短语元组或编号: 正权重}` 映射）。零、负、NaN、长度不符一律拒绝。
- 伪计数 `pseudocount=α > 0` 对每个短语都加到其后验期望频数上；`α` 必须是有限正数。
- 精度 `precision=P` 是调用方指定的**整数频数总量**（与 `cdfvault.quantize` 的 precision 约定一致）：量化后每个短语频数为正整数且总和恰为 `P`，故要求 `P >= K`（`K` 为短语数）；`P < K` 抛 `ValueError`（精度不足以覆盖词表）。默认 `P=4096`。

## 数学定义

设词表短语为 `p_0..p_{K-1}`，当前模型分布为 `θ`（`θ_p > 0`，`Σ θ_p = 1`）。一帧 `x=(x_0..x_{n-1})` 的合法切分 `s` 是把 `x` 完整覆盖的短语编号序列，其概率为

```
P(s | x, θ) = ∏_{t ∈ s} θ_{p_t},   Z(x,θ) = Σ_{s 合法} P(s | x, θ)
```

对每条匹配边 `[i,j)`（即 `x[i:j] == p`），前向/后向（log 空间 log-sum-exp）给出其后验占据概率

```
γ(i,j,p) = F[i] · θ_p · B[j] / Z
```

其中 `F[i]` 是前缀 `x[:i]` 所有切分的对数概率和，`B[j]` 是后缀 `x[j:]` 的对数概率和。短语 `p` 在全部帧上的后验期望频数为

```
E_p = Σ_{frames x} Σ_{边 (i,j) 匹配 p} γ(i,j,p)
```

更新规则（即题目定义）为

```
w_p = E_p + α,          θ'_p = w_p / Σ_q w_q
```

`phrasevault.expected_counts` / `posterior_expected_counts` 实现该前向-后向；`phrasevault.update_phrase_model` 执行一次更新；`phrasevault.shared_model`（别名 `build_shared_model`）严格按字面定义，从**调用方给定的初始模型**做一次更新并在 `P` 精度上量化，返回该单步共用模型（`FitResult.first_model` 与之相等）。

### 自洽不动点（重分片得到相同模型）

`phrasevault.fit_phrases`（别名 `train_phrases`）从给定初始模型出发，按上述更新做全精度 EM 迭代至容差（默认 `1e-13`）与闭合，再在调用方精度层做自稳定性打磨：反复执行公开更新，直到再更新一次后精度频数表不变。返回的 `FitResult.model` 满足

```
update_phrase_model(model, frames).frequencies == model.frequencies
fit_phrases(frames, vocab, initial=model).model.frequencies == model.frequencies
```

即“重分片也应得到相同的模型”。模型对象同时持有：

- `weights`：闭合的全精度平滑频数 `w`（分布以 `normalize(weights)` 为准，供后验与 Viterbi 使用）；
- `frequencies`：`w` 在 `P` 精度上的最大余数量化整数表（每个 ≥1、和为 `P`），是序列化与归档绑定的频数制品。

量化的余数排序在 `1e-12` 网格上比较并以短语编号为最终平局裁决，避免 log 空间 ~1e-15 数值噪声翻转精确平局。

### 最高概率合法切分

`phrasevault.best_segmentation`（别名 `segment_frame`；批量 `segment_all`）用 Viterbi 求 `argmax_s log P(s|x,θ)`：`dp[j]` 为前缀最优对数概率，按起点递增、短语编号顺序松弛，仅在严格更优时更新，故等概率切分有确定性的首选。返回 `Segmentation(frame, phrase_ids, phrases, log_probability, probability)`，其 `reconstruct()` 必等于原帧；实现内会校验覆盖合法性。`best_segmentation_by_enumeration` / `enumerate_segmentations` 提供小规模暴力枚举预言机。

## 归档格式

### 二进制归档 `PHV1`（`write_phrase_archive` / `open_phrase_archive`）

```
归档头   b'PHV1' | model_blob_len:u32 | frame_count:u32
模型块   PMV1 | V:u32 | K:u32 | P:u32(0 表示原始浮点权重) | α:f64
         | 每个短语: L:u32 | L 个 symbol:u32
         | K 个频数: P>0 时 u32，否则 f64
目录     frame_count × (offset:u64, length:u32)，偏移相对目录末尾的帧区，连续且无尾部数据
帧记录   PFR1 | N:u32(原始符号数) | M:u32(短语数) | bits:u32 | model_id:32B
         | payload（M 个短语编号按 id_width=max(1,⌈log2 K⌉) 位 MSB 打包，填充位必须为零）
         | crc32:u32（覆盖帧头与载荷）
```

- 归档用**精度频数视图** `model.precision_view()`（整数表即分布 `q/P`）切分并序列化模型，因此打开归档后用其模型重跑 Viterbi 得到与归档记录完全相同的编号序列。
- 每帧携带 `model_id = sha256(打包模型)`；解码时校验模型身份、CRC、声明长度、填充位、目录区间与尾部数据；截断、翻转、追加、错模型均抛 `ValueError`。
- `decode_phrase_frame(archive.model, archive.frame(i))` 可**只取第 i 帧**解码：按编号取词表短语并拼接，长度必须等于帧头 `N`，从而任意单帧无损还原原始符号串。`decode_phrase_archive` 解码全部帧；`inspect_phrase_archive` 返回 `PhraseFrameSummary(index, symbols, phrases, bits, wire_bytes, model_id)`。

### JSON 交换（`dumps_json_archive` / `loads_json_archive`）

`phrasevault-json/1` 文档含模型（字母表、有序短语、precision、pseudocount、frequencies）与每帧 `symbol_count`、`phrase_ids`；同样可还原符号串并拒绝非法文档。

## 公开 API

```python
from phrasevault import (
    PhraseVocabulary, PhraseModel, FitResult, Segmentation,
    PhraseArchive, PhraseFrame, PhraseFrameSummary,
    fit_phrases, train_phrases, shared_model, build_shared_model,
    update_phrase_model, posterior_expected_counts, expected_counts,
    quantize_frequencies, normalize_weights, build_model,
    best_segmentation, segment_frame, segment_all,
    best_segmentation_by_enumeration, enumerate_segmentations,
    write_phrase_archive, open_phrase_archive,
    decode_phrase_frame, decode_phrase_archive, inspect_phrase_archive,
    pack_phrase_model, unpack_phrase_model, pack_phrase_frame,
    unpack_phrase_frame, phrase_model_digest,
    model_to_dict, model_from_dict, archive_to_dict, archive_from_dict,
    dumps_json_archive, loads_json_archive,
)
# 同一套名字也可从 cdfvault 顶层导入，例如：
from cdfvault import fit_phrases, write_phrase_archive, open_phrase_archive
```

典型用法：

```python
vocab = PhraseVocabulary([(0,), (1,), (2,), (0, 1), (1, 2), (0, 1, 2)], 3)
frames = [(0, 1, 2) * 12, (0, 1) * 10, (1, 2) * 20]
result = fit_phrases(frames, vocab, (1.0,) * vocab.phrase_count,
                     pseudocount=1.0, precision=4096)
model = result.model
raw = write_phrase_archive(frames, model)
archive = open_phrase_archive(raw)
original = decode_phrase_frame(archive.model, archive.frame(0))  # 任意单帧
```

## 工作流（`phrase_example.py`）

| 标识 | 场景 | 断言的不变量 |
| --- | --- | --- |
| `posterior_formula` | 手算后验 | `(0,0)` + 单符号/双短语、θ=(.5,.5) 时 E=(2/3,2/3)，α=1、P=10 得频数 (5,5) |
| `fit_shared_model` | 三端汇总拟合 | 频数正整数和为 P；更新与重拟合均同模；反复出现的短语取得最大份额 |
| `viterbi_optimal` | 最优切分 | 小帧上 Viterbi 对数概率等于暴力枚举最大值且覆盖原串 |
| `archive_roundtrip` | 分帧归档 | 六帧全部与任意单帧独立还原；存储切分等于归档模型下 Viterbi；返回位数目录 |
| `precision_sweep` | 精度试算 | P∈{8,32,256,4096} 频数正且和为 P；P=4<K=8 被拒绝 |
| `resegment_stable` | 重分片同模 | 重复切分确定；一次更新与重新拟合的频数均不变 |
| `corrupt_archive` | 损坏拒绝 | 截断/末字节缺失/追加/翻转均被识别 |
| `degenerate_alphabet` | 退化字母表 | 单符号词表 P=1、91 个符号帧与空帧无损往返 |
| `json_archive_roundtrip` | JSON 交换 | 模型与帧切分往返一致 |

## 源码职责

- `phrasevault/limits.py`：协议常量与上限。
- `phrasevault/vocabulary.py`：`PhraseVocabulary`、词表/帧校验。
- `phrasevault/precision.py`：`quantize_frequencies`（最大余数正整数量化）、`normalize_weights`。
- `phrasevault/model.py`：`PhraseModel`、`build_model`、初始模型归并 `coerce_initial_probabilities`。
- `phrasevault/expected.py`：log 空间前向-后向与后验期望频数。
- `phrasevault/training.py`：`shared_model`（单步公式）、`fit_phrases`（EM 不动点+精度自稳定）、`FitResult`、`update_phrase_model`。
- `phrasevault/segment.py`：`Segmentation`、Viterbi `best_segmentation`、暴力枚举预言机。
- `phrasevault/bitpack.py`：短语编号定宽 MSB 打包与填充校验。
- `phrasevault/wire.py`：`PMV1`/`PFR1` 序列化、CRC、模型指纹。
- `phrasevault/archive.py`：`PHV1` 归档、目录、`PhraseArchive`、写入/打开/单帧与全量解码/检查。
- `phrasevault/jsonio.py`：JSON 模型与归档交换。
- `phrase_example.py`：九条断言式工作流与 JSON 运行器。
- `test_phrasevault.py`：23 个 `unittest` 用例，含 270+ 随机小例上与暴力枚举预言机的逐条对拍、400+ 随机配置的幂等/归档连贯性压力检查（可重复运行多 seed）。

## 验证边界

- 仅使用 Python 3.11 标准库；在仓库根目录运行上述命令。
- 所有数值结论以浮点容差核对；手算例与暴力枚举只在小帧上使用（枚举为指数复杂度，长帧不得暴力）。
- 规模上限为保护性常量（短语数/帧长/帧数/精度），超出即 `ValueError`；调用方应按场景选择足够覆盖词表的精度。
- 归档的安全性边界是协议完整性与身份绑定（魔数、长度、CRC、模型指纹、目录区间），不是加密；损坏数据一律拒绝而非猜测恢复。
