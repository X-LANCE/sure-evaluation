# 视觉 Benchmark Verifier 评分构造说明

本文档说明视觉 benchmark 中 verifier 的评分构造，覆盖九个任务：MME、MMBench、MMMU、MathVista、OCRBench、DocVQA、ChartQA 以及 CV-Bench 2D/3D。

Verifier 由确定性的本地规则组成：不做模型推理、不加载权重、不使用 LLM judge。模型输出原始文本后，SURE 负责对齐样本、提取答案、按任务协议判分并聚合出主分数和分项指标。

代码位置：

- 共享输入契约与样本加载：`src/sure_eval/evaluation/vision_samples.py`
- 共享答案提取与比较：`src/sure_eval/evaluation/vision_answers.py`
- 各任务评分节点：`src/sure_eval/evaluation/nodes/scoring/<node>/node.py`
- 各任务路由与报告组装：`src/sure_eval/evaluation/tasks/<task>/pipeline.py`
- 数据集转换：`src/sure_eval/evaluation/conversion/vision_<dataset>/convert.py`

## 1. 总体构造

```
源数据集 (Parquet)
  -> conversion/vision_* 转换器
  -> samples.jsonl (+ images/，MMBench 额外输出 groups.jsonl)
模型推理（外部完成）
  -> predictions.jsonl（原始模型文本）
  -> tasks/<task>/pipeline.py 调用对应 scoring 节点
  -> EvaluationReport（report.score 为主分数，details.scoring_result 含逐样本与分项明细）
```

### 1.1 样本契约（samples.jsonl）

每行一个样本，必填字段为 `sample_id`、`dataset`、`split`、`question`、`images`、`task_type`；评测样本还必须有非空字符串 `answer`。

| task_type | 含义 | 附加要求 |
| --- | --- | --- |
| `multiple_choice` | 选择题 | 必须有非空 `choices` 字符串列表 |
| `yes_no` | 是/否题 | 无 |
| `numeric` | 数值题 | 无 |
| `free_form` | 开放文本 | 无 |

`images` 是有序非空列表（MMMU 等多图样本依赖顺序语义）；相对路径按清单所在目录解析，加载时校验图片文件存在。`metadata` 必须是 JSON 对象，各任务的判分和分项统计依赖其中的任务特定字段。转换器负责保证图片、题目、答案和元数据的一致性。

### 1.2 预测契约（predictions.jsonl）

每行一条模型原始输出：

```json
{
  "sample_id": "mmmu-Accounting-validation_1",
  "response": "The answer is B.",
  "model_id": "Qwen3-VL-8B-Instruct",
  "finish_reason": "stop",
  "latency_ms": 842.0,
  "metadata": {}
}
```

`response` 是未经处理的原始文本。`sample_id` 必须唯一，预测 ID 与样本 ID 必须完全一致；缺失或多余的 ID 会直接报错，不做模糊匹配。

`finish_reason` 用于标识生成是否被截断：当取值为 `length`、`max_tokens`、`max_new_tokens`、`token_limit` 或 `truncated`（大小写不敏感）时，评分器将样本判为 `correct=False`、reason=`truncated_response` 并计入 `truncated_predictions`，不再使用回退抽取结果。缺失或为空时按完整响应处理。

## 2. 共享答案提取与比较层

除 OCRBench、DocVQA 使用各自的多参考匹配外，其余任务先通过 `extract_vision_answer(sample, response)` 把原始文本转成带类型的 `VisionAnswer`，再通过 `score_vision_response` 与参考答案比较。提取规则按 `task_type` 分派。

### 2.1 文本归一化

不同 `task_type` 使用不同的文本归一化策略，避免用同一种标点剥离规则破坏数学或符号语义。

所有任务共用的基础步骤：

1. 把多种 Unicode 连字符/破折号（`‐`、`‑`、`‒`、`–`、`—`、`―`、`−`、`﹣`、`－`）统一替换为 ASCII `-`；
2. Unicode NFKC 归一化；
3. 折叠所有空白为单空格并去首尾。

**开放文本 `free_form`（`normalize_vision_text`）**：

4. 仅剥离非语义首尾标点：逗号、分号、冒号、问号、引号、反引号、脚注星号 `*`、中文 `。；：？，、！` 和成对外层方括号 `[...]`；
   - `.` 只在不是前导小数点时剥离：`.5` 保留前导小数点，与 `5` 不相等；句末 `12.` 仍按句末标点处理；
   - `!` 在阶乘语境保留：`5!`、`(n+1)!`、`5!!` 保留 `!`；普通句末感叹 `Yes!` 剥离 `!`；
   - `()`、`{}` 以及内部括号全部保留，因此 `(a+b)/6`、`(-a+b+3)/6` 等数学分组不会被拆开；
   - 反斜杠 `\` 明确不在剥离白名单中，`\sqrt{2}` 不会与 `sqrt{2}` 相等；
   - `-`、`+`、`%`、`$`、`/`、`=`、`<`、`>`、`^`、`_`、`#`、`@`、`&`、`|`、`~` 等符号全部保留，因此 `-12` 与 `12`、`+12` 与 `12`、`12%` 与 `12`、`$12` 与 `12` 都不相等；
5. casefold（不区分大小写）。

**选择题 `multiple_choice`（`normalize_choice_text`）**：只执行基础步骤和 casefold，**不剥离任何首尾标点**。选项中的正负号、小数点、阶乘、括号、星号和反斜杠都保留，因此 `-0.01m` 与 `+0.01m`、`s` 与 `s+`/`s*`、`(a+b+3)/6` 与 `(-a+b+3)/6` 等选项保持可区分。

**是/否题 `yes_no`**：直接提取最终的 `yes`/`no` token，不做文本标点剥离。**数值题 `numeric`**：使用数值表达式解析成 `Decimal` 比较，不做文本标点剥离。

OCRBench 和 DocVQA 使用各自独立的归一化：NFKC + casefold + 空白折叠 + 去首尾，不去首尾标点。OCRBench 另外增加两级容错回退（标点/空白容错和数学公式空白容错），详见 3.5。

### 2.2 选择题 `multiple_choice`

按以下优先级依次尝试，命中即停止：

1. **显式选项标记**：正则匹配 `answer/option/choice/letter is (X)` 或 `answer/option/choice/letter: (X)` 形式的字母（大小写不敏感），并过滤到 `choices` 范围内的字母；关键词后要求词边界；若匹配到的是小写 `a` 且后面紧跟英文单词（例如 `answer is a logarithmic function` 中的冠词 `a`），不会当作选项 A，而是继续走后续规则匹配完整选项文本。若响应去掉空白后本身就是一个合法字母，也走此路径；
2. **整串选项文本精确匹配**：使用不剥离标点的 `normalize_choice_text` 归一化响应和 `choices[i]`，二者完全相等；
3. **行首选项标记**：响应以 `(A)`、`B.`、`C:` 等字母标记开头，或以 `1.`、`(2)`、`3:` 等 1-based 数字编号开头（映射到对应位置的选项；若多个选项文本相同，则保留全部等价索引）；数字编号分隔符后不能紧跟数字，避免把 `1.5`、`2.5%` 误识别为编号 1/2；
4. **显式文本答案标记**：响应中最后一个 `answer/option/choice is|was|:|=` 标记后的文本如果以某个完整选项文本开头（按最长前缀、且选项文本边界合法），直接确定该选项；例如 `The answer is red because blue is slower.` 只选 `red`，不会因为解释里出现 `blue` 而判歧义；
5. **选项文本子串匹配**：归一化后在响应中查找非空选项文本，按选项归一化长度降序收集命中索引；如果某个较短选项文本的某次出现完全包含在某个更长命中选项文本的出现范围内，则该次出现被忽略（例如响应 `The answer is PH3.` 只命中 `PH3`，不会同时把其中的 `H3` 当成第二个候选；`same` 也不会被从 `Not the same` 中额外匹配出来）。只有存在不被更长命中选项覆盖的独立出现时才保留该选项。同时施加边界检查：选项文本首/尾为字母数字时，不能紧邻字母数字，也不能紧邻数字小数/千分位分隔符后的数字（因此 `cat` 不匹配 `category`，`1` 不匹配 `10` 或 `1.5`）；
6. 全部未命中则 `valid=False`（判错，reason=`invalid_answer`）。

参考答案解析优先使用 `metadata.answer_choice_indices`（整数列表，过滤到选项范围内）；没有该字段时对 `answer` 使用同一套选择题提取规则。这样可保留选项文本重复导致的等价索引，例如两个相同的 `18` 同时映射为正确索引。

歧义规则：同一提取路径识别出多个**不同**候选选项时标记 `ambiguous=True`，判分时即使其中一个候选正确也判错（reason=`ambiguous_choice`）。重复同一个选项、`choices` 中重复的相同文本保留多个等价索引、以及被更长选项文本完整包含的子串出现，都不算歧义。行首数字编号按编号本身确定选项，不会让编号数字再命中某个数字型选项文本（例如响应 `1. 0.3` 不会因为选项里有 `1` 而被判为两个候选）。

判分：预测选项索引集合与参考选项索引集合有交集即正确（reason=`choice_match`），无交集判错（reason=`choice_mismatch`）。

### 2.3 是/否题 `yes_no`

按以下优先级从响应中确定最终 yes/no 答案，而不是直接扫描整段响应后判歧义：

1. **显式答案标记**：`Final Answer: Yes`、`The answer is no`、`答案：是` 等形式（取最后一个标记后的 `yes`/`no`）；
2. **行首答案**：响应开头（允许 `1.`、`(A)`、`**` 等编号/强调前缀）就是 `Yes` 或 `No`；例如 `1. Yes`、`(A) No`。`yes and no`、`yes or no` 这类并列表达不会被当作行首答案；
3. **末尾独立行**：最后一个非空行是独立的 `Yes`/`No`（可带编号、标点或粗体）；
4. **结论句式**：`therefore/thus/hence/so/conclusion ... yes/no` 形式的最终结论（取最后一个匹配）；
5. 以上都未命中时回退到整段响应搜索：用词边界正则查找 `yes`/`no`（大小写不敏感），去重后恰好有一个 token 才有效；同时出现 `yes` 和 `no` 判无效并标记 `ambiguous=True`；找不到 token 也判无效。

高优先级规则确定答案后，解释部分出现的另一个 `yes`/`no` 不会再把答案变成歧义（例如 `The answer is Yes because there is no dog.` 判为 `Yes`）。判分：预测归一化值等于参考归一化值即正确（reason=`yes_no_match`），否则 reason=`yes_no_mismatch`。

### 2.4 数值题 `numeric`

数字 token 支持可选正负号（含 Unicode 负号 `−`、`－`）、逗号/空格/不换行空格千分位（如 `1,541.08`、`35 294.6`）、小数、科学计数法（如 `2.58e+3`、`10^{-3}`、`1.5 \times 10^{-3}`）、简单 LaTeX 分数 `\frac{a}{b}` 和百分号；`\boxed{...}` 支持一层嵌套花括号，因此 `\boxed{\frac{1}{2}}`、`\boxed{10^{-3}}` 也可解析。复杂 LaTeX 表达式仍不保证支持。提取按以下优先级选择“最终答案”，而不是无条件取整段响应最后一个数字：

1. 最后一个 `\boxed{...}` 中的数字；
2. 显式答案标记（`Final Answer:`、`Answer:`、`答案` 等）所在行或下一行：标记后必须紧跟 `is/was/are/were`、`:`/`：`/`=` 或行尾，避免把响应里复述的 prompt hint（如 `provide the final value, e.g., 1.2`）误认成答案标记；随后优先行内粗体数字，其次 `is/was/are/were/equals/=` 后的数字，否则取该行第一个数字；
3. 响应最后一个非空行如果是独立数字（可带单位/百分号/货币符号），直接采用；
4. 响应首行或尾行中的粗体答案数字（上下文为 `is/was/reaches/peak/in the year` 等）；
5. 响应尾行或首行的答案句式（含 `answer/value/percentage/result/difference/total/...` 等关键词，且出现 `is/was/equals/=` + 数字）；
6. 响应其他行中的粗体答案数字（同上上下文约束；用于模型把答案加粗写在中间段落的场景）；
7. 以上都未命中时，只在最后一个非空行中取最后一个数字 token 作为兜底；如果最后一行是 `hint/e.g./for example` 等 prompt 提示复述，或最后一行不含数字，则判无效，不再从长推理的中间位置抓取旧数字。

- 单独记录百分号状态 `numeric_percent` 供诊断使用；
- `numeric_equal` 支持 `percent_mode` 控制百分号语义：
  - `semantic`（默认）：把 `%` 当 `/100` 换算后再比较。`50%` 与参考 `0.5` 相等；`0.5%` 与参考 `0.5` 不相等；`62%` 与参考 `62` 不相等；
  - `percentage_points`：把 `%` 当单位标记忽略，直接比较显示数值。`62%` 与参考 `62` 相等，`0.5%` 与参考 `0.5` 相等。用于 ChartQA 的百分比点口径，以及 MathVista 中题干/prompt/unit 含 `%` 或 `percent` 的百分比题；
- 找不到数字或 Decimal 解析失败判无效。

判分 `numeric_equal`：

```
|pred - ref| <= max(absolute_tolerance, |ref| * relative_tolerance)
```

默认绝对容差和相对容差均为 0，即精确数值相等；`semantic` 模式下先按百分号换算到统一尺度，再计算差值。各任务按需传入容差和 `percent_mode`。仍建议模型输出简洁的最终答案；如果响应包含多步推理，提取器会优先采用显式答案、粗体答案或首尾行的答案句式，并避免把 prompt 复述和被截断长推理中的旧数字当作答案。

### 2.5 开放文本 `free_form`

预测答案按以下优先级从响应中提取最终答案片段，再做归一化：

1. 最后一个 `\boxed{...}` 中的内容（method=`free_form_boxed`）；
2. 最后一个显式答案标记 `Final Answer` / `Answer` / `答案` + `is`/`was`/`:`/`=` 后的首个非空行；如果该行以 `**...**` 粗体开头则取粗体内容（method=`free_form_answer_marker`）；
3. 最后一个非空行中的最后一个粗体片段（method=`free_form_bold`）；
4. 多行响应的最后一个非空行（method=`free_form_last_line`）；
5. 以上均未命中时回退到归一化整段响应（method=`free_form_text`）。

- 参考：`metadata.reference_answers`（全部为非空字符串的列表）优先，否则使用 `answer` 单值，参考直接归一化，不经过预测提取器；
- 判分：提取后的预测与**任一**参考经 `normalize_vision_text` 归一化后完全相等即正确（reason=`reference_text_match`），否则 reason=`reference_text_mismatch`。

比较仍是归一化字符串精确匹配：不是语义判断，不做推理链抽取，也不接受“参考是响应子串”或“响应是参考子串”的宽松匹配。提取规则只裁剪出模型声明的最终答案片段；模型输出应简洁，解释性文字仍可能导致判错。

### 2.6 判分结果与 reason

`score_vision_response` 先检查预测和参考是否都有效：任一无效直接返回 `correct=False`、reason=`invalid_answer`。后续 reason 取值如下：

| 情况 | correct | reason |
| --- | --- | --- |
| 预测或参考无效 | False | `invalid_answer` |
| 预测被截断（finish_reason 表示截断） | False | `truncated_response` |
| 选择题提取出多个不同候选 | False | `ambiguous_choice` |
| 选择题索引有交集 / 无交集 | True / False | `choice_match` / `choice_mismatch` |
| 是/否一致 / 不一致 | True / False | `yes_no_match` / `yes_no_mismatch` |
| 数值在容差内 / 超出容差 | True / False | `numeric_match` / `numeric_mismatch` |
| 开放文本命中 / 未命中任一参考 | True / False | `reference_text_match` / `reference_text_mismatch` |
| MathVista 整数分支比较完成 | 按比较结果 | `integer_match` / `integer_mismatch` |
| MMMU 开放题按官方 parser 命中 / 未命中 | True / False | `mmmu_open_match` / `mmmu_open_no_match` |
| OCRBench 子串命中 / 未命中 | True / False | `reference_substring_match` / `reference_substring_no_match` |
| DocVQA 精确命中 / 部分命中 / 未命中 | 按 ANLS | `anls_exact_match` / `anls_partial_match` / `anls_no_match` |

## 3. 各任务 Verifier

### 3.1 MME

评测数据为 MME `test`，全部转成 `yes_no`。

**转换器契约（`conversion/vision_mme_test`）**

- 按源数据 `question_id` 分组，每组必须恰好两行，且同 category、共享同一张图；
- 答案为 `Yes`/`No`（转换器做 `strip().title()` 后校验）；
- `sample_id = mme-test-<sha256(question_id)[:16]>-q<pair_position>`；
- `metadata` 含 `category`、`pair_id`、`pair_position`（0/1）、`pair_size=2`、`source_question_id`；
- 同时输出 `groups.jsonl`，但评分节点只依赖样本 `metadata` 重建 pair。

**评分节点（`scoring/mme_accuracy`，v2）**

- 校验 `dataset=MME`、`task_type=yes_no`、非空 `metadata.pair_id` 和 `metadata.category`；
- 每个 `pair_id` 必须恰好两条样本且 `pair_position` 集合为 `{0, 1}`，否则报错；
- 单题判分走共享 `yes_no` 提取与比较。

**聚合指标**

- `acc = 正确题数 / 总题数`；
- `acc_plus = 配对正确数 / 总配对数`，pair 内两题都正确才算该 pair 正确；
- `category_scores[category]` 报告该 category 的 `acc`、`acc_plus`、`correct`、`total`、`pair_correct`、`pair_total`；
- `invalid_predictions` 统计 reason=`invalid_answer`、`truncated_predictions` 统计 reason=`truncated_response` 的样本数；逐样本明细和 `per_group` 明细一并保留。

**主分数**

`report.score` 取用户选择的 metric（`acc` 或 `acc_plus`），两者都在同一 run 中计算并保留。主分数是 `[0, 1]` 比例，不是 MME 榜单的类目加总点数；当前节点不输出单一类目加总 `score` 字段。

### 3.2 MMBench

评测数据为 MMBench `en/dev`，使用 CircularEval 协议。

**转换器契约（`conversion/vision_mmbench_en_dev`）**

- 源数据按 `index % 1_000_000` 得到 `base_id`，按 `index // 1_000_000` 得到 round 编号；同组 round 必须从 0 连续；
- 同组各轮选项值集合一致、正确选项文本一致、共享同一张图；答案字母必须在选项范围内；
- 正常情况 `round_count == option_count` 时标 `complete=true`；
- 源数据存在“4 个选项但只有 3 轮、D 为固定 meta 选项（如 all of the above）”的已知模式：转换器显式校验前三个选项按轮次循环旋转、D 固定，将该组标为 `complete=true`、`expected_round_count=3`，并在 group 中记录 `repair`；
- 其他轮次/选项不匹配的组保留源行，标 `complete=false` 并在 group 中记录 `source_anomaly`，**不合成缺失轮次**；
- `sample_id = mmbench-en-dev-<base_id>-r<round_id>`，`metadata` 含 `base_id`、`round_id`、`round_count`、`category` 等；
- 必须把转换器生成的 `groups.jsonl` 与 `samples.jsonl` 配对使用。

**评分节点（`scoring/mmbench_circular`，v2）**

- 需要 `samples_jsonl`、`predictions_jsonl`、`groups_jsonl` 三个输入；
- 校验 `dataset=MMBench`、`task_type=multiple_choice`；
- group 校验：`group_id` 非空、`sample_ids` 非空且不重复、引用的样本都存在；所有样本都必须被某个 group 覆盖；
- 单轮判分走共享 `multiple_choice` 提取与比较。

**聚合指标**

- `round_accuracy = 答对轮数 / 总轮数`（所有样本）；
- `circular_accuracy = 完整组中所有轮都答对的组数 / 完整组数`；`complete=false` 的组从主分母剔除，并记录在 `incomplete_group_ids` 中；
- `category_scores[category]` 同时给出 round 和 circular 两个口径；
- 报告保留 `per_group`（含 `sample_correct` 向量）、`per_sample`、`incomplete_group_count`、`invalid_predictions`。

**主分数**

`report.score = circular_accuracy`。

### 3.3 MMMU

评测数据为 MMMU `validation`，覆盖 30 个 subject。

**转换器契约（`conversion/vision_mmmu_validation`）**

- 必须恰好 30 个 subject、每个 subject 30 题，否则报错；
- `question_type=multiple-choice` 转 `multiple_choice` 并保留 `choices`；`question_type=open` 转 `free_form`；
- `image_1` 到 `image_7` 按槽位顺序物化并记录 `role`，至少需要一张图；
- `sample_id = mmmu-<source_id>`；`metadata` 含 `subject`、`subfield`、`question_type`、`topic_difficulty`、`source_id`、`image_slots`。

**评分节点（`scoring/mmmu_accuracy`，v2）**

- 校验 `dataset=MMMU`、非空 `metadata.subject`；
- `question_type` 分项取 `metadata.question_type`，缺失时回退到 `task_type`；
- 选择题走共享 `multiple_choice` 规则；
- 开放题实现 MMMU 官方 `parse_open_response` / `eval_open` 规则（上游 `mmmu/utils/eval_utils.py`）：
  - 参考答案优先取 `metadata.reference_answers`（非空字符串列表）；否则对 `answer` 尝试 `ast.literal_eval`，能解析为非空字符串列表时按列表展开（MMMU 部分开放题答案是字符串列表），否则视为单值参考；
  - 预测响应先 `strip()`，去掉首尾 `.` 并转小写，再按 `.\s(?=[A-Z])` 或换行切段；每个片段按官方顺序依次查找 `could be `、`so `、`is `、`thus `、`therefore `、`final `、`answer `、`result ` 等 indicator（对与 `.` 切分的片段额外把 `=` 作为最后一个 indicator），取最短尾部作为 key response；如果没有命中 indicator，则使用整段响应；
  - 候选集合包含所有 key response 本身，以及在其中按官方 3 个数字正则匹配出的数字字符串（三位千分位整数、科学计数法、普通整数/小数）；每个候选按官方 `normalize_str` 归一化：可转成 `float` 的去掉逗号后按 `round(value, 2)` 转成数值，否则转小写，单字符文本同时生成前后带空格的两种形式（用于边界匹配）；
  - 判分：任一归一化候选与任一归一化参考相等，或参考为字符串且是候选字符串的子串，即正确（reason=`mmmu_open_match`）；否则 `mmmu_open_no_match`。该判分只实现官方规则，不做语义归一化，也不额外引入子串方向或数值容差；
- `per_sample` 在开放题上额外记录 `parsed_prediction` 与 `parsed_references`，details 中写入 `open_answer_policy`（上游仓库、commit、函数名）供复现；
- details 中同时给出 `subject_scores`、`domain_scores`（按 MMMU 官方 6 个 domain 分组的 subject 聚合）和 `question_type_scores`。

**聚合指标与主分数**

- `accuracy = 正确样本数 / 总样本数`（主分数）；
- `domain_scores` 按 Art and Design / Business / Science / Health and Medicine / Humanities and Social Science / Tech and Engineering 输出 `accuracy/correct/total`；
- `subject_scores` 按 30 个 subject 输出 `accuracy/correct/total`；
- `question_type_scores` 按 `multiple-choice` / `open` 输出 `accuracy/correct/total`；
- 保留 `invalid_predictions`、`truncated_predictions` 和 `per_sample`。

### 3.4 MathVista

评测数据为 MathVista `testmini`，转换器强制校验共 1000 行。

**转换器契约（`conversion/vision_mathvista_testmini`）**

- 校验 `question_type ∈ {multi_choice, free_form}`、`answer_type ∈ {text, integer, float, list}`；
- `multi_choice` 必须 `answer_type=text`，转 `multiple_choice`，并校验答案能匹配某个选项；
- free_form 的 `integer`/`float` 转 `numeric`，`list` 转 `free_form`；
- 在 `metadata` 中写入 `answer_type`、`question_type`、`answer_value`、`unit`、`precision`，以及从原数据合并的 `source`、`category`、`task`、`context`、`grade`、`language`、`skills`；
- 选择题还会写入 `answer_choice_indices`、`answer_choice_letters`、`answer_choice_ambiguous`（同一答案文本匹配多个选项时记录，判分时由参考索引集合参与交集判断）；
- `sample_id = mathvista-testmini-<pid>`。

**评分节点（`scoring/mathvista_accuracy`，v2）**

`answer_type` 取 `metadata.answer_type`；缺失时按 `task_type` 推断（`multiple_choice→text`、`numeric→float`、其余→`list`）。分支规则：

- `integer`：对预测和参考分别做数值提取，双方都有效时按 `numeric_equal` 的 `percent_mode` 做精确比较（零容差），比较成功时 reason=`integer_match`，不相等时 reason=`integer_mismatch`；不做截断（例如 `2.9` 不会匹配 `2`，`2.0` 与 `2` 相等）。任一预测/参考无效时返回 reason=`invalid_answer`，并计入 `invalid_predictions` 统计；
- `float`：若 `metadata.precision` 是数值，使用共享数值比较（命中 `numeric_match`，超出容差 `numeric_mismatch`），绝对容差为 `0.5 * 10^(-precision)`；没有有效 `precision` 时使用默认精确数值比较；
- `percent_mode` 选择规则：`metadata.unit` 或 `question`/`prompt` 含 `%` 或 `percent`（如 percentage）时使用 `percentage_points`，否则使用 `semantic`（把百分号视为 `/100` 的比例值）；
- `text`（选择题）：共享 `multiple_choice` 规则；
- `list`：共享 `free_form` 规则，先按 2.5 的分层规则提取最终答案片段，再与任一参考做归一化文本精确匹配；不做结构化列表解析或列表元素排序比较。

**聚合指标与主分数**

- `accuracy = 正确样本数 / 总样本数`（主分数）；
- `breakdowns` 按 `answer_type`、`question_type`、`source`、`category`、`task`、`context`、`grade`、`language` 出分项；`skills` 是列表，样本会进入列表中每个 skill 的分项；
- 保留 `invalid_predictions`、`truncated_predictions` 和 `per_sample`。

### 3.5 OCRBench

评测数据为 OCRBench `test`，全部为 `free_form`。

**转换器契约（`conversion/vision_ocrbench_test`）**

- 源 `answer` 必须是非空字符串列表，写入 `metadata.reference_answers`，`answer` 字段取第一个参考；
- `metadata` 含 `source_dataset`、`question_type`、`reference_count`；
- `sample_id = ocrbench-test-<row_index:04d>`。

**评分节点（`scoring/ocrbench_score`，v2）**

- 校验 `dataset=OCRBench`；
- 参考取 `metadata.reference_answers`，若缺失或为空则回退到 `[answer or ""]`；
- 第一层（基础归一化）：对预测和每个参考做 NFKC + casefold + 空白折叠 + 去首尾（不去标点），**任一非空归一化参考是归一化预测的子串**即正确；
- 第二层（标点/空白容错回退）：当第一层未命中，且参考的字母数字字符数至少为 3 时，双方做 NFKC + casefold，并执行保守的格式归一化：移除成对 markdown 强调符号（`**...**`、`__...__`、反引号）、行首 markdown 列表标记、数字千分位逗号（如 `1,055` → `1055`）和 `®`/`™`/`©`，把逗号/句点/冒号/引号/分号等非运算符标点转为空格，再删除运算符周围的空格后做子串匹配。**运算符和数学/代码字符**（`+ - * / = < > % ^ _ {} [] () & | ~ # @ $ \`）会被保留，小数点、数字逗号和冒号在数字之间时也会保留（`3.14`、`1,23`、`18:30` 不会被拆开），因此 `a+b` 不会匹配 `a b`、`1+1=2` 不会匹配 `1123`，只会容忍 `a + b` 与 `a+b` 的空格差异；短参考（少于 3 个字母数字字符，如 `A.`、`U.S.`）不启用该回退，避免因标点被剥离而过度匹配；
- 第三层（数学公式空白容错回退）：当响应和参考都含数学标记（`\`、`^`、`_`、`{`、`}`、`=`、`$`）且第二层也未命中时，双方移除 `$` 并删除所有空白后做子串匹配，用于处理 LaTeX/手写公式的空格差异（如 `( 3 x + y )` 与 `(3x+y)`、`\frac { 2 } { 3 }` 与 `\frac{2}{3}`）。该层保留运算符和标点字符，不会把 `1+1=2` 压缩成纯数字串；
- 判分：任一层命中即正确。预测为空、或参考为空串都不命中。

**聚合指标与主分数**

- `score = 正确样本数 / 总样本数`（主分数，`[0, 1]` 比例，不是 OCRBench 原始点数加总）；
- `score_100 = 100 * score`；
- `dataset_scores` 按 `metadata.source_dataset`、`question_type_scores` 按 `metadata.question_type` 出分项；
- 保留 `per_sample`，其中记录原始预测、参考列表、`correct` 和 `reason`；`truncated_predictions` 统计截断响应；该节点不保存共享层的结构化提取结果。

不提供 OCRBench v2 评分。

### 3.6 DocVQA

评测数据为 DocVQA `validation`，全部为 `free_form`。

**转换器契约（`conversion/vision_docvqa_validation`）**

- 源 `answers` 必须是非空字符串列表，写入 `metadata.reference_answers`，`answer` 取第一个参考；
- `question_types` 必须是非空字符串列表，写入 `metadata.question_types`；
- 校验 `data_split == "val"`，`questionId` 唯一；
- `sample_id = docvqa-validation-<questionId>`。

**评分节点（`scoring/docvqa_anls`，v2）**

- 校验 `dataset=DocVQA`；
- 参考取 `metadata.reference_answers`，否则回退 `[answer or ""]`；
- 预测和参考做简单归一化（NFKC + casefold + 空白折叠 + 去首尾，不去标点）；
- 对每个参考计算：

```
score_ref = 1 - levenshtein(pred, ref) / max(len(pred), len(ref))
```

  - 预测或参考为空串时该参考得分为 0；
  - 相似度 `< 0.5` 时置 0；
  - 所有参考按字符（Python 字符，不是词）计算编辑距离。
- 样本 ANLS 取所有参考得分的最大值。

**聚合指标与主分数**

- `anls = 各样本 ANLS 的均值`（主分数）；
- `exact_accuracy = 样本 ANLS 恰为 1.0 的比例`；
- `threshold = 0.5`；
- `question_type_scores` 按 `metadata.question_types` 出分项：样本可多标签，会进入每个 question_type 的分桶，分项只报告均值 `anls` 和 `total`；
- 保留 `per_sample`（含原始预测、参考列表、`anls`、`exact`、`reason`）与 `truncated_predictions`。

由于比较的是整段归一化响应，模型应被要求输出简洁答案。

### 3.7 ChartQA

评测数据为 ChartQA `test`。

**转换器契约（`conversion/vision_chartqa_test`）**

- 按源参考答案文本判定 `metadata.answer_kind`：
  - 去首尾后完整匹配简单数值 `[-+]?(\d+(\.\d*)?|\.\d+)`（支持小数，不支持千分位/科学计数/百分号）→ `numeric`，同时写入 `metadata.numeric_value`；
  - 小写后是 `yes`/`no` → `yes_no`；
  - 其余 → `text`；
- `task_type`：`numeric` 转 `numeric`，`yes_no` 转 `yes_no`，`text` 转 `free_form`；
- `metadata` 还包含 `chartqa_type`（源 `type`，即 human/augmented 来源）；
- `sample_id = chartqa-test-<row_index:04d>`。

**评分节点（`scoring/chartqa_relaxed`，v2）**

- 校验 `dataset=ChartQA`；
- `answer_kind` 取 `metadata.answer_kind`，缺失时按 `task_type` 推断（`numeric→numeric`，其余→`text`）；
- 兼容旧版转换产物：当 `answer_kind == "yes_no"` 但样本仍是 `task_type=free_form` 时，节点在判分前把该样本视为 `yes_no` 样本；
- 当 `answer_kind == "numeric"` 时传相对容差 `0.05`，否则容差为 0，固定使用 `percent_mode="percentage_points"`；
- 调用共享 `score_vision_response`，实际比较方式由样本 `task_type` 决定：
  - `numeric` 样本：共享数值提取（优先 boxed、显式答案标记、首尾行答案句式，最后由最后一个数值 token 兜底），比较 `|pred-ref| <= 0.05 * |ref|`；参考为 0 时要求精确相等；`percent_mode="percentage_points"` 表示百分号仅作单位标记，`62%` 与 `62`、`0.5%` 与 `0.5` 均相等；
  - `yes_no` 样本：走共享 yes/no 分层提取（显式答案标记、行首答案、末尾独立行、结论句式，最后回退到整段唯一 token），比较归一化后的 yes/no 是否一致；
  - `text` 样本：走共享 `free_form` 规则，先按 2.5 分层规则提取最终答案片段，再与参考归一化精确匹配（`metadata.reference_answers` 优先，否则 `answer`）。

**聚合指标与主分数**

- `accuracy = 正确样本数 / 总样本数`（主分数）；
- `accuracy_100 = 100 * accuracy`；
- `numeric_tolerance = "0.05"`；
- `numeric_accuracy`、`text_accuracy`、`yes_no_accuracy` 分别统计 `answer_kind` 为 `numeric`、`text`、`yes_no` 的准确率；
- `source_type_scores` 按 `chartqa_type`、`answer_kind_scores` 按 `answer_kind`（含 `yes_no`）出分项；
- 保留 `invalid_predictions`、`truncated_predictions` 和 `per_sample`（含提取结果与 `reason`）。

### 3.8 CV-Bench 2D / 3D

评测数据分为 CV-Bench 2D（源数据 `ADE20K`、`COCO`，任务 `Count`、`Relation`）和 CV-Bench 3D（源数据 `Omni3D`，任务 `Depth`、`Distance`），全部为选择题。

**转换器契约（`conversion/vision_cvbench_2d` / `vision_cvbench_3d`）**

- 每行 `type` 必须等于当前 dimension；
- `choices` 至少两个非空字符串；源 `answer` 必须形如 `(A)`，解析为选项字母并校验不超出选项数量；
- `sample_id = cvbench-<dimension>-<idx:04d>`，且检查唯一；
- `dataset = CV-Bench-2D` 或 `CV-Bench-3D`；
- `metadata` 含必填的 `dimension`、`task`、`source`，以及源数据集辅助字段。

**评分节点（`scoring/cvbench_accuracy`，v2）**

- 校验 `dimension ∈ {2D, 3D}`；
- 校验每个样本 `dataset == CV-Bench-<dimension>`、`task_type=multiple_choice`、`metadata.dimension` 与路由 dimension 一致、`metadata.source` 和 `metadata.task` 非空；2D 样本进入 3D 路由会直接报错；
- 单样本判分走共享 `multiple_choice` 提取与比较。

**聚合指标与主分数**

- `accuracy = 正确样本数 / 总样本数`（样本加权整体准确率，作为报告字段保留）；
- `source_macro_accuracy = 各 source 准确率的无加权均值`（主分数）。2D 为 ADE20K 与 COCO 两个 source 准确率的均值；3D 只有一个 source Omni3D，等于其准确率；
- `source_scores`、`task_scores` 分别输出 `accuracy/correct/total`；
- 保留 `invalid_predictions`、`truncated_predictions` 和 `per_sample`。

做 benchmark 对比时应使用完整转换 profile：2D 必须同时包含 ADE20K 和 COCO，source 宏平均只对输入中出现的 source 求均值。

## 4. 主分数汇总

| 任务 | CLI task | 数据 profile | metric | 主分数（`report.score`） | 聚合口径 |
| --- | --- | --- | --- | --- | --- |
| MME | `mme` | `test` | `acc` / `acc_plus` | 所选 metric | 单题准确率 / pair 全对比例 |
| MMBench | `mmbench` | `en/dev` | `circular_accuracy` | `circular_accuracy` | 完整组全对比例 |
| MMMU | `mmmu` | `validation` | `accuracy` | `accuracy` | 正确样本比例 |
| MathVista | `mathvista` | `testmini` | `accuracy` | `accuracy` | 正确样本比例 |
| OCRBench | `ocrbench` | `test` | `ocrbench_score` | `score` | 正确样本比例 |
| DocVQA | `docvqa` | `validation` | `anls` | `anls` | 样本 ANLS 均值 |
| ChartQA | `chartqa` | `test` | `relaxed_accuracy` | `accuracy` | 正确样本比例 |
| CV-Bench 2D | `cvbench_2d` | `2D` | `accuracy` | `source_macro_accuracy` | ADE20K/COCO source 准确率宏平均 |
| CV-Bench 3D | `cvbench_3d` | `3D` | `accuracy` | `source_macro_accuracy` | Omni3D source 准确率 |

所有主分数均在 `[0, 1]`；OCRBench 的 `score_100` 和 ChartQA 的 `accuracy_100` 只是额外的百分制字段。

## 5. 报告结构与通用约定

`EvaluationReport` / `report.json` 包含：

- 顶层：`task`、`language`（视觉任务为 `n/a`）、`metric`、`score`（主分数）、`pipeline_id`、`pipeline_trace`；
- `details.primary_score`：主分数对应的 details 字段名；
- `details.scoring_result`：评分节点完整输出，包含主指标、分项统计和逐样本明细；
- `details.input_contract`、`details.input_files`：输入角色与文件契约；
- `details.profile_validation`：`profile_id`、`complete`、期望/实际样本分布和 `issues` 列表，用于区分完整 benchmark profile 与部分子集。

通用约定：

- **对齐严格**：预测和样本 ID 必须双向完全一致，重复 `sample_id`、缺预测、多预测都会报错。
- **截断响应**：`finish_reason` 表示截断的预测强制判定为错误并计入 `truncated_predictions`，理由为 `truncated_response`。
- **Profile 完整性**：每个任务对照固定 benchmark profile 校验样本数、分项分布和必要 metadata（MME pair 数、MMBench group 数、MMMU subject 分布、ChartQA answer_kind 分布、CV-Bench source 分布等），结果写入 `details.profile_validation`；CLI 使用 `--require-complete-profile` 时 profile 不完整会直接失败。
- **版本身份**：视觉任务 pipeline_id 同时包含 conversion 组件和 scoring node 组件及其 manifest 版本，例如 `chartqa.any.relaxed_accuracy.conversion_vision_chartqa_test_v2.chartqa_relaxed_v2`；共享提取层或节点行为变化时必须提升对应节点/转换器版本。
- **无效响应判错**：提取失败（无有效选项/yes-no token/数字）判错；共享层 reason=`invalid_answer`。`invalid_predictions` 只统计 reason 恰好为 `invalid_answer` 的样本，歧义选择题（`ambiguous_choice`）可在逐样本 `reason` 中看到。
- **歧义选择题**：同一提取路径识别出多个不同候选选项判错，即使其中一个正确；被更长选项文本完整包含的子串出现不单独计为候选。
- **多参考**：OCRBench 任一参考经基础归一化/标点空白容错/数学公式空白容错任一层匹配即得分；DocVQA 在全部参考中取最大 ANLS。
- **数值容差**：默认精确相等；ChartQA numeric 使用 5% 相对容差和 `percentage_points` 百分号口径；MathVista float 按 `precision` 使用 `0.5 * 10^(-precision)` 绝对容差，并按题目/单位是否含 percent 在 `percentage_points` 与 `semantic` 之间选择。`semantic` 下 `50%` 等价于 `0.5`、`0.5%` 不等价于 `0.5`；`percentage_points` 下 `62%` 等价于 `62`。
- **开放文本**：free_form 先按 boxed / 显式答案标记 / 末行粗体或末行提取最终答案片段（提取不到时回退整段响应），再与参考答案做归一化精确匹配；MMMU 开放题使用官方 `parse_open_response` / `eval_open` 规则；OCRBench 是分层归一化子串匹配；DocVQA 是归一化编辑距离。所有任务都不是语义判断。
- **确定性**：所有判分在评分节点进程内完成，无 LLM judge、无模型权重依赖。模型推理和数据集获取由调用方负责。

## 6. 运行方式

```bash
# 查看某任务的路由与精确 pipeline_id
sure-eval metric routes <task> --language any --metric <metric> --json

# 生成 pipeline 描述
sure-eval metric describe <task> \
  --pipeline-id <pipeline_id> \
  --output /tmp/pipeline.json

# 运行评分（MMBench 还需 --groups-jsonl；可加 --require-complete-profile 校验完整 profile）
sure-eval metric run --pipeline /tmp/pipeline.json \
  --samples-jsonl converted/<dataset>/samples.jsonl \
  --predictions-jsonl predictions.jsonl \
  [--groups-jsonl converted/mmbench_en_dev/groups.jsonl] \
  --output-dir reports/<task> --validate-env --json
```

具体路由示例见 `docs/tasks/<task>.md`，共享输入输出契约见 `docs/contracts/vision_question_answering.md`。
