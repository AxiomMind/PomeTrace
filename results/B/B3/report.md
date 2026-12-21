# B3 · 划痕干扰评估与任务四交付预检

**33 项合成测试通过。** 已核对指标计算、五折三种子的配对条件和交付格式。工作簿在内存和隔离临时目录中回读，测试结束自动清理。真实消融实验尚未运行，未生成正式答题表。

## 对照与指标

同一批核准的折外果周分别运行去残差、去划痕监督和完整视觉模块。程序要求各组预测与参考集合完全匹配，逐果核对留出树，按留出折及全体样本计数。每个种子单独运行，跨种子不拼接重复果周。评估前还要核对模型版本、相同划分、上游审定范围及阈值来源。预测阈值由训练折内部选定，评估程序不选阈值。

- 划痕精确率为 TP / (TP + FP)，召回率为 TP / (TP + FN)，F1 为 2TP / (2TP + FP + FN)。零分母输出 null。去划痕监督组默认没有可比的划痕输出，该组仍报告病害指标。
- 单纯划痕误报率以健康且有划痕的果周为分母，统计阶段误报为初发或发病的次数。
- 混合样本以既有病害又有划痕的果周为分母，分别报告病害漏检、划痕漏检及任一项漏检。同一张图两个标签都遗漏时，联合漏检只计一次。
- 初发期召回以初发期为分母，只有预测为初发期才计入分子。各折保留分子分母，总体按样本汇总。三种子五折配对检查要求 45 个组合逐一有预测，空数组即使摘要匹配也不能当作完成一折。单树或某类无样本时仍保留空值。
- 按种子分别汇总全部评分样本、各折和各树的阶段 MAE 与三类宏 F1。若某一阶段没有真实样本，该类 F1 和宏 F1 均记为 null。每个视图的 `full_minus` 为完整组减去对照组，含上述全部指标。MAE、误报和漏检下降代表改善，精确率、召回率和 F1 上升代表改善。任何一端缺值时差值也留空。分子和分母见同视图下各组的 `metrics`。空树保留样本量 0，比例不填 0。

## 可复现的格式检查

```bash
python -m unittest discover -s src/defects -p "test_*.py"
python tools/check.py
python tools/test_seed.py
```

计数用例含五个虚构果周，每折一个。单纯划痕样本被误判为有病的次数为 1/1。两份混合样本分别漏检一项，病害、划痕各漏检 1/2，联合漏检为 2/2。精确率与召回均为 2/3。上述值只用于断言计算逻辑。另测试缺预测头、无阳性预测、重复键、无效真值、错折、漏行、混合病例保留、用途和摘要校验及禁止覆盖。真实五折、三种子和消融差异均待正式输入。

其中 21 项预检测试覆盖三种子配对、训练树越界、阈值来源、配置变更、预测与运行记录错配、协议读取、文件摘要变更及两张工作簿交叉核对。新增用例复现整折预测为空、正式导出误读 A3 模拟表、交付复核误收模拟表三类问题。测试用例自行生成数据，无需组内文件。

另与 A3 `6a75374` 在内存联调。将可读键按周次、果号字符串升序排列，使用 A3 的 `mock_bytes` 生成循环阶段，从索引 0 起每 5 行模拟一个划痕阳性。B3 将输入行逆序交给 `build_workbook`，再调用 `crosscheck` 逐键复查。2,656 个键对齐，模拟阳性 532 项，其中单纯划痕 178 项、混合 354 项。3 个损坏项未恢复。上述数量只用于核对接口。

生成正式表和复核两份成表时，工作表名含“模拟”“禁止交付”“mock”或“synthetic”会被拒绝，英文忽略大小写。模拟表仍可在内存中演练。此检查防止带标记的演示表误用，真实来源与独立摘要仍需另核。

## 仅供私有工作区的接口

入口为 `python -m src.defects.b3 --input "$FILE" --sha256 "$PIN"`。正式使用前先在同一工作树生成协议。输入为单个已审定 JSON，配独立固定的原始字节 SHA-256。公共字段为 `schema="b3-v1"`、`approved=true`、`synthetic=false`、`protocol_sha256`（当前 labels_template.jsonl 字节摘要）及下列用途。程序只核对这些声明和字节，人员身份、来源、实际训练隔离和使用授权由小组另核。

|用途|字段与范围|
|---|---|
|evaluation|truth 与 predictions。后者含 no_residual、no_scratch、full 三个数组。folds_sha256 绑定本轮 folds.json。共同字段为 fruit_id、week、fold、stage、scratch。阶段取整数 0 至 2，划痕取整数 0 或 1，no_scratch 组显式传 null。真值另需 reviewed、evaluation_allowed 均为 true。只接受授权评估子集。|
|delivery|rows 覆盖全部当前可读协议键，含 fruit_id、week、scratch。result1_sha256 绑定 A 的正式任务一表。另传 `--deliver --result1 "$RESULT1"` 才能首次写入本地 final/result4.xlsx。|

任务四只写周数、果实编号两列，保留全部划痕阳性。与 A 的阶段表交叉核对时，有病斑的阳性也保留。按 2,656 个可读果周核对冻结范围。若双方已核实修复的损坏图，须显式提供 recovered 果周数组并用 issues_sha256 绑定 issues.jsonl。恢复项限于解码失败清单，并要求两份结果覆盖完全相同的扩展范围。未授权、模拟、摘要错误、非完整覆盖或已存在的输出均不能交付。

## 三种子配对及交付复核

以下命令只读。使用独立渠道核准的清单摘要。输入、逐树统计和工作簿只在组内保留。

```bash
python -m src.defects.b3_preflight status
python -m src.defects.b3_preflight evaluation "$DIR/paired.json" "$PAIRED_PIN"
python -m src.defects.b3_preflight delivery "$DIR/delivery.json" "$DELIVERY_PIN" "$RESULT1" "$RESULT4"
```

1. `status` 从当前仓库的 protocol 目录读取模板、划分和异常清单。本次只查协议，216 颗果实的 2,656 个可读果周分布为 659、496、462、469、570，另有 3 个解码异常。正式评估范围另行授权。
2. `evaluation` 要求同目录的 `evaluation-17.json`、`evaluation-29.json`、`evaluation-43.json` 分别符合上述 evaluation 格式并额外声明整数 seed。三份文件的评分键、真值和分折须相同。清单 `paired.json` 要求 `schema="b3-paired-v1"`、`purpose="evaluation"`、`approved=true`、`synthetic=false`。其中 inputs_sha256 按字符串种子绑定三份文件的字节摘要，truth_sha256 绑定审定真值，runs 记录五折 × 三种子 × 三组的 45 个唯一组合。
3. 每条 runs 记录包含 seed、fold、variant、residual、scratch_supervision、training_trees、last_fit_week 和 threshold_source。训练树必须排除留出折，最晚拟合周为第 10 周，阈值来源须为 inner_train。同折的训练树、截止周、training_keys_sha256、a2_sha256、common_config_sha256 应一致。去残差组的 b2_sha256 为 null，另外两组在同折同种子使用相同残差。去划痕监督组关闭 scratch_supervision，其余两组开启。
4. truth_sha256 和逐条运行的 predictions_sha256 按 `rows_sha` 计算。前者覆盖全部评分真值，后者仅含本组本种子本折预测。按果实编号及周次的字符串顺序排序，每行取 `[fruit_id, week, fold, stage, scratch]`，整表序列化为无多余空格、无尾换行的 UTF-8 JSON 数组再计算 SHA-256。
5. `delivery` 使用已核准的 delivery 输入和两份成表，回读并核对阶段、阳性集合、恢复项和混合症状。生成与复核均读取实际存储的所有行列，每份表须只有一张可见工作表。回读返回的 `by_stage` 按 A 的三个阶段列出划痕阳性和阴性数。三行合计应等于完整交付范围，初发、发病两行阳性之和应等于混合病例数。这些计数供 A、B 核对输出，不能用于估计误报和漏检。该步骤不会改写工作簿。正式交付仍需 A 提供任务一表，由 A、B 共同核对混合病例。
