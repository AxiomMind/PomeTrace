# A3 任务一交付准备

## 损坏原件排查

只读取协议已标记解码失败的 3 个文件。3 份均能提取原生 176×176 EXIF 缩略图，均未恢复完整主图。2 份可从主图量化表开始定位扫描数据，严格解码在首次警告处停止，分别输出 2,768 和 32 行，原高 3,456 行。另 1 份未定位到预期的主图量化表。局部可能存在静默损坏，全部继续隔离，不补标签或替换原件。沿用现有 2,656 个可读键，本次未重跑全量扫描。

二进制取证用 FFmpeg、Pillow 和 libjpeg。以下为整理后的等价复现入口，原始排查与逐行解码分步完成。私有目录保存摘要、字节偏移及排除依据。

```sh
cc -O2 src/vision/a3_rows.c -ljpeg -o local/a3_rows
python -m src.vision.a3_damage --issues protocol/issues.jsonl --data DATA --output local/new-evidence --rows-helper local/a3_rows
```

## 待授权的真实误差分析

`python -m src.vision.a3_errors --approval GRANT --sha256 PIN --oof OOF --labels LABELS --version VERSION` 只接受独立绑定的 task1_oof_scoring 许可。需 approved、scoring_allowed 为真，synthetic 为假，绑定 method、seed、oof_sha256、labels_sha256 与三个协议文件名对应的摘要。输入为同键的 JSON 数组。仅统计当周截止的留出树原判 pred，人工修订另存。标签需给出 stage、reviewed、scoring_allowed、time_verified、input_max_week、synthetic。缺少分组依据时不推定阴性。未做真实评分，未生成正式答案。

## 历史交付流程演练（纯模拟）

仅用确定性构造的 2,659 条记录检查程序。未读取真实照片、标签、特征或预测。每 11 条注入一次循环错分，其中偶数索引模拟人工纠正。以下数值仅用于回归检查，不代表模型表现或真实交叉验证结果。

使用 Python 3.12 与 openpyxl 3.1.5，在仓库根目录运行

```sh
python -m unittest discover -s tests -p test_a3.py
python -m src.vision.a3
```

本地 local/a3-mock 下的 mock-result1.xlsx 保存修订后的三列静态值，audit.json 保留原判、修订依据、错误键和 3 条模拟损坏项。只用原判对模拟真值计分。按 protocol/folds.json 分组，截止周须与记录周一致。未训练模型，不能据此验证上游特征是否使用未来信息。

|模拟折|例数|Macro-F1|初发召回|阶段 MAE|
|---|---:|---:|---:|---:|
|1|531|0.9096|0.9096|0.1205|
|2|531|0.9096|0.9096|0.1205|
|3|531|0.9077|0.9040|0.1224|
|4|531|0.9077|0.9096|0.1224|
|5|532|0.9098|0.9101|0.1203|

[模拟混淆矩阵](confusion.svg) 行为真值，列为原判，0、1、2 分别表示健康、初发、发病。run.json 给出逐树和分组分母。缺类时该类 F1 和三类宏平均记 null，初发分母为零时召回记 null。

低可见性可能遮住病斑，细小病斑可能漏检，转色可能引起误报。分组可重叠，模拟标志不能证明上述影响。单纯划痕统计误报，混合样本统计漏判为健康的比例。待 A2、B2 实际输出和审定标签可用后再对接，另行核实逐例失败原因。本次不生成正式答案。

## 独立工作簿兼容检查

在具有本地冻结协议的环境执行 `python -m src.vision.a3_sheet_check`。该步骤独立于上面的纯模拟回归。仅读取协议果周键和解码失败清单，覆盖第 1 至 14 周，使用循环模拟阶段，在内存中生成并回读单工作表。核对 2,656 个不重复的可读键，另外 3 项未恢复，保留排除记录。禁止把缩略图或部分解码结果视为已恢复原图。

联调使用 B3 df96138 的 build_workbook 与 crosscheck。按周、果号字符串升序排列后从零编号，每五行设置一个模拟划痕阳性。两表覆盖一致，模拟阳性 532 项，其中 354 项同时为模拟非健康阶段。该检查仅验证表格接口，未生成正式答案、预测或模型指标。回归命令为 `python -m unittest discover -s tests -p "test_a3*.py"`。
