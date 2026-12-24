# 任务一导出准备

当前仅用临时生成数据验证，不生成比赛正式答案。导出器不运行预测或评分，也不从核对版标签推导答案。

正式签发方须先核实 A2、B2 版本、全部预测输入及修订记录的时间边界、人工终审和交付用途。单独保存决策 JSON 数组及批准文件。批准文件需有 schema=a3-delivery-v1、purpose=task1_delivery、approved=true、synthetic=false，并以 labels_template.jsonl、issues.jsonl、decisions_sha256、a2_sha256、b2_sha256 记录对应 SHA-256。独立发送批准文件摘要。程序核对批准件、协议、决策及 A2、B2 两份上游原始文件，并按果周键校验。

决策行要求 week、fruit_id、auto、review、scratch、input_max_week、approved、synthetic。阶段取 0、1、2，未修订时 review 为空值，人工修订须保留非空 reason。scratch 为 0 或 1，不自动改写病害阶段。input_max_week 为该判断所用资料最晚周，不能晚于对应图像周。私人保留自动结果与修订链，禁止提交逐样本数据。

仅在正式交付获批后调用 `python -B -m src.vision.a3_delivery --approval APPROVAL --sha256 PIN --decisions DECISIONS --a2 STAGE_JSON --b2 SCRATCH_JSON`。输出 final/result1.xlsx，按周与果号排列，三列为周数、果实编号、果实阶段。已有文件拒绝覆盖。当前协议为 2,656 个可读键，另保留 3 个解码失败项。若后续恢复图片，先与 B 重新核准范围并更新协议检查。向 B 私交表格摘要供任务四交叉核验。

模拟测试使用 `python -B -m unittest discover -s tests -p "test_a3*.py"`，生成的工作簿只在临时目录中存在。

### 上游文件与终审决定核对

A2 和 B2 分别交付以 week、fruit_id 为键的 JSON 数组，摘要按文件原字节计算。两边逐行要求 status=ready、synthetic=false、delivery_allowed=true、time_verified=true，input_max_week 不晚于该行周次。A2 的 pred 为 0、1 或 2，B2 的 scratch 为 0 或 1。两份文件的键必须各自覆盖完整的可读范围。单折 OOF、历史 review 和暂扣清单不能代替交付版。

程序逐行检查 auto 与 pred、scratch 与划痕原判是否相符。人工修订另存 review 和 reason，决策记录的 input_max_week 须覆盖两侧来源。输出回执包含三个输入文件摘要、许可摘要、修订数和工作簿摘要。工作簿仅在本地生成。
