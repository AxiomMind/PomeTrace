# B1 首轮双人判读与复核

先读[标注与复核规范](LABELING.md)和[盲测隔离方案](HOLDOUT.md)。第 2 版收件有 280 张双人照片，176 张需复核。当前一致率描述所收版本，仅凭“复标”分工不能认定为独立人工。

## 收件与分派

在仓库根目录操作。按项目 README 生成本地协议与索引。核对每位提交人的整份导出和 SHA-256。每个版本单独建目录，旧件只作留档。下列 `receipt.sha256` 由管理员在核实原件身份后保存在私有目录，不能为通过检查重新生成。

```bash
(cd local/b1_inbox_02 && shasum -a 256 -c receipt.sha256)
python tools/merge.py local/b1_inbox_02/{A,B,C,D}.json --out local/B1_final/merged
python src/defects/pilot.py local/B1_final/merged/pilot.jsonl
python -m src.defects.review local/B1_final/merged/pilot.jsonl --exclude local/B1_final/extra_seen.json --out local/B1_final/tasks
python -m src.defects.figures local/B1_final/merged/b1/summary.json --out results/B/B1
```

- `sources.json` 保存原件摘要与文件级信息。首轮只读 `pilot.jsonl`。主复标原行不改，来源另存于 `provenance`。按协议逐键核对，禁止把 AI 合并或裁决记录作为首次判读。未明示独立者不纳入严格子集。文件级和逐行的 source、source_type、kind、record_type 同时核对。冲突、明确否定独立性或看过参考的记录不得进入严格子集。查看历史使用完整协议的原始键，异常键、重复字段或未知任务会阻止分派。
- `b1/summary.json` 分列全体描述性统计与 `independent` 严格子集。先排除本项缺标，再排除待复核，计算矩阵对角线占比和未加权 Cohen’s κ。矩阵行为主标、列为复标。无有效对时两指标均为 NA，期望一致率为 1 时 κ 为 NA。JSON 中 NA 写为 null。
- `--exclude` 接受额外已知查看历史的私有 JSON 数组，每项含 member、fruit_id、week。若没有额外历史可省略。程序结合四份文件的查看历史及原始分工做容量匹配，优先均分。无合格人时停止。任务按种子 17 打乱，ID、原图摘要、名单及顺序绑定批次。不要在回收期间更换输入或批次。
- 只将 `B1-A.zip` 等各自的包单独私发。解压后从 `index.html` 进入，保留 photos 文件夹。主清单、来源、参考历史只由 B 保管。参考值的 Base64 编码只防误见，工作台会要求未见参考的本人确认。不要分发给盲测人员。

## 回收、验证与汇总

每份任务固定浏览器、路径和单窗口，离开前备份进度。使用支持 Web Locks 及本地存储的 Chrome 或 Edge。锁定和展开均需先成功保存。写入失败或窗口冲突时，停止判读，关闭其他窗口并核对最近备份。不同设备或文件副本之间无法互锁，曾误见参考须登记并改派。旧版页面请原样存档，不能凭现有时间戳排除旧版存储丢失。

可选离线回归测试使用 Playwright 的 Chromium，或通过 B1_BROWSER 指定本机 Chrome 可执行文件。运行 `python src/defects/check_review_browser.py`，仅生成临时模拟任务。

每人处理完后导出正式提交，B 私下确认后将每人一份提交 JSON 放进回收目录，不要混入进度备份。所有输出目录必须未被使用。

```bash
mkdir -p local/B1_final/回收
python -m src.defects.adjudicate local/B1_final/tasks/manifest.json local/B1_final/merged/pilot.jsonl local/B1_final/回收 --out local/B1_final/记录/首次
python tools/check.py
python tools/test_seed.py
python -m unittest discover -s src/defects -p "test_*.py"
```

查看 `status.json` 的回传、改派和未决数。空目录也可检查进度。改派和待讨论分别记录在 `reassign.jsonl`、`unresolved.jsonl`。仅所有真实回传及必要的改派、裁决齐备后，程序才会另写 `final.json`。该文件保留原始来源、第三人初判和裁决，另有 104 张双同照片按原始双同归档，不充当额外裁决。改派与讨论未决项按[补件说明](RECOVERY.md)在原提交之外另存真实补充记录。全部收件、个人包与逐图结果严禁提交。

## 初步实验设计

已核对 A 的第 1 折支持掩膜。待收到冻结的 DINOv3 图块后，沿用 [项目协议](../../docs/PLAN.md) 和 [现有残差函数](../forecast/research_head.py)。参考 [SubspaceAD](https://clendering.github.io/SubspaceAD/) 的正常图块 PCA 方法，在每折训练树中筛选已复核的健康、无划痕果皮，按果实均衡取样。排除目标果、留出树和截止周之后的图块。先在训练折验证样本数与秩，再拟合。投影残差表示偏离正常外观的程度，反光与划痕也会产生高分。

向 A、D 交接与图块位置和有效掩码对齐的残差 `[B,3,K,1]`，划痕监督为 `[B,3]`，不可判为 −1。固定树折和种子，比较仅分期、增加划痕监督、再加残差三种设置。逐折报告单纯划痕中误报病害的比例、混合样本中漏报病害的比例、初发召回和划痕 F1，并列分母。尚无真实实验结果。

## B 的三方判读合并

在原始人工记录之外生成一份 AI 辅助版本。按果实编号和周次配对，校验主标或复标身份。阶段和浅层划痕分别处理。两份 AI 在某项取值相同且与人工不同，就只替换该项，其余沿用人工。双方同选“待复核”也算相同，输出仍需回看。没有人工记录的照片不进入结果。缺值、重复、分工错误或任一 AI 漏掉人工已标的照片时停止。

两份 AI 原件须显式声明预测来源，使用各自的 ai_id 或可区分的原始来源。派生共识、相同来源和同一范围内判断与备注全部相同的文件暂停合并，须核对身份和生成记录。程序无法证明判读者真正独立。将三份原始导出分别保存在本地，按人工、AI 1、AI 2 的顺序运行。每次指定新的输出目录。

```bash
python -m src.defects.consensus local/b1_inputs/human.json local/b1_inputs/ai1.json local/b1_inputs/ai2.json --out local/b1_consensus
python -m unittest -v src.defects.test_consensus
```

输出目录中的 `B.json` 兼容标注台，保留人工原备注。`audit.json` 保留三方原始判断、合并结果与变更字段。`summary.json` 只含汇总计数。前两份文件只用于组内核对。未经合并的人工导出仍需核对独立性声明和参考记录，才能进入严格独立子集。
