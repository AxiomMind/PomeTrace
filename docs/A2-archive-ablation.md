# A2 第 10 周缓存规划与 B3 消融接口

## 仅作规划

在 A2 项目根目录运行 `python -m src.vision.a2_archive_plan --policy ORIGINAL ORIGINAL_SHA256 --policy CANDIDATE CANDIDATE_SHA256`。替换为两份组内文件及另发摘要，输出仅留组内。仅读取既有协议、双版白名单、A1 冻结清单和图片索引，不使用标签、原图或特征。计划不授予提取权限，不探测或预订磁盘。

采用首折提取基线 dd0dee1 估算配置摘要。实际代码版本、权重、折、截止周、许可或支持集变化时停止并重新核对。每折须独立批准，使用独立工作目录。只允许同一配置在原工作目录通过 a2_fold.cache_rows 续跑。核对 state.json、原图摘要、帧元数据和 NPZ 摘要；同名不一致时停止。首次输出 candidates.json，状态为 review。修订另开版本，归档时禁止覆盖。

| 折 | 帧数 | 支持图引用 | 预计 NPZ（GiB） |
|---|---:|---:|---:|
| 2 | 909 | 3730 | 8.94 |
| 3 | 922 | 4374 | 9.07 |
| 4 | 915 | 5151 | 9.00 |
| 5 | 829 | 4078 | 8.15 |

按每份约 10,558,020 字节，四折合计 35.15 GiB。同盘单份留存和最大折暂存另加余量，至少新增可用 48 GiB。分盘逐折需工作盘 22 GiB、归档盘 39 GiB；此估计仅在逐折签收且获准回收工作副本时成立。额外修订、其他截止周、残差和独立重训缓存另计。D 确认物理挂载点、配额及布局后再绑定路径。逐折复制后由 D 全量复算 SHA-256 并独立读取，由 B 验证范围，A 核对视图、掩膜和支持时间。另行批准后才生成发布清单。D2 的 a2 或 legacy 布局待确认，D3 必须另建 fold_0 / joint_npz，禁止复用本计划目录。

## 合成接口联调

`src.vision.a2_ablation.AblationHead` 复用 A2-4。仅作接口演练，线性残差投影尚未定为正式方案。输入 patches [N,K,1024]、布尔 valid [N,K]、xy [N,K,4]，坐标列依次为视图、格点、原图 x、原图 y。启用残差时另传非负 residual [N,K,1] 和同序 residual_xy，不允许错位。

| variant | residual | scratch_supervision | scratch 输出 |
|---|---|---|---|
| full | true | true | 0 或 1 |
| no_residual | false | true | 0 或 1 |
| no_scratch | true | false | null |

关闭残差必须省略两个残差参数。关闭划痕时不创建划痕头，不传划痕标签及阈值，辅助损失、scratch_logits 和 scratch 均为空。开启时缺标 -1 跳过，显式传入已固定阈值。forward 返回 logits、prob、attention、scratch_logits。fields 返回 stage 和 scratch，调用端按原顺序附加 fruit_id、week、fold。消融组需保持相同果周、划分、基础配置和种子。不得把 null 填为 0。未执行真实消融或指标比较。

本地有 CPU PyTorch 时运行 `python -m unittest discover -s tests -p "test_a2*.py"`。
