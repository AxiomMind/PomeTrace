# B1 局部补标与独立盲测隔离

原始抽样作为历史快照保留。补报接触后，暂停受影响的整果，候选替补与正式训练许可待核定。尚未为补标图框选局部、打开盲测标签或启动训练。B 持有完整私有清单，仅对授权开发人员私发原版与候选版许可，并通过独立渠道核实各自 SHA-256。不要发送整份目录或把映射表放入标注页面。

## 抽样方法与局限

- 以果实为单位，从 216 颗中排除全部 20 颗试标果、A1 的 40 颗支持及验收果。另将当前四份导出、旧版收件及辅助查看历史中任一周曾接触的整果从抽样池排除。历史文件只用于排除接触，不用其标签。预测目标与附件 1 不得重叠。
- 尚无已知接触记录的候选共 110 颗。种子固定为 17。按原有五折，每折预留 2 颗局部补标（L）、4 颗盲测（T）。每果抽取 1 张，周次在第 1–10 周内固定，各周分别有 1 张 L 和 2 张 T。每折内尽量平分两棵树的名额，再按可用候选从少到多抽样。一棵树已无合适候选，其名额分给同折另一棵树，因此只覆盖 9 棵树。抽样不读病害或划痕标签，不能保证每类均出现。
- 分配时整果所有周次随该果实一起保留。20 颗试标果、40 颗 A1 果、10 颗 L、20 颗 T 和 126 颗开发候选相互隔离。开发候选中可能有提前填写的记录，监督训练前必须另行确认标注来源和裁决有效性。这套附加隔离用于 B1 盲测关联的开发工作，未修改 D1 原协议及其历史分母。
- L 只供后续人工框选与局部补标。裁剪坐标另存，首次作答不预填整果阶段。T 的原图、局部、图块、标注和后续周次均不得用于示例、规范制定、模型训练、调参或任何统计量拟合。仅在规则和模型冻结后由未见过参考者盲判，按对应留出折评分。保留缺类及分母，不用难度或成绩筛换样本。
- 当前历史只能覆盖已有记录。全量标注台仍包含这些果实，不能直接用于分发下一批。各成员须核对未记录的旧缓存、先前人工查看和其他标注来源。发现意外接触即暂停该项盲测，留档并另行冻结版本。

## 复现首次抽样（历史快照）

先在本地按项目 README 生成协议。使用已确认的第 2 版四份收件及对应的 `receipt.sha256`。按 A1 运行提交 `33c7edb` 的 `src.vision.plan.from_protocol(root, seed=17, per_tree=3)` 复建计划，将返回值用 `json.dumps(plan, ensure_ascii=False, sort_keys=True, indent=2)` 以 UTF-8 存为私有 `a1_plan.json`。本轮已核对第 1 折 8 张支持图，未直接收到全部冻结掩膜，正式启用前仍应与 A 端完整计划核对。若另有历史接触导出，应在首次冻结前一并列入 `--history`。

从仓库根目录执行。首次生成去掉 `--check`，输出目录必须尚不存在。复查会从相同输入重算，逐个文件按字节核对，不修改已冻结版本。

```bash
python -m src.defects.holdout --inbox local/b1_inbox_02 --history local/b1_inbox_01/A.json local/b1_inputs/ai1.json local/b1_inputs/ai2.json --a1-plan local/B1_holdout/a1_plan.json --out local/B1_holdout/frozen --check
python -m unittest discover -s src/defects -p "test_holdout.py"
```

`freeze.json` 保存输入及输出摘要，`allocation.json` 保存整果用途。另两份 `local_samples.json`、`blind_samples.json` 分列编号、照片定位、折号、原图摘要和空白框坐标。L 与 T 的编号独立，映射和原图始终私有。

## 补报后的过渡期

过渡期与 A2、B2 使用相同的双版约束。命令行和 Python 接口都只接受原版、候选版各一次，少传、多传、相同摘要或相同果周集合均拒绝。两份 SHA-256 应由 B 从留存原件计算后另行发给 A、D。不要重新抽样后单独使用新表。旧、新预留整果的全部周次都须保留隔离。先按独立记录确认两版许可、A1 计划摘要及当前项目协议，生成两份不同许可的逐果周交集。旧表错折、重复内容、协议外果周、试标、A1 或预测目标混入任一表均中止。首次执行使用一个新目录，之后追加 `--check` 校验两份产物。

```bash
python -m src.defects.holdout \
  --policy local/b1/original.json "$OLD_SHA256" \
  --policy local/b1/candidate.json "$NEW_SHA256" \
  --a1-plan local/a1_plan.json --a1-sha256 "$PLAN_SHA256" \
  --out local/b1/intersection
```

`intersection.json` 记录输入与输出摘要、数量和 `training_allowed=false`。计划重建仅供预检。正式使用前核对 A1 原始冻结文件、补报接触及批准范围。交集与候选版偶然相同也需保留两版校验链。不要把文件自行计算的散列当作独立凭据。

## 交给 A、C、D 的过滤接口

先对照项目协议验证窗口和树折，再应用额外的 B1 白名单。每次加载训练图、选择异常库、构建训练缓存和拟合标准化参数前执行过滤。在给定开发截止周以后的目标置空，不触碰原始窗口。若另划内层调参集，再从许可集合中移除内层留出树。

```python
from src.defects.holdout import training_keys, training_windows

# pin 为上述交集文件经独立核对的摘要。fit 来自 D1 已校验的 split_fold 的训练部分。
allowed = training_keys("local/b1/intersection/train_allowlist.json", pin, held_fold=fold, cutoff=cutoff)
fit = list(training_windows(fit, allowed))
# A/B 提取开发特征时只遍历 allowed 内的键。
# C/D 用过滤后的 fit 拟合标准化参数，拒绝空训练集合。
```

训练白名单在各折、各截止周分别检查，不允许直接复用旧缓存。训练或调参不得把全量 `test_joint` 当开发输入。A1 既有支持掩膜独立按原分割协议管理，预测时仍须按折与截止周过滤。这里提供的接口不自动改写其他分支的数据加载器，成员接入并核对实际使用的键后方可确认隔离已落实。
