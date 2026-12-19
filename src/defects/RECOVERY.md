# B1 改派与待复核补件

先按[回收流程](README.md)取得 `status.json`、`reassign.jsonl` 和 `unresolved.jsonl`。B 私下核对实际提交人，原工作包、原提交和首次记录均保留。若无人可改派或讨论后仍未明确，保留未决项，不能代填。

## 补件格式

在回收目录外另存 UTF-8 JSON。顶层只含 `schema`（固定为 `b1-resolutions-v1`）、`batch`（同本次分发）和 `rows`（非空数组）。每张图最多一条，每条必须包括以下字段。

|字段|填写规则|
|---|---|
|`id`|改派或未决清单中的原任务编号。只能处理已收到正式提交的任务。|
|`submission_sha256`|从首次 `status.json` 的 `receipts` 取原复核员对应的 `sha256`，保证引用的是同一份原始交卷。|
|`kind`|待讨论填 `discussion`，整图改派填 `reassigned`。|
|`participants`|真实参与人的成员代号数组。小组讨论至少两位不同成员，改派只填一位新复核员。|
|`decision`|对象，含 `reason`（可见依据）、`at`（裁决时间）以及这张图所有未决字段。只能填明确值，阶段 `stage` 为健康期、初发期或发病期，划痕 `scratch` 为有或无。|

**待讨论**只补 `unresolved.jsonl` 的 `fields` 所列字段。若仅划痕待定，`decision` 只能有 `scratch`、`reason` 和 `at`。不得带上已经明确的阶段。以上即为全部字段。

**改派**须排除原判两人、已见参考者和申请改派者。先私发无答案原图，收取并锁定新复核员首判，再展示参考并记录裁决。除表内字段，另填 `seen`（新复核员本人确认未见参考后填布尔值 false）、`first`（包含 `stage`、`scratch`、`reason`、`at`，首判允许待复核）、`revealed_at`（展开参考时间）。`decision` 必须同时写明阶段和划痕。所有时间使用 UTC 毫秒格式 `YYYY-MM-DDTHH:mm:ss.sssZ`，按原交卷导出、改派首判、展示参考、裁决的顺序记录。

## 再次验收

每次使用新的输出目录。可以逐张补齐，每次传入同一批已确认的全部补件记录，旧版补件单独留档。

```bash
python -m src.defects.adjudicate local/B1_final/tasks/manifest.json local/B1_final/merged/pilot.jsonl local/B1_final/回收 --resolutions local/B1_final/resolutions.json --out local/B1_final/记录/补件01
```

核对 `status.json` 中的 `supplemented` 和 `resolutions_sha256`。若尚有缺交、未决或改派，仍不生成 `final.json`。所有字段明确后，补件原文保存在对应行的 `resolution`，原交卷及改派理由保存在 `review`。这些裁决不计入首次独立一致性，文件默认未授权训练。补件和输出仅限组内使用。

## 收齐后的核对

每轮另存 review_metrics.json，只汇总尚未加补件的原交卷。改派请求不作投票。changes 分别记录初判到裁决的阶段变更、划痕变更、两项均变和去重并集，包括变为待复核的记录。revised_from_agreement 只统计首轮该字段两人有相同明确值、后续裁决给出另一明确值的情况。数字占位数仅在剥离已知 AI 前缀后计数，未标 AI 的记录也不能据此证明独立。

原件通过格式校验仍可有依据缺口，按[统一规范](LABELING.md)另行补记。新增讨论裁决、改派首判与裁决都须描述可见位置及征象。仅来源前缀、不可见字符、数字、标点或标签组合会被拒绝。原交卷只读，依据不足另行补记。review_metrics.json 的 previous_scratch_disagreement_subset 按 A 判有且另一人判无的原始果周键汇总，覆盖两种角色，分列裁决结果、未定和缺件。未决数取 status.json，不能按依据问题数推算。即使已导出汇总，来源、证据、数据隔离和训练授权仍需组内核实。
