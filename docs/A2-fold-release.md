# A2 整折交接接口

本轮仅在临时目录以合成键、模拟审批和生成的 NPZ 测试。没有发布任何真实版本。20 帧联调仍走 a2_release，合成角色演示仍走 a2_sources。以下为独立的第 1–5 折 W10 正式接口，不能用于 fold_0。

## 标签适配

B 单独提供训练用途版本和独立文件 SHA-256。prepare 接受的 b1-final-v1 文件须有 source=final_adjudication、purpose=supervised_training、version=train-后缀、role=train、整数 fold/cutoff、scope_sha256、原冻结件 source_sha256、training_allowed=true、scoring_allowed=false。外部签发方先核对原冻结件与允许的键和字段。独立传递的训练版原始字节摘要绑定整份文件，含来源摘要、范围和 rows。程序只核对该训练版摘要和范围，不读核对版原件，不证明签发人身份。

每行保留 fruit_id、week、stage、实际 source、review_status、joint_fields 和显式 role=train、training_allowed=true。单人主标为 single_primary / unflagged_primary / 空列表。原判一致为 original_agreement / original_agreement / 空列表。最终共同核定为 final_adjudication / retained、revised 或 resolved_pending / 非空字段列表，字段限 stage、scratch，禁止重复。只共同核对划痕不等于共同核对阶段。未知来源、缺行许可、评估果混入、摘要变更和 verification_only 均拒收。无训练标签的帧保留 -1，留出历史不得携带评分真值。监督、独立评估历史、正式评分分别授权。此次未读取任何真实标签。

## 逐角色发布

只有在组内逐折、逐角色确认用途、版本和磁盘位置后，才可从独立渠道取得授权文件与 SHA-256。以下为参数模板，不提供授权生成工具。输出父目录须预先存在，目标 fold_N 必须不存在。只有开发授权时省略整个 --eval 参数，不能用此方式启动要求完整留出集的回测。需要两种角色时另建新版本。

```sh
python -B -m src.vision.a2_fold_release --fold N --version release-V --out local/releases/release-V/fold_N \
  --policy ORIGINAL ORIGINAL_SHA --policy CANDIDATE CANDIDATE_SHA \
  --train TRAIN_DIR TRAIN_GRANT TRAIN_GRANT_SHA \
  --eval EVAL_DIR EVAL_GRANT EVAL_GRANT_SHA
```

- 每个输入目录含原始 candidates.json、对应 NPZ 与单独的 quality.json。若旧目录只读，可在独立输入副本准备质检附件，核对候选索引字节一致。只接受同一版本配置、权重和双版交集的 review。训练侧完整覆盖开发键，不要求截止周一定有图。留出侧需独立批准，双版交集只限定上界，限第 8–10 周，五折计划分别 84、48、48、48、78 帧。不能复制开发授权作为留出授权。
- 每份授权 a2-fold-grant-v1 绑定 fold、cutoff、release、role、scope_sha256、source_sha256（候选索引）、quality_sha256、config_sha256、weights_sha256。approved、publication_allowed 为真，synthetic、scoring_allowed 为假。开发用途 supervised_training 明确开启 training_allowed，关闭 evaluation_allowed。留出用途 evaluation_history 相反且必须关闭 normal_bank_allowed。开发侧 normal_bank_allowed 单独确认，只有文件级及行级均为真才标记入库候选。仅有建库许可时此入口拒绝发布，需另与 B 对齐。各自 rows 完整列出 fruit_id、week、布尔 include 和 normal_bank_allowed。入选行另需 evidence_sha256。禁止用提取或核对回执代替发布授权。
- 质检附件 a2-quality-v1 含 fold、cutoff、role、source_sha256 和 rows。逐行果周、sha256、passed，未通过须给出 reason（bad_mask、bad_patches、missing_evidence 或 not_authorized）。入选须有 mask_passed、patches_passed、time_verified 三项为真，并提供 mask_sha256 和 evidence。修订项另附 revision_chain_sha256，必须与修订依据摘要一致。沿用 [逐帧证据规则](A2-role-sources.md)，证据摘要用 config_digest，支持列表保留原顺序。签发方必须先核原始证据，缺少历史依据不可自行补签。
- 对照 tests/test_a2_fold_release.py 的临时输入结构。候选文件、质检或独立摘要有冲突整次停止；已明确排除的项目保留原因和计数。若留出只剩部分历史，拒绝不完整窗口。入选帧另核 NPZ 元数据、五视图、坐标、有效块、无效块置零与落盘摘要。读取后按白名单字段构造新行，不转发标签。新目录以临时目录改名方式提交，每版本仅一个发布者，不覆盖旧版。标准输出为 index.json 原始字节摘要，另行私发。B、D 仍须独立回读签收。
- 真实入口仅组装已有候选，不执行提取或训练。开发侧和留出侧的授权、质量证据及必要的同配置候选仍待提供。D3 独立源与训练许可不在本入口范围。
