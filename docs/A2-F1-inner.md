# A2 首折 H38 内层执行入口

`python -B -m src.vision.a2_inner` 限 F1、W10、内层树 9 和 review 输出。第 7、3 树留出，查询最晚 W09。315 帧 inner_train、90 帧 inner_val 只表示内层角色。全部重新分割和编码，不从外层缓存、旧掩膜或其他折读取结果。未开放训练、建库、推理、调参、评分和正式发布。

## 签发前

在干净的执行提交上准备私有参数，B 的 F1.prepared.json 与 F1.inputs.json 放在同一目录。两份白名单、核对件和执行许可分别提供独立 SHA-256。在仓库根目录执行。下列示例使用 Bash 数组。

```bash
common=(--prepared "$SPEC" "$SPEC_PIN"
        --policy "$ORIGINAL" "$ORIGINAL_PIN"
        --policy "$CANDIDATE" "$CANDIDATE_PIN")
python -B -m src.vision.a2_inner "${common[@]}" --export "$NEW_PRIVATE_DIR"
```

导出仅使用元数据。job.json、dependencies.json、config.json、request.json 均为 UTF-8 紧凑序列化，按键排序，无 BOM 和尾换行。原始文件 SHA-256 即程序内摘要。按实际提交、输入、冻结顺序、依赖摘要和执行参数确定输出位置。不得改核对件以放行。组内用 B 的核对脚本加 `--job` 复算，正式签发格式须与 B 核准并另发摘要。当前入口识别 `check_grant` 中的独立许可契约，拒绝旧外层许可和扩大用途的字段。

## 仅在独立签发且 D 确认时段、配额后

每个输出目录仅一个写入进程。先预检实际剩余配额、同盘空间、GPU 独占状态和数据挂载。首跑最低剩余空间 8,317,304,832 字节，按每帧 12 MiB 和额外 3 GiB 预留。机时截止为 D 确认的 Unix 秒。需配合外部时限和持久日志，程序在逐帧边界检查时段。GPU 进程成功退出后，CPU 进程再全量回读。

```bash
common+=(--approval "$GRANT" "$GRANT_PIN")
python -B -m src.vision.a2_inner "${common[@]}" --execute --data "$DATA" --deps "$DEPS" \
    --slot-end "$END_UNIX" --quota-bytes "$AVAILABLE_BYTES"
CUDA_VISIBLE_DEVICES=-1 python -B -m src.vision.a2_inner "${common[@]}" --readback
```

- 每次执行重验许可、配置、来源及权重，加载支持图前移除内层验证树。核对实际传入模型的异果支持顺序和时间边界。101 个单支持帧单独标记。现场软硬件版本写入 environment.json。
- 批次与许可摘要绑定。逐帧先提交 qc 下的原始分割、主果掩膜、元数据及 NPZ，随后将 NPZ 移到顶层。断点续跑校验旧帧摘要，不使用未完成的临时目录。不得在同一目录并发启动。
- CPU 重算掩膜、五视图坐标及覆盖率，逐帧核对特征摘要、配置、角色和无效块清零。全量通过后生成 candidates.json、checks.json、FEATURES.sha256、support.json、summary.json。内层角色不映射为外层 train，也不生成 ready 索引。提交给接收方的材料只在组内流转。
