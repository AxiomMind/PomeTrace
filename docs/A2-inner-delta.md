# 首折 H38 内层掩膜增量

本入口只针对 W10 的 405 个原始键。39 张按确认 PNG 编码，366 张只列为复用候选。预检、人工快速确认和原版许可均不能启动任务。输出始终为 review，ready 为 0。严格时序和质量验收另行记录。

## 离线准备

使用干净提交，保留首折原始执行提交的 Git 对象供代码比对。参数 PREPARED 是 B 的 prepared JSON，PIN 是独立收到的该文件摘要。相邻目录需有 B 的 actions 和 ack 文件。META 内放原版 candidates.json、job.json、config.json、dependencies.json、environment.json 和首次作业的 F1.inputs.json。RECEIPT 是 B 工具产生的原始服务器核验 JSON，REVIEW 是 49 张原始导出 ZIP。私有文件和导出目录放在 Git 之外。

```sh
python -B -m src.vision.a2_inner_delta \
  --prepared "$PREPARED" "$PIN" --source-meta "$META" \
  --receipt "$RECEIPT" --review "$REVIEW" --export "$NEW_REQUEST_DIR"
```

向 B、D 提供完整提交号和五个原始 JSON 的独立 SHA-256。reuse_verification.json 逐帧对照索引、原图标识、掩膜、原特征摘要、角色、支持图次序和时间。来源为已核验服务器回执、绑定索引与软件版本记录。它没有确认未来的运行环境，不能直接作为执行许可。发现差异停止，单列给 B、D，不扩充 39 张的集合。

## 执行约束

执行需 B 对本次 request.json 的专用许可和独立摘要，并由 D 安排本批机时。许可字段契约见 check_grant。请求文件保持原样。正式签发格式若有差异须与 B 对齐后重新核对，不能手改许可。

执行时沿用上述四个输入参数，将导出选项替换成 --execute 和 --approval FILE SHA256，另传 --workspace、--slot-end 和 --quota-bytes。工作区内应保留原 local 目录结构，执行代码可用独立检出。时段截止采用 Unix 秒，额度为实时剩余额度，最多接受 30 分钟窗口。首次预检最低空间为 3 GiB 加每帧 12 MiB。调用方须用独立后台日志和外部超时保护。程序在写入前校验所有查询和支持来源、权重、依赖、运行环境及原文件。断点重启绑定相同请求和许可，过期需重新协调。

GPU 进程退出后，禁用 CUDA，以 --readback 替代 --execute 对独立新目录逐份 CPU 回读，复算坐标和覆盖率。全量通过后才写 candidates.json。原始 NPZ 与掩膜始终留在原目录。

## 读取约定

索引版本为 A-H38-inner-mixed-review-v1。顶层 config_sha256 对应增量作业。读取时先核对来源版本和每帧 origin，再按条目 config_sha256 校验 NPZ。original_bytes 必须与原 NPZ 逐字节一致，携带原版配置摘要。confirmed_mask_encoding 使用本次配置摘要。禁止将混合索引直接交给仅支持单配置的读取器。human_reviewed 仅指有页面确认记录，不表示通过独立验收。
