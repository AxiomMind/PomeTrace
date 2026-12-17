# 团队协作与任务领取

**公开仓库 [AxiomMind/PomeTrace](https://github.com/AxiomMind/PomeTrace)**　·　[任务列表](https://github.com/AxiomMind/PomeTrace/issues)　·　[发起 PR](https://github.com/AxiomMind/PomeTrace/compare)

## 1. 组长分配成员

在仓库 Settings 中邀请成员加入。待他们接受邀请后，在 Issues 中按 A1–A3、B1–B3、C1–C3、D1–D3 分配 Assignees。成员尚未指定账号时，标题中的字母是分工代号。建议用 Projects 的待办、进行中、待复核、完成四列跟踪进度。

本仓库仅公开项目框架、代码与脱敏汇总。请勿上传数据集、标注文件、逐样本记录、原图、模型权重、最终答案、服务器地址或密钥。原始数据通过课程指定渠道获取，标注和最终答题文件仅在小组内部传递。

## 2. 创建和补齐任务

仓库首次创建 main 分支时运行专用工作流，尝试创建 12 张任务卡。后续普通提交不创建任务。手动补建步骤如下。

1. 进入 Actions，选 **PomeTrace · 创建四人任务**，点击 **Run workflow**，使用默认 main 分支。输入 A–D 对应的 GitHub 用户名，不带 @。首次不勾选创建，运行后看日志预览。
2. 确认分工后，再次填入成员并勾选创建。留空的成员对应任务会保持待分配。工作流用 GitHub 自带令牌，权限只有读内容和写 Issues，无需把个人 Token 放进仓库。
3. 工作流按任务编号和正文标记识别已存在的任务，包括已关闭任务。重跑只补缺项，不会改派、重开或修改已有任务。已有卡片需要改负责人时，直接编辑 Assignees。
4. 若组织不允许 Actions 写 Issues，可打开 [任务看板](../issues/README.md)，把卡片标题和正文逐项复制到 GitHub Issues。保留标题前的编号，方便后续防重。

常规 push 和 PR 只检查项目规范与汇总报告。Issue 编号由 GitHub 分配，A1 等为项目内的固定编号。

## 3. 组员提交成果

首次克隆用 `git clone https://github.com/AxiomMind/PomeTrace.git`，进入 PomeTrace，按仓库首页准备本地环境。先完成各自第一轮，再按卡片注明的依赖进入下一轮。每张任务卡对应一个分支和一个 PR。以下用 A1 举例，组员在克隆的仓库中执行。

```bash
git switch main
git pull --ff-only
git switch -c work/a1-vision
# 完成代码、报告和实验记录后
python tools/check.py
git add src/vision results/A/A1
git commit -m "A1: evaluate fruit masks on held-out images"
git push -u origin work/a1-vision
```

在 GitHub 发起 Pull Request 到 main。正文填 Closes #实际编号，例如 Closes #8。按任务卡指定的互审人检查代码、样本范围和证据。对照实验没有提高也可以交，禁止只挑效果最好的一次运行。

## 4. 交付前

仓库的 [结果规范](../results/README.md) 包含上传例子。D 负责执行 `python tools/check.py --final`。如工作流报权限错误，检查仓库 Issues 和组织策略。不要在聊天或任务卡里粘贴访问令牌。

参考 [GitHub 本地代码首次推送](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github) 和 [手动运行工作流](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/manually-run-a-workflow)。
