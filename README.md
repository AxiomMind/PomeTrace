# PomeTrace · 榴迹

**融合果皮细粒度视觉特征与气象时序的石榴病害分期及四周预测**

追踪同一颗果实，区分浅层机械划痕与可见病斑，在第 10 周预测第 11–14 周的阶段。研究对象是照片上可辨认的阶段。任何具体病原诊断都超出本项目的标签范围。

[协作与派单](docs/GITHUB.md) · [12 项任务](issues/README.md) · [研究方案与实验协议](docs/PLAN.md) · [结果上传格式](results/README.md) · [查看 GitHub Issues](https://github.com/AxiomMind/PomeTrace/issues)

## 第一轮从这里开始

| 负责人 | 今天先做 | 给下一位什么 | 最终负责 |
|---|---|---|---|
| A · 视觉分期 | [A1 果皮定位](issues/A1.md) | 果皮掩膜、视觉特征、分期概率 | result1.xlsx |
| B · 划痕识别 | [B1 双人判读](issues/B1.md) | 复核规范、异常分数、划痕证据 | result4.xlsx |
| C · 气象统计 | [C1 时间混杂诊断](issues/C1.md) | 带缺测标记的气象特征、效应区间 | task2.md 与图表 |
| D · 联合预测 | [D1 验证划分](issues/D1.md) | 统一评分、四跨度概率与复跑说明 | result3.xlsx |

同一人负责同一颗果实的整个序列。每人主标 54 颗共 664 张可读照片，另做 70 张独立复标。第一批只做 70 张试标和 70 张独立复标，核对分歧后再完成余下 594 张。试标图包含后期周次，只用于制定标注准则和复核，预测开发不接收未来标签。

## 技术选择

1. 冻结 DINOv3 ViT-L/16。用 INSID3 做示例引导的果皮分割，提取全果和局部图块特征。
2. 以健康果皮子空间的重建残差辅助定位异常。两个注意力分支分别判别病害阶段和划痕，保留混合样本。
3. 用分层有序回归区分随周次变化的趋势和同周气象差异，使用周次对照检验天气的增量价值。
4. 最近三周的视觉和气象经门控融合，四个跨度查询通过交叉注意力一次预测未来四周的阶段概率。

## 数据与启动

本项目公开区只提交方法、代码、配置与脱敏汇总。每位成员在自己的机器生成索引、标注页和个人名单。把数据放在仓库的同级目录，保持下列层次。不要将图片或服务器权重复制进 Git 仓库。

```text
同一父目录/
├── data/
│   ├── 附件1/
│   ├── 附件2/
│   └── 附件3/
└── PomeTrace/
    ├── tools/标注台.html
    ├── protocol/
    ├── src/
    └── results/
```

在仓库目录执行。建议 Python 3.11 或 3.12。前两条不需要第三方库。

```bash
python tools/check.py
python tools/seed_issues.py
python -m pip install -r requirements.txt
python tools/prepare.py
python tools/make_protocol.py
python tools/check.py
python src/weather/week_probe.py
```

数据准备脚本初次运行会新建 local，核读全部图片和气象工作表，需要一些时间。已有 local 时复查可用 --out local/check_v2。周次诊断默认使用首次生成的 local/attachment1_index.jsonl。

标注时直接在浏览器打开 tools/标注台.html，按 A–D 选择成员。请按周顺序标注，每批结束导出 JSON。通过小组内部渠道把完整导出交给 B，禁止提交到公开仓库。B 拿到四份导出后运行下列命令，路径按实际文件调整。个人清单位于本地 docs/assignments。

```bash
python tools/merge.py A.json B.json C.json D.json --out local/review_01
```

## 目前完成到哪里

数据索引已核查，仓库含标注和复核工具、气象周次实验、五折划分、联合预测头原型与 GitHub 任务工作流。用独立安装好 PyTorch 的环境执行 `python src/forecast/research_head.py`，仅验证张量和梯度。视觉模型权重、训练代码、真实标签审定和三个最终结果表尚待各任务完成。启动版没有预填模型成绩。
