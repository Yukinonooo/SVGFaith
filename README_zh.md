# SVGFaith-Score

**一条原始提示词 + 一张 SVG 渲染图 → 0–1 忠实度分数和逐项满足概率。** 不需要参考图，也不用下载评测集。可与已有指标并列使用。美感、源码结构与可编辑性需要单独评估。

[在线试 8 组预计算案例](https://xvision-lab.com/#svgfaith) · [Python 与 JSONL 接口](PACKAGE.md) · [论文](https://arxiv.org/abs/2611.06048) · [English](README.md)

## 快速上手

在 Python 3.10+ 环境中从源码安装，在本仓库根目录也可直接执行 `python -m pip install .`。

```bash
python -m pip install "git+https://github.com/Yukinonooo/SVGFaith.git"
svgfaith --prompt "A red apple on a white table, with no text." --image output.png
```

```python
from svgfaith import SVGFaith

metric = SVGFaith()
prompt = "A navy whale above a gold starfish."
scores = metric.score(prompts=[prompt, prompt], images=["a.png", "b.png"])
details = metric.score(prompt, "a.png", return_details=True)
print(scores, details["questions"])
metric.close()
```

### 批量打分

每行保留原始提示词和已渲染的 PNG/JPEG 路径（相对输入文件解析），无需重新生成。

```json
{"id":"a","prompt":"A navy whale above a gold starfish.","image":"a.png"}
{"id":"b","prompt":"A navy whale above a gold starfish.","image":"b.png"}
```

```bash
svgfaith --input inputs.jsonl --output scored.jsonl
```

按原顺序追加 `score` 和 `questions` 字段。错误会中止本批，不自动丢样或补分，不覆盖已有文件。原单图入口 `python -m svgfaith.infer --prompt "..." --image output.png` 继续可用。

**资源和缓存**　首次推理会下载两套 9B 权重。默认先用 [SVGFaith-Decomposer](https://huggingface.co/Yukinonooo/SVGFaith-Decomposer) 拆解提示词（思考开启），再用 [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) 逐图逐项核验（思考关闭）。两阶段顺序加载，同批相同提示词只拆解一次。每个实例跨调用最多缓存 256 份拆解结果，不缓存图片。显存充足时可以用 `SVGFaith(keep_resident=True)` 让两个模型常驻。

## 关于基准与论文

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero-banner-dark.png">
  <img alt="SVGFaith：面向文本生成 SVG 忠实度指标的双层元评估基准" src="assets/hero-banner.png" width="100%">
</picture>

<p align="center">
  <a href="https://arxiv.org/abs/2611.06048"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/nav-paper-dark.svg"><img alt="arXiv 2611.06048" src="assets/nav-paper.svg" width="19%"></picture></a>
  <a href="https://huggingface.co/datasets/Yukinonooo/SVGFaith"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/nav-dataset-dark.svg"><img alt="Hugging Face 数据集" src="assets/nav-dataset.svg" width="19%"></picture></a>
  <a href="https://huggingface.co/Yukinonooo/SVGFaith-Decomposer"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/nav-model-dark.svg"><img alt="SVGFaith-Decomposer" src="assets/nav-model.svg" width="19%"></picture></a>
  <a href="#快速上手"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/nav-quickstart-dark.svg"><img alt="快速上手" src="assets/nav-quickstart.svg" width="19%"></picture></a>
  <a href="README.md"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/nav-en-dark.svg"><img alt="English" src="assets/nav-en.svg" width="19%"></picture></a>
</p>

<p align="center">
  Guotao Liang<sup>1,2</sup> &nbsp;·&nbsp; Haitao Zhou<sup>2</sup> &nbsp;·&nbsp; Biao Liu<sup>1</sup> &nbsp;·&nbsp; Huanxuan Liao<sup>1</sup> &nbsp;·&nbsp; Lingfeng Qiao<sup>1</sup><br>
  Qian-Wen Zhang<sup>1*</sup> &nbsp;·&nbsp; Qian Yu<sup>2</sup> &nbsp;·&nbsp; Di Yin<sup>1</sup> &nbsp;·&nbsp; Xing Sun<sup>1</sup><br>
  <sub><sup>1</sup>Tencent Youtu Lab &nbsp;·&nbsp; <sup>2</sup>Visual Computing Group, Beijing &nbsp;·&nbsp; <sup>*</sup>通讯作者</sub>
</p>

目前评测 Text-to-SVG 模型时，主流做法是先把生成的 SVG 代码光栅化成位图，再直接套用 CLIPScore、人类偏好奖励模型或视觉语言大模型（LLM-as-a-Judge）打分。但这把“尺子”本身准不准，很少被单独检验过。哪怕在没有任何自然图像背景干扰的干净矢量图上，CLIPScore 也经常把少了鼻子的小丑、颜色贴反的鲸鱼与海星、引脚散架的芯片图标评得比正确画法更高。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/teaser-dark.png">
  <img alt="SVGFaith 示例：对比 SVGFaith-Score 与 CLIPScore 在受控样本和真实模型输出上的判断" src="assets/teaser.png" width="100%">
</picture>

**SVGFaith** 不直接给生成器排座次，而是专门检验评估指标本身能不能选出更忠实于文本描述的那张图（元评估，Meta-Evaluation）。基准由互补的两层组成：

- **SVGFaith-Diagnostic**（1,842 对）：覆盖 8 个组合理解能力维度的受控对比样本，均分为 921 对换图方向（同一提示词配两张渲染图）与 921 对换文方向（同一张渲染图配两条描述）。每对样本只精确改动一处约束，指标一旦判反，就能直接定位具体盲点。
- **SVGFaith-Arena**（1,327 对）：来自 6 个主流 Text-to-SVG 生成模型（OmniSVG1.1-8B、InternSVG-8B、SVGen、GPT-5.4、Gemini-3.1-Pro、Claude-Opus-4.6）的真实生成结果对比，由三位标注员按“是否对题”独立盲评，排除单纯画风与美观度干扰。

除评测基准外，我们同时开源了可解释的单样本打分方法 **SVGFaith-Score**（基于两个 9B 模型）。它先把文本提示词拆解成带前置依赖关系的原子视觉问题图，逐条在渲染图上做二元核验，再对前置物体未画对的下游属性做折扣汇聚。在 Arena 与 Diagnostic 两个方向上，SVGFaith-Score 全面超过全部 9 个常用基线指标（包括 122B 规模的视觉大模型裁判），并在 Arena 上达到与单个人类标注员相当的一致率（**0.880** 对 **0.875**）。

## 核心发现

1. **总榜均分掩盖了严重的局部盲点。** 图文嵌入指标和偏好奖励模型大多能认出“画了什么物体”（物体识别准确率 0.789～0.976），但一遇到组合约束就会跌到随机猜测（0.500）附近甚至更低：CLIP-L/14 在空间关系上只有 0.455，SigLIP-L/16-384 在属性绑定上只有 0.562，HPS v2.1 在否定约束上只有 0.447（提示词明确要求不能出现某物体时，反而更偏好画了该物体的图）。
2. **分数挤压与离散分档会损失大量区分度。** 引入很小的平局容差（$\tau = 0.01$，平局不计分）后，嵌入类与偏好类指标的准确率大幅跳水（例如 PickScore v1 在图像侧 Diagnostic 上从 0.799 跌至 0.313），原因是它们的原始分数挤在极窄的数值区间内。另一边，采用 5 分制打分的 122B 大模型裁判在 Arena 上给 17.9% 的样本对打出了完全相同的整数分。SVGFaith-Score 聚合连续的概率分布，在 $\tau = 0.01$ 下 Arena 平局率仅为 2.8%。
3. **强模型画错时，所有自动指标都更容易被画风误导。** 在包含 Claude-Opus-4.6 输出的 Arena 样本对中，当人类认为 Claude 更符合描述时，122B 裁判的严格准确率达 0.877；但在人类判定 Claude 画错、对手更对题的子集上，122B 裁判的严格准确率骤降至 0.194（SVGFaith-Score 也从 0.952 降至 0.516）。头部生成模型精致的视觉观感仍会干扰现有自动评估器对对题与否的判断。
4. **专门训练的 9B 拆解器可追平 397B 教师模型。** 若将 SVGFaith-Decomposer 换成未经领域微调的原版 Qwen3.5-9B，Arena 准确率会从 0.880 直接掉到 0.073（绝大多数样本耗尽推理预算仍未产出有效问题图）；经过教师蒸馏 SFT、拒绝采样 SFT 与 GRPO 三阶段训练后，9B 拆解器（0.880）即可追平 Qwen3.5-397B-A17B 教师模型（0.876）。

## 主要实验结果

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results-overview-dark.png">
  <img alt="SVGFaith-Arena 与两个 Diagnostic 方向上的成对判断准确率对比" src="assets/results-overview.png" width="100%">
</picture>

下表对应论文表 2 的成对判断准确率（$\tau = 0$ 要求严格大于 $s(A) > s(B)$；$\tau = 0.01$ 要求分差超过 0.01，平局记 0 分）。Diagnostic 两列为 8 个能力维度的等权宏平均。单个人类标注员与最终 Arena 多数票标签的平均一致率为 **0.875**（共 3,981 人次独立投票）。

| 指标类别 | 方法 | Arena (τ=0) | Arena (τ=0.01) | Diag. 图像侧 (τ=0) | Diag. 图像侧 (τ=0.01) | Diag. 文本侧 (τ=0) | Diag. 文本侧 (τ=0.01) |
|---|---|---:|---:|---:|---:|---:|---:|
| 图文嵌入模型 | CLIP-L/14 | 0.769 | 0.699 | 0.660 | 0.470 | 0.658 | 0.328 |
| 图文嵌入模型 | SigLIP-L/16-384 | 0.823 | 0.775 | 0.750 | 0.517 | 0.745 | 0.462 |
| 图文嵌入模型 | Long-CLIP-L/14 | 0.791 | 0.739 | 0.713 | 0.481 | 0.754 | 0.376 |
| 图文嵌入模型 | Qwen3-VL-Embedding-8B | 0.861 | 0.843 | 0.777 | 0.717 | 0.799 | 0.668 |
| 人类偏好奖励模型 | PickScore v1 | 0.833 | 0.605 | 0.799 | 0.313 | 0.737 | 0.149 |
| 人类偏好奖励模型 | HPS v2.1 | 0.841 | 0.769 | 0.808 | 0.540 | 0.703 | 0.368 |
| 人类偏好奖励模型 | ImageReward v1.0 | 0.824 | 0.819 | 0.784 | 0.779 | 0.782 | 0.767 |
| 视觉语言与问答打分 | FlanT5-XXL VQAScore | 0.798 | 0.784 | 0.873 | 0.824 | 0.878 | 0.825 |
| 视觉语言与问答打分 | LLM-as-a-Judge (122B) | 0.754 | 0.754 | 0.902 | 0.902 | 0.857 | 0.857 |
| **本文方法 (9B + 9B)** | **SVGFaith-Score** | **0.898** | **0.880** | **0.965** | **0.941** | **0.966** | **0.953** |

### 八个能力维度上的盲点分布

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/blind-spots-dark.png">
  <img alt="图像侧 SVGFaith-Diagnostic 在八个能力维度上的成对判断准确率矩阵（τ=0）" src="assets/blind-spots.png" width="100%">
</picture>

上图展示图像侧 Diagnostic 在 $\tau = 0$（随机猜测为 0.500）下的分维度准确率。暖红色格子标出了各类常用指标跌至随机水平附近的盲点维度；**SVGFaith-Score** 在图像侧全部 8 个维度上均保持在 0.903 及以上，在图像侧与文本侧合计 16 个子项上全部不低于 0.890。

<details>
<summary><b>展开查看分维度完整数值表（论文表 9、表 10）与关键组件消融（表 3）</b></summary>

#### 图像侧 Diagnostic 分维度准确率（τ = 0 / τ = 0.01）

| 方法 | 否定 (123) | 属性绑定 (121) | 相对大小 (124) | 空间关系 (123) | 物体识别 (123) | 计数 (103) | 部件完整 (101) | 密集长描述 (103) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CLIP-L/14 | 0.846 / 0.683 | 0.628 / 0.355 | 0.508 / 0.379 | 0.455 / 0.195 | 0.789 / 0.756 | 0.612 / 0.291 | 0.693 / 0.505 | 0.748 / 0.592 |
| SigLIP-L/16-384 | 0.780 / 0.675 | 0.562 / 0.157 | 0.597 / 0.347 | 0.626 / 0.195 | 0.976 / 0.951 | 0.893 / 0.621 | 0.782 / 0.574 | 0.786 / 0.612 |
| Long-CLIP-L/14 | 0.772 / 0.610 | 0.669 / 0.223 | 0.468 / 0.282 | 0.577 / 0.228 | 0.911 / 0.878 | 0.641 / 0.408 | 0.812 / 0.683 | 0.854 / 0.534 |
| Qwen3-VL-Embedding-8B | 0.756 / 0.707 | 0.661 / 0.579 | 0.605 / 0.516 | 0.626 / 0.512 | 0.927 / 0.902 | 0.874 / 0.845 | 0.871 / 0.832 | 0.893 / 0.845 |
| PickScore v1 | 0.797 / 0.293 | 0.636 / 0.000 | 0.565 / 0.048 | 0.732 / 0.073 | 0.886 / 0.691 | 0.864 / 0.340 | 0.960 / 0.624 | 0.951 / 0.437 |
| HPS v2.1 | 0.447 / 0.236 | 0.628 / 0.050 | 0.734 / 0.411 | 0.724 / 0.350 | 0.951 / 0.837 | **1.000** / 0.777 | **0.990** / 0.861 | **0.990** / 0.796 |
| ImageReward v1.0 | 0.439 / 0.439 | 0.851 / 0.843 | 0.694 / 0.677 | 0.789 / 0.780 | 0.959 / 0.959 | 0.748 / 0.738 | 0.921 / 0.921 | 0.874 / 0.874 |
| FlanT5-XXL VQAScore | **1.000 / 0.984** | 0.959 / 0.959 | 0.815 / 0.790 | 0.821 / 0.715 | 0.976 / 0.951 | 0.748 / 0.680 | 0.822 / 0.772 | 0.845 / 0.738 |
| LLM-as-a-Judge (122B) | 0.984 / **0.984** | 0.983 / 0.983 | 0.774 / 0.774 | 0.943 / 0.943 | **0.992 / 0.992** | 0.835 / 0.835 | 0.851 / 0.851 | 0.854 / 0.854 |
| **SVGFaith-Score** | 0.927 / 0.870 | **1.000 / 1.000** | **0.903 / 0.903** | **0.967 / 0.951** | **0.992 / 0.992** | 0.981 / **0.942** | **0.990 / 0.970** | 0.961 / **0.903** |

#### 文本侧 Diagnostic 分维度准确率（τ = 0 / τ = 0.01）

| 方法 | 否定 (123) | 属性绑定 (122) | 相对大小 (124) | 空间关系 (122) | 物体识别 (118) | 计数 (100) | 部件完整 (112) | 密集长描述 (100) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CLIP-L/14 | 0.797 / 0.537 | 0.492 / 0.107 | 0.661 / 0.161 | 0.566 / 0.197 | 0.822 / 0.712 | 0.660 / 0.260 | 0.554 / 0.250 | 0.710 / 0.400 |
| SigLIP-L/16-384 | 0.902 / 0.740 | 0.557 / 0.139 | 0.734 / 0.250 | 0.533 / 0.148 | 0.975 / 0.907 | 0.900 / 0.670 | 0.679 / 0.402 | 0.680 / 0.440 |
| Long-CLIP-L/14 | 0.797 / 0.504 | 0.541 / 0.090 | 0.847 / 0.306 | 0.574 / 0.221 | 0.907 / 0.839 | 0.800 / 0.350 | 0.723 / 0.339 | 0.840 / 0.360 |
| Qwen3-VL-Embedding-8B | 0.935 / 0.862 | 0.672 / 0.443 | 0.774 / 0.597 | 0.582 / 0.344 | 0.924 / 0.915 | 0.850 / 0.700 | 0.795 / 0.714 | 0.860 / 0.770 |
| PickScore v1 | 0.878 / 0.179 | 0.516 / 0.008 | 0.645 / 0.016 | 0.500 / 0.025 | 0.932 / 0.475 | **0.950** / 0.280 | 0.768 / 0.098 | 0.710 / 0.110 |
| HPS v2.1 | 0.992 / 0.854 | 0.533 / 0.025 | 0.766 / 0.097 | 0.475 / 0.139 | 0.958 / 0.831 | 0.850 / 0.390 | 0.348 / 0.098 | 0.700 / 0.510 |
| ImageReward v1.0 | 0.967 / 0.943 | 0.934 / 0.934 | 0.911 / 0.887 | 0.590 / 0.574 | **0.983 / 0.983** | 0.820 / 0.810 | 0.571 / 0.554 | 0.480 / 0.450 |
| FlanT5-XXL VQAScore | 0.967 / 0.967 | 0.959 / 0.951 | 0.879 / 0.831 | 0.844 / 0.770 | 0.907 / 0.890 | 0.700 / 0.590 | 0.946 / 0.920 | 0.820 / 0.680 |
| LLM-as-a-Judge (122B) | 0.878 / 0.878 | 0.992 / 0.992 | 0.605 / 0.605 | 0.893 / 0.893 | 0.915 / 0.915 | 0.830 / 0.830 | **0.964 / 0.964** | 0.780 / 0.780 |
| **SVGFaith-Score** | **1.000 / 1.000** | **1.000 / 1.000** | **0.984 / 0.976** | **0.984 / 0.984** | 0.975 / 0.975 | 0.930 / **0.890** | **0.964** / 0.938 | **0.890 / 0.860** |

#### SVGFaith-Arena 组件消融对照（τ = 0.01，论文表 3）

| 问题拆解模型 | VQA 视觉打分模型 | 胜 / 平 / 负 | 准确率 | 相对完整版变化 (95% CI) |
|---|---|---:|---:|---:|
| 不拆解（整句直接提问） | Qwen3.5-9B | 1128 / 69 / 130 | 0.850 | -0.030 [-0.048, -0.012] |
| Qwen3.5-9B（原版未微调） | Qwen3.5-9B | 97 / 1221 / 9 | 0.073 | -0.807 [-0.828, -0.784] |
| Qwen3.5-397B-A17B（教师模型） | Qwen3.5-9B | 1163 / 38 / 126 | 0.876 | -0.004 [-0.012, +0.005] |
| SVGFaith-Decomposer | SVGFaith-Decomposer | 1172 / 30 / 125 | 0.883 | +0.003 [-0.010, +0.016] |
| **SVGFaith-Decomposer** | **Qwen3.5-9B** | **1168 / 37 / 122** | **0.880** | **0.000** |

</details>

## 双层基准设计

受控构造样本与真实模型输出解决的是两个互补的问题：受控样本负责拆清指标在哪个具体维度失灵，真实输出负责检验多种误差同时出现时指标是否依然可靠。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/eight-axes-dark.png">
  <img alt="SVGFaith-Diagnostic 的八个能力维度示意" src="assets/eight-axes.png" width="100%">
</picture>

- **第一层：SVGFaith-Diagnostic**（1,842 对）涵盖否定（246）、属性绑定（243）、相对大小（248）、空间关系（245）、物体识别（241）、计数（203）、部件完整性（213）与密集长描述（203）8 个维度。其中一半固定文本提示词、替换渲染图（921 对图像侧样本），另一半固定渲染图、替换文本描述（921 对文本侧样本）。所有样本经程序化 SVG 源码编辑、难负例检索与成对合成构建，并通过人工逐对复核（1,799 对由三位标注员全票保留，43 对经专家复核增补）。
- **第二层：SVGFaith-Arena**（1,327 对）采样自 3 个专业 SVG 生成模型（OmniSVG1.1-8B、InternSVG-8B、SVGen）与 3 个前沿多模态大模型（GPT-5.4、Gemini-3.1-Pro、Claude-Opus-4.6）。每对样本由三位标注员在隐藏模型身份的前提下独立盲评，明确要求仅按提示词忠实度投票；仅在两张图忠实度打平时，才单独记录结构与美观偏好。

## SVGFaith-Score 方法原理

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/pipeline-dark.png">
  <img alt="SVGFaith-Score 的三步评估流程" src="assets/pipeline.png" width="100%">
</picture>

给定文本提示词 $x$ 和光栅化后的候选图像 $I$，**SVGFaith-Score** 分三步计算连续忠实度得分 $S(x, I) \in [0, 1]$，同时保留每条细粒度要求的诊断分数：

1. **纯文本依赖图拆解**：使用 [SVGFaith-Decomposer](https://huggingface.co/Yukinonooo/SVGFaith-Decomposer)（在 Qwen3.5-9B 上经教师蒸馏 SFT、拒绝采样 SFT 与 GRPO 训练得到）将提示词解析为原子视觉要求的有向无环图。每个节点包含一条标准化是非题、显式极性标记（`present` 或 `absent`，直接覆盖“无文字”等否定约束）及其前置父节点。由于拆解过程只读文本提示词，同一道题生成多份候选 SVG 时只需拆解一次即可缓存复用。
2. **极性对齐的单 Token 视觉问答**：使用原版 [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) 对每条要求在渲染图（统一白底合成并缩放至 448×448）上逐一核验。推理时关闭思考链，并将首个生成 token 约束在 `Yes` 与 `No` 之间（`Yes` 始终代表该要求已满足），直接取对数几率比对应的概率 $q_i = P(\text{Yes}) / (P(\text{Yes}) + P(\text{No}))$ 作为连续满足度得分。
3. **唯一祖先门控汇聚（Unique-Ancestor Gating）**：若前置主体没有画出来，依赖它的局部属性不应拿满分（例如“没画猫，条纹尾巴不计全分”）。对节点 $i$ 的去重祖先集合 $\text{Anc}(i)$，按 $\alpha = 0.5$ 进行软门控折扣并求均值：

$$g_i = q_i \prod_{j \in \text{Anc}(i)} \bigl((1 - \alpha) + \alpha \, q_j\bigr), \qquad S(x, I) = \frac{1}{N} \sum_{i=1}^{N} g_i$$

按去重祖先集合而非路径连乘，可避免菱形依赖图对同一前置条件重复扣分；同时对比原始得分 $q_i$ 与门控后得分 $g_i$，即可一眼区分“当前属性自身画错”与“受前置物体缺失连带扣分”。

## 复核已发布分数

在源码仓库执行以下命令。这里只统计已发布的分数，不会运行模型。

```bash
git clone https://github.com/Yukinonooo/SVGFaith.git
cd SVGFaith
```

```bash
# 默认平局容差（tau = 0.01）
python -m svgfaith.evaluate scores/arena.jsonl scores/diagnostic_image.jsonl scores/diagnostic_text.jsonl

# 严格大小比较（tau = 0）
python -m svgfaith.evaluate --tau 0 scores/arena.jsonl scores/diagnostic_image.jsonl scores/diagnostic_text.jsonl

# 运行单元测试（覆盖图解析修复、唯一祖先门控与 VQA 提示词校验）
python -m unittest discover -s tests -v
```

$\tau = 0.01$ 下的终端输出与论文表 2 完全一致：

```text
SVGFaith-Arena image: n=1327 win/tie/loss=1168/37/122 micro=0.880181
SVGFaith-Diagnostic image: n=921 win/tie/loss=867/33/21 micro=0.941368
  equal-axis accuracy=0.941399
SVGFaith-Diagnostic text: n=921 win/tie/loss=881/14/26 micro=0.956569
  equal-axis accuracy=0.952686
```

## 下载完整基准数据集

完整评测基准（含渲染 PNG、SVG 源码、元数据与人工标注结果）托管在 Hugging Face 数据集 [Yukinonooo/SVGFaith](https://huggingface.co/datasets/Yukinonooo/SVGFaith)：

```bash
hf download Yukinonooo/SVGFaith --repo-type dataset --local-dir svgfaith-data
```

- `diagnostic/manifest.jsonl`：索引全部 1,842 对受控对比样本（涵盖 8 个能力维度与图像/文本两个方向）。
- `arena/pairs.jsonl` 与 `arena/images/`：包含全部 1,327 对真实模型输出对比（更忠实的候选已统一对齐至槽位 `A`，并附带忠实度打平时的外观辅助偏好记录）。

## 仓库目录结构

```text
SVGFaith/
├── PACKAGE.md
├── svgfaith/
│   ├── infer.py        SVGFaith-Score 端到端推理入口（Decomposer 拆解 + Qwen3.5-9B 视觉核验）
│   ├── aggregate.py    唯一祖先软门控汇聚（alpha = 0.5）
│   ├── salvage.py      问题依赖图容错解析与父节点编号重映射
│   ├── evaluate.py     成对判断准确率与八维度等权宏平均评测脚本
│   └── prompts/        冻结版拆解器 System Prompt、JSON Schema、单样本示例与 VQA 模板
├── scores/             论文发布的全部样本对 SVGFaith-Score 预测结果
├── tests/              门控计算、平局阈值、图解析修复与提示词一致性单元测试
└── assets/             论文配图与基准可视化图表（支持 GitHub 亮/暗双模式自适应）
```

## 引用

如果 SVGFaith 基准或 SVGFaith-Score 对你的研究有帮助，欢迎引用：

```bibtex
@misc{liang2026svgfaith,
  title         = {SVGFaith: A Two-Layer Meta-Evaluation of Faithfulness Metrics for Text-to-SVG Generation},
  author        = {Liang, Guotao and Zhou, Haitao and Liu, Biao and Liao, Huanxuan and Qiao, Lingfeng and Zhang, Qian-Wen and Yu, Qian and Yin, Di and Sun, Xing},
  year          = {2026},
  eprint        = {2611.06048},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2611.06048}
}
```

## 开源许可

本仓库代码采用 [Apache License 2.0](LICENSE) 开源；SVGFaith 基准数据集及发布的预测分数文件采用 [CC BY 4.0](DATA_LICENSE) 许可协议。
