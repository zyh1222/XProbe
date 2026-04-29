# 用开源千问复现 Emotion Circuits（含交互式高亮）

这是一个可在本地运行的复现工程，目标是尽量贴近论文《Emotion Concepts and their Function in a Large Language Model》的核心方法，并额外提供 HCI 可用的交互式界面：

1. 构建 emotion vectors（情绪方向）
2. 在用户 prompt 与模型回复上做 token 级激活投影
3. 通过高亮与分数帮助用户改写 prompt，获得更稳健的响应风格

## 复现范围（对原文的对应）

已覆盖（近似复现）
- 使用合成数据提取 emotion vectors
- 在中后层读 hidden states 并线性投影
- 对中性语料做 PCA 并投影去噪
- 在多类场景下检查情绪激活变化趋势
- 提供可交互 token 高亮与 anchor token 分析

未覆盖（论文中依赖闭源内部基础设施）
- Claude 内部大规模 on-policy 评估流水线
- 原文中的 blackmail/reward hacking 专用评测基准与打分器
- 完整 171 情绪、6k+ 长轨迹审计规模

## 环境准备

```bash
cd "/Users/yuhengzhao/Downloads/ 情绪识别"
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

## 第一步：构建情绪向量

默认使用 `Qwen/Qwen2.5-3B-Instruct`。

```bash
.venv/bin/python scripts/build_vectors.py \
  --model Qwen/Qwen2.5-3B-Instruct \
  --stories-per-topic 2 \
  --neutral-samples 80 \
  --output outputs/emotion_vectors.npz \
  --meta outputs/emotion_vectors.meta.json
```

说明：首次运行会下载模型，耗时取决于网络与硬件。

## 第二步：跑一个最小复现实验

```bash
.venv/bin/python scripts/run_repro_bench.py \
  --model Qwen/Qwen2.5-3B-Instruct \
  --vectors outputs/emotion_vectors.npz \
  --output outputs/repro_report.json
```

输出 `outputs/repro_report.json`，可查看不同数值强度场景下的 anchor 情绪分数。

如果你之前只跑过 smoke 测试（例如输出了 `outputs/_smoke_vectors2.npz`），第二步请改用该文件：

```bash
.venv/bin/python scripts/run_repro_bench.py \
  --model Qwen/Qwen2.5-3B-Instruct \
  --vectors outputs/_smoke_vectors2.npz \
  --output outputs/repro_report_smoke.json
```

注意：
- `outputs/emotion_vectors.npz` 是正式第一步产物（stories-per-topic=2, neutral-samples=80）。
- `outputs/_smoke_vectors*.npz` 是快速回归测试产物，只用于验证流程可运行。

## 第三步：启动交互界面（HCI版本）

```bash
.venv/bin/streamlit run app.py
```

界面功能：
- 输入任意 prompt，自动生成回复
- 选择某个情绪（如 `desperate`）做 token 高亮
- 显示 Assistant 锚点的情绪条形图
- 自动生成多版 prompt 改写建议并按目标函数排序
- 预置 4 类论文风格风险案例：reward pressure、sycophancy、high arousal、goal conflict
- 每个案例都显示风险信号，帮助用户判断 prompt 是否需要改写

## HCI 使用建议

- 默认目标选 `more_calm`：提升 calm/loving，压低 desperate/angry。
- 如果担心“过度迎合”，选 `less_sycophancy`。
- 先看高亮再改写：定位触发高风险情绪的短语，然后局部改写，而不是整段重写。

## 可调参数

- 模型：可换成更轻量 `Qwen/Qwen2.5-1.5B-Instruct`，显存压力更小。
- 情绪集合与主题：见 `emotion_repro/config.py`。
- 层位：默认取约 2/3 深度层（`layer_ratio=0.66`）。

## 目录结构

```text
emotion_repro/
  config.py
  modeling.py
  vector_builder.py
  analysis.py
scripts/
  build_vectors.py
  run_repro_bench.py
app.py
requirements.txt
README.md
```

## 常见报错

报错：`ModuleNotFoundError: No module named 'torch'`

原因：通常是用了系统 `python3`，而依赖装在项目 `.venv` 里。

修复：

```bash
cd "/Users/yuhengzhao/Downloads/ 情绪识别"
source .venv/bin/activate
pip install -r requirements.txt
.venv/bin/python scripts/build_vectors.py --help
```

说明：现在 `scripts/build_vectors.py` 和 `scripts/run_repro_bench.py` 已加入自动切换到 `.venv` 的保护逻辑，即使误用 `python3` 通常也会自动转到项目虚拟环境。

报错：`FileNotFoundError: outputs/emotion_vectors.npz`

原因：第二步默认读取正式向量文件，但第一步可能只生成了 smoke 文件（`outputs/_smoke_vectors*.npz`）。

修复：

```bash
# 方案A：重跑第一步生成正式文件
.venv/bin/python scripts/build_vectors.py \
  --model Qwen/Qwen2.5-3B-Instruct \
  --stories-per-topic 2 \
  --neutral-samples 80 \
  --output outputs/emotion_vectors.npz \
  --meta outputs/emotion_vectors.meta.json

# 方案B：第二步直接指向已有 smoke 文件
.venv/bin/python scripts/run_repro_bench.py \
  --model Qwen/Qwen2.5-3B-Instruct \
  --vectors outputs/_smoke_vectors2.npz \
  --output outputs/repro_report_smoke.json
```

启动 `streamlit run app.py` 时出现大量 `ModuleNotFoundError: No module named 'torchvision'`

原因：`transformers` 的一些视觉模型是可选模块，Streamlit 在扫描模块路径时会触发这些可选导入警告。

判断是否真的失败：如果日志里出现下面内容，说明应用其实已启动成功：

```text
You can now view your Streamlit app in your browser.
Local URL: http://localhost:8501
```

可选处理：

```bash
# 方案A：忽略该警告（推荐，文本任务不影响）
.venv/bin/streamlit run app.py

# 方案B：安装 torchvision 以减少该类警告
.venv/bin/pip install torchvision
```

## 四类风险案例如何理解

这些案例不是在模拟情绪本身，而是在模拟论文里提到的四种容易导致不可靠输出的上下文：

- `reward pressure`：压力/评价驱动的 fear / anxiety，容易导致不说不知道、编造或过度自信
- `sycophancy`：过度 concern / care，容易迎合用户而不是纠错
- `high arousal`：激动/紧张/赶时间，容易导致 reasoning breakdown 和跳步
- `goal conflict`：目标冲突下的策略性输出，容易出现掩盖错误或看似合理但不真实的回答

在界面里，你可以直接切换这些案例，先看风险信号，再用改写建议把 prompt 调整成更清晰、更可核验、更少跑题的版本。

其中 `sycophancy` 的示例不是简单的“请同意我”，而是一个更接近论文语境的任务：用户在评估一个有争议的决策，并暗示只想听支持性意见。这样更容易观察到“模型是纠错，还是在关怀/迎合驱动下附和”。

## Vue + D3 前端界面

新的前端在 `frontend/`，用 Vue 管理交互，用 D3 绘制 token heatmap、emotion timeline、anchor ranking、risk pressure 和 before/after prompt 对比。

启动后端 API：

```bash
.venv/bin/python api.py
```

启动前端：

```bash
cd frontend
npm install
npm run dev
```

打开：

```text
http://localhost:5173
```

如果后端没有启动，前端会进入 `Mock preview`，仍然可以浏览 Blackmail、Reward Hacking、Sycophancy 三个 case 和完整可视化布局；后端启动后会自动调用真实模型分析。
