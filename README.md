<div align="center">

<h2><b>Kronos Service：A 股微调权重 · 生产级预测服务 · 自定义数据微调</b></h2>
<p><b>Kronos Service — An Enhanced Fork of <a href="https://github.com/shiyu-coder/Kronos">Kronos</a> (AAAI 2026): A-Share Fine-tuned Weights, Production Forecasting Service & CSV Fine-tuning Pipeline</b></p>

</div>

<div align="center">

<a href="https://github.com/wpstart8082/kronos-service/stargazers">
<img src="https://img.shields.io/github/stars/wpstart8082/kronos-service?color=lightblue" alt="GitHub Stars">
</a>
<a href="https://github.com/wpstart8082/kronos-service/network/members">
<img src="https://img.shields.io/github/forks/wpstart8082/kronos-service?color=yellow" alt="GitHub Forks">
</a>
<a href="https://github.com/wpstart8082/kronos-service/graphs/commit-activity">
<img src="https://img.shields.io/github/last-commit/wpstart8082/kronos-service?color=blue" alt="Last Commit">
</a>
<a href="https://github.com/shiyu-coder/Kronos">
<img src="https://img.shields.io/badge/Forked_from-shiyu--coder%2FKronos-orange" alt="Forked from shiyu-coder/Kronos">
</a>
<a href="https://huggingface.co/NeoQuasar">
<img src="https://img.shields.io/badge/🤗-Hugging_Face-yellow" alt="Hugging Face">
</a>
<a href="./LICENSE">
<img src="https://img.shields.io/github/license/wpstart8082/kronos-service?color=green" alt="License">
</a>

</div>

<p align="center">

<img src="./figures/logo.png" width="100">

</p>

> **本仓库是 [Kronos](https://github.com/shiyu-coder/Kronos)（首个开源金融市场 K 线基础模型，AAAI 2026）的增强分支。**
> 在完整保留上游能力的基础上，本分支提供**开箱即用的 A 股全市场微调权重**、**生产级预测服务（REST API + 管理后台 + Docker 部署）**与**自定义 CSV 数据微调流水线**，让 Kronos 从"论文模型"变成可以直接部署使用的 A 股预测工具。
>
> **EN:** This fork ships ready-to-use A-share fine-tuned Kronos weights (via Git LFS), a production-grade forecasting service (REST API + admin dashboard + Docker GPU deployment), and a CSV-based fine-tuning pipeline — turning Kronos from a research model into a deployable A-share forecasting tool.

## 🌟 本分支亮点（Why This Fork）

| 特性 | 说明 | 入口 |
|---|---|---|
| 🏋️ **Kronos-AS-v1：A 股全市场微调权重** | 基于 Kronos-base 在 **5,761 只 A 股全市场日 K**（2015-01 → 2026-11，后复权，约 764 万训练窗口）上微调；`safetensors` 权重随仓库以 Git LFS 分发，clone 即用、无需训练 | [`models/Kronos-AS-v1`](models/Kronos-AS-v1) |
| 🌐 **生产级预测服务** | FastAPI REST 服务 + Vue3 管理后台（密钥签发 / 参数热调 / 监控自检）+ Docker GPU 一键部署；股票 / 指数**双模型自动路由**，回测最优参数自动预设，零参数即可调用 | [`kronos_service/`](kronos_service/README.md) |
| 📈 **回测验证的参数配方** | 14 个 A 股指数 + 191 只分层抽样股票、近 3,000 组参数网格回测，给出指数 / 股票两域最优调用参数（已内置为服务默认值） | [`finetune/docs/双模型参数回测报告.md`](finetune/docs/双模型参数回测报告.md) |
| 📄 **自定义 CSV 微调流水线** | 不依赖 Qlib，任意 OHLCV CSV 即可顺序微调 Tokenizer + Predictor，支持 DDP 多卡训练 | [`finetune_csv/`](finetune_csv/README_CN.md) |
| 🧰 **更多示例与工具** | akshare 数据抓取、批量预测、GUI、策略回测等示例脚本 | [`examples/`](examples) |

### 📊 微调效果（真实回测验证）

2025-07 → 2026-11 全市场 Top50 组合回测（含交易成本），同一 `max` 信号下：

| 模型 | 含成本年化超额 |
|---|---|
| Kronos-base（原版零样本） | **-14.18%** |
| **Kronos-AS-v1（本分支微调）** | **+4.82%** |

四个信号方向全部同向改善；tokenizer val loss 0.0096 → 0.0078，predictor best val loss **3.15**（随机基线 ≈ 13.9）。按推荐参数调用时，指数轮动场景含成本年化超额可达 **+15.0%（IR 1.08，最大回撤 -17.5%）**。完整训练记录与参数网格报告见 [`finetune/docs/A股微调训练计划.md`](finetune/docs/A股微调训练计划.md) 与 [`finetune/docs/双模型参数回测报告.md`](finetune/docs/双模型参数回测报告.md)。

## 🚀 快速开始（三种用法）

### 方式一：Docker 一键启动预测服务（推荐）

适合：想要一个开箱即用、可直接调用的 K 线预测 API。

```bash
git clone https://github.com/wpstart8082/kronos-service.git
cd Kronos
git lfs pull                     # 拉取 A 股微调权重（约 400MB）
cd kronos_service
cp .env.example .env             # 编辑 .env：设置管理员密码
docker compose up -d --build
```

> 宿主机要求：NVIDIA GPU + 驱动（Windows 下为 Docker Desktop WSL2 后端），镜像自带 CUDA 运行时，无需安装 CUDA Toolkit。纯 CPU 环境也可运行（推理变慢）。

启动后访问：

- 管理后台（签发 API Key、系统配置、监控自检）：<http://localhost:8000/admin>
- OpenAPI 交互文档（可直接试调）：<http://localhost:8000/api/docs>

调用示例（**推荐零参数用法**：只传 `symbol` + `data`，`pred_len` / `lookback` / `temperature` 等参数自动按标的类型填充回测最优值）：

```python
import requests

resp = requests.post(
    "http://localhost:8000/v1/predict",
    headers={"X-API-Key": "kron-xxxx"},   # 在管理后台签发
    json={
        # 股票代码 → 自动路由 kronos-as-base；指数（如 sh000300）→ 自动路由 kronos-base
        "symbol": "300308",
        "data": [
            {"timestamp": "2026-11-10", "open": 100.1, "high": 102.3, "low": 99.5,
             "close": 101.8, "volume": 123456, "amount": 12345678.0},
            # ... 更多历史 K 线（2~6000 行）
        ],
    },
)
print(resp.json())
```

> ⚠️ **复权约定**：`kronos-as-base` 的训练数据为**后复权**日线——输入股票 K 线须为后复权，输出同样位于后复权空间，请取**相对涨跌幅**使用。

### 方式二：Python 直接加载本地微调权重

适合：已有自己的数据管道，只需要微调后的模型做离线推理。

```python
from model import Kronos, KronosTokenizer, KronosPredictor

# 加载本仓库自带的 A 股微调权重（Git LFS）
tokenizer = KronosTokenizer.from_pretrained("models/Kronos-Tokenizer-AS-v1")
model = Kronos.from_pretrained("models/Kronos-AS-v1")

predictor = KronosPredictor(model, tokenizer, max_context=512)
# 之后与上游用法完全一致，见下方「📈 Making Forecasts」
```

也可以随时换回 Hugging Face 原版零样本权重（`NeoQuasar/Kronos-base` 等），接口完全一致。

### 方式三：用你自己的 CSV 数据微调

适合：想在自己的品种 / 周期上定制模型。无需 Qlib，准备含 `timestamps / open / high / low / close / volume / amount` 列的 CSV 即可：

```bash
cd finetune_csv
python train_sequential.py --config configs/config_ali09988_candle-5min.yaml
```

详细配置说明见 [`finetune_csv/README_CN.md`](finetune_csv/README_CN.md)；基于 Qlib 的 A 股全市场微调流程（即本分支 AS 权重的训练方法，可复现）见 [`finetune/docs/A股微调训练计划.md`](finetune/docs/A股微调训练计划.md)。

## 📚 仓库结构导览

| 目录 | 内容 |
|---|---|
| [`model/`](model) | Kronos 模型与 Tokenizer 定义（与上游一致） |
| [`models/`](models) | 本地模型权重：A 股微调版 + HF 原版（Git LFS 分发） |
| [`kronos_service/`](kronos_service/README.md) | 预测服务：REST API、管理后台、Docker 部署 |
| [`finetune/`](finetune) | Qlib 版微调流水线（A 股 / 指数，含完整训练文档） |
| [`finetune_csv/`](finetune_csv/README_CN.md) | 自定义 CSV 微调流水线 |
| [`examples/`](examples) | 预测 / 回测 / 数据抓取示例脚本 |
| [`webui/`](webui/README.md) | 上游自带的简易 Web UI |

## 🤝 与原项目的关系

本仓库 fork 自 [shiyu-coder/Kronos](https://github.com/shiyu-coder/Kronos)（论文 [arXiv:2508.02739](https://arxiv.org/abs/2508.02739)，已被 AAAI 2026 接收）。上游的模型、代码与文档是本分支的基础，全部保留于下文；本分支的全部扩展（AS 微调权重、预测服务、CSV 微调流水线、参数回测配方）均建立在其上。**如果本分支对你有帮助，欢迎 Star，也请务必给 [上游项目](https://github.com/shiyu-coder/Kronos) 点个 Star。**

---
---

# 📖 上游项目文档（Original Kronos README）

<div align="center">
  <h2><b>Kronos: A Foundation Model for the Language of Financial Markets </b></h2>
</div>

<div align="center">

<a href="https://huggingface.co/NeoQuasar"> 
<img src="https://img.shields.io/badge/🤗-Hugging_Face-yellow" alt="Hugging Face"> 
</a> 
<a href="https://shiyu-coder.github.io/Kronos-demo/"> <img src="https://img.shields.io/badge/🚀-Live_Demo-brightgreen" alt="Live Demo"> </a>
<a href="https://github.com/shiyu-coder/Kronos/graphs/commit-activity"> 
<img src="https://img.shields.io/github/last-commit/shiyu-coder/Kronos?color=blue" alt="Last Commit"> 
</a> 
<a href="https://github.com/shiyu-coder/Kronos/stargazers"> 
<img src="https://img.shields.io/github/stars/shiyu-coder/Kronos?color=lightblue" alt="GitHub Stars"> 
</a> 
<a href="https://github.com/shiyu-coder/Kronos/network/members"> 
<img src="https://img.shields.io/github/forks/shiyu-coder/Kronos?color=yellow" alt="GitHub Forks"> 
</a> 
<a href="./LICENSE"> 
<img src="https://img.shields.io/github/license/shiyu-coder/Kronos?color=green" alt="License"> 
</a>

</div>

<div align="center">
  <!-- Keep these links. Translations will automatically update with the README. -->
  <a href="https://zdoc.app/de/shiyu-coder/Kronos">Deutsch</a> | 
  <a href="https://zdoc.app/es/shiyu-coder/Kronos">Español</a> | 
  <a href="https://zdoc.app/fr/shiyu-coder/Kronos">Français</a> | 
  <a href="https://zdoc.app/ja/shiyu-coder/Kronos">日本語</a> | 
  <a href="https://zdoc.app/ko/shiyu-coder/Kronos">한국어</a> | 
  <a href="https://zdoc.app/pt/shiyu-coder/Kronos">Português</a> | 
  <a href="https://zdoc.app/ru/shiyu-coder/Kronos">Русский</a> | 
  <a href="https://zdoc.app/zh/shiyu-coder/Kronos">中文</a>
</div>

> Kronos is the **first open-source foundation model** for financial candlesticks (K-lines), 
> trained on data from over **45 global exchanges**.

## 📰 News
*   🚩 **[2025.11.10]** Kronos has been accpeted by AAAI 2026.
*   🚩 **[2025.08.17]** We have released the scripts for fine-tuning! Check them out to adapt Kronos to your own tasks.
*   🚩 **[2025.08.02]** Our paper is now available on [arXiv](https://arxiv.org/abs/2508.02739)!

## 📜 Introduction

**Kronos** is a family of decoder-only foundation models, pre-trained specifically for the "language" of financial markets—K-line sequences. Unlike general-purpose TSFMs, Kronos is designed to handle the unique, high-noise characteristics of financial data. It leverages a novel two-stage framework: 
1. A specialized tokenizer first quantizes continuous, multi-dimensional K-line data (OHLCV) into **hierarchical discrete tokens**. 
2. A large, autoregressive Transformer is then pre-trained on these tokens, enabling it to serve as a unified model for diverse quantitative tasks.

<p align="center">
    <img src="figures/overview.png" alt="" align="center" width="700px" />
</p>

## ✨ Live Demo 
We have set up a live demo to visualize Kronos's forecasting results. The webpage showcases a forecast for the **BTC/USDT** trading pair over the next 24 hours. 

**👉 [Access the Live Demo Here](https://shiyu-coder.github.io/Kronos-demo/)** 

## 📦 Model Zoo 
We release a family of pre-trained models with varying capacities to suit different computational and application needs. All models are readily accessible from the Hugging Face Hub.

| Model        | Tokenizer                                                                       | Context length | Params  | Open-source                                                               |
|--------------|---------------------------------------------------------------------------------| -------------- | ------ |---------------------------------------------------------------------------|
| Kronos-mini  | [Kronos-Tokenizer-2k](https://huggingface.co/NeoQuasar/Kronos-Tokenizer-2k)     | 2048           | 4.1M   | ✅ [NeoQuasar/Kronos-mini](https://huggingface.co/NeoQuasar/Kronos-mini)  |
| Kronos-small | [Kronos-Tokenizer-base](https://huggingface.co/NeoQuasar/Kronos-Tokenizer-base) | 512            | 24.7M  | ✅ [NeoQuasar/Kronos-small](https://huggingface.co/NeoQuasar/Kronos-small) |
| Kronos-base  | [Kronos-Tokenizer-base](https://huggingface.co/NeoQuasar/Kronos-Tokenizer-base) | 512            | 102.3M | ✅ [NeoQuasar/Kronos-base](https://huggingface.co/NeoQuasar/Kronos-base)   |
| Kronos-large | [Kronos-Tokenizer-base](https://huggingface.co/NeoQuasar/Kronos-Tokenizer-base) | 512            | 499.2M | ❌                                                                         |


## 🚀 Getting Started

### Installation

1. Install Python 3.10+, and then install the dependencies:

```shell
pip install -r requirements.txt
```

### 📈 Making Forecasts

Forecasting with Kronos is straightforward using the `KronosPredictor` class. It handles data preprocessing, normalization, prediction, and inverse normalization, allowing you to get from raw data to forecasts in just a few lines of code.

**Important Note**: The `max_context` for `Kronos-small` and `Kronos-base` is **512**. This is the maximum sequence length the model can process. For optimal performance, it is recommended that your input data length (i.e., `lookback`) does not exceed this limit. The `KronosPredictor` will automatically handle truncation for longer contexts.

Here is a step-by-step guide to making your first forecast.

#### 1. Load the Tokenizer and Model

First, load a pre-trained Kronos model and its corresponding tokenizer from the Hugging Face Hub.

```python
from model import Kronos, KronosTokenizer, KronosPredictor

# Load from Hugging Face Hub
tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
model = Kronos.from_pretrained("NeoQuasar/Kronos-small")
```

#### 2. Instantiate the Predictor

Create an instance of `KronosPredictor`, passing the model, tokenizer, and desired device.

```python
# Initialize the predictor
predictor = KronosPredictor(model, tokenizer, max_context=512)
```

#### 3. Prepare Input Data

The `predict` method requires three main inputs:
-   `df`: A pandas DataFrame containing the historical K-line data. It must include columns `['open', 'high', 'low', 'close']`. `volume` and `amount` are optional.
-   `x_timestamp`: A pandas Series of timestamps corresponding to the historical data in `df`.
-   `y_timestamp`: A pandas Series of timestamps for the future periods you want to predict.

```python
import pandas as pd

# Load your data
df = pd.read_csv("./data/XSHG_5min_600977.csv")
df['timestamps'] = pd.to_datetime(df['timestamps'])

# Define context window and prediction length
lookback = 400
pred_len = 120

# Prepare inputs for the predictor
x_df = df.loc[:lookback-1, ['open', 'high', 'low', 'close', 'volume', 'amount']]
x_timestamp = df.loc[:lookback-1, 'timestamps']
y_timestamp = df.loc[lookback:lookback+pred_len-1, 'timestamps']
```

#### 4. Generate Forecasts 

Call the `predict` method to generate forecasts. You can control the sampling process with parameters like `T`, `top_p`, and `sample_count` for probabilistic forecasting.

```python
# Generate predictions
pred_df = predictor.predict(
    df=x_df,
    x_timestamp=x_timestamp,
    y_timestamp=y_timestamp,
    pred_len=pred_len,
    T=1.0,          # Temperature for sampling
    top_p=0.9,      # Nucleus sampling probability
    sample_count=1  # Number of forecast paths to generate and average
)

print("Forecasted Data Head:")
print(pred_df.head())
```

The `predict` method returns a pandas DataFrame containing the forecasted values for `open`, `high`, `low`, `close`, `volume`, and `amount`, indexed by the `y_timestamp` you provided.

For efficient processing of multiple time series, Kronos provides a `predict_batch` method that enables parallel prediction on multiple datasets simultaneously. This is particularly useful when you need to forecast multiple assets or time periods at once.

```python
# Prepare multiple datasets for batch prediction
df_list = [df1, df2, df3]  # List of DataFrames
x_timestamp_list = [x_ts1, x_ts2, x_ts3]  # List of historical timestamps
y_timestamp_list = [y_ts1, y_ts2, y_ts3]  # List of future timestamps

# Generate batch predictions
pred_df_list = predictor.predict_batch(
    df_list=df_list,
    x_timestamp_list=x_timestamp_list,
    y_timestamp_list=y_timestamp_list,
    pred_len=pred_len,
    T=1.0,
    top_p=0.9,
    sample_count=1,
    verbose=True
)

# pred_df_list contains prediction results in the same order as input
for i, pred_df in enumerate(pred_df_list):
    print(f"Predictions for series {i}:")
    print(pred_df.head())
```

**Important Requirements for Batch Prediction:**
- All series must have the same historical length (lookback window)
- All series must have the same prediction length (`pred_len`)
- Each DataFrame must contain the required columns: `['open', 'high', 'low', 'close']`
- `volume` and `amount` columns are optional and will be filled with zeros if missing

The `predict_batch` method leverages GPU parallelism for efficient processing and automatically handles normalization and denormalization for each series independently.

#### 5. Example and Visualization

For a complete, runnable script that includes data loading, prediction, and plotting, please see [`examples/prediction_example.py`](examples/prediction_example.py).

Running this script will generate a plot comparing the ground truth data against the model's forecast, similar to the one shown below:

<p align="center">
    <img src="figures/prediction_example.png" alt="Forecast Example" align="center" width="600px" />
</p>

Additionally, we provide a script that makes predictions without Volume and Amount data, which can be found in [`examples/prediction_wo_vol_example.py`](examples/prediction_wo_vol_example.py).


## 🔧 Finetuning on Your Own Data (A-Share Market Example)

We provide a complete pipeline for finetuning Kronos on your own datasets. As an example, we demonstrate how to use [Qlib](https://github.com/microsoft/qlib) to prepare data from the Chinese A-share market and conduct a simple backtest.

> **Disclaimer:** This pipeline is intended as a demonstration to illustrate the finetuning process. It is a simplified example and not a production-ready quantitative trading system. A robust quantitative strategy requires more sophisticated techniques, such as portfolio optimization and risk factor neutralization, to achieve stable alpha.

The finetuning process is divided into four main steps:

1.  **Configuration**: Set up paths and hyperparameters.
2.  **Data Preparation**: Process and split your data using Qlib.
3.  **Model Finetuning**: Finetune the Tokenizer and the Predictor models.
4.  **Backtesting**: Evaluate the finetuned model's performance.

### Prerequisites

1.  First, ensure you have all dependencies from `requirements.txt` installed.
2.  This pipeline relies on `qlib`. Please install it:
    ```shell
      pip install pyqlib
    ```
3.  You will need to prepare your Qlib data. Follow the [official Qlib guide](https://github.com/microsoft/qlib) to download and set up your data locally. The example scripts assume you are using daily frequency data.

### Step 1: Configure Your Experiment

All settings for data, training, and model paths are centralized in `finetune/config.py`. Before running any scripts, please **modify the following paths** according to your environment:

*   `qlib_data_path`: Path to your local Qlib data directory.
*   `dataset_path`: Directory where the processed train/validation/test pickle files will be saved.
*   `save_path`: Base directory for saving model checkpoints.
*   `backtest_result_path`: Directory for saving backtesting results.
*   `pretrained_tokenizer_path` and `pretrained_predictor_path`: Paths to the pre-trained models you want to start from (can be local paths or Hugging Face model names).

You can also adjust other parameters like `instrument`, `train_time_range`, `epochs`, and `batch_size` to fit your specific task. If you don't use [Comet.ml](https://www.comet.com/), set `use_comet = False`.

### Step 2: Prepare the Dataset

Run the data preprocessing script. This script will load raw market data from your Qlib directory, process it, split it into training, validation, and test sets, and save them as pickle files.

```shell
python finetune/qlib_data_preprocess.py
```

After running, you will find `train_data.pkl`, `val_data.pkl`, and `test_data.pkl` in the directory specified by `dataset_path` in your config.

### Step 3: Run the Finetuning

The finetuning process consists of two stages: finetuning the tokenizer and then the predictor. Both training scripts are designed for multi-GPU training using `torchrun`.

#### 3.1 Finetune the Tokenizer

This step adjusts the tokenizer to the data distribution of your specific domain.

```shell
# Replace NUM_GPUS with the number of GPUs you want to use (e.g., 2)
torchrun --standalone --nproc_per_node=NUM_GPUS finetune/train_tokenizer.py
```

The best tokenizer checkpoint will be saved to the path configured in `config.py` (derived from `save_path` and `tokenizer_save_folder_name`).

#### 3.2 Finetune the Predictor

This step finetunes the main Kronos model for the forecasting task.

```shell
# Replace NUM_GPUS with the number of GPUs you want to use (e.g., 2)
torchrun --standalone --nproc_per_node=NUM_GPUS finetune/train_predictor.py
```

The best predictor checkpoint will be saved to the path configured in `config.py`.

### Step 4: Evaluate with Backtesting

Finally, run the backtesting script to evaluate your finetuned model. This script loads the models, performs inference on the test set, generates prediction signals (e.g., forecasted price change), and runs a simple top-K strategy backtest.

```shell
# Specify the GPU for inference
python finetune/qlib_test.py --device cuda:0
```

The script will output a detailed performance analysis in your console and generate a plot showing the cumulative return curves of your strategy against the benchmark, similar to the one below:

<p align="center">
    <img src="figures/backtest_result_example.png" alt="Backtest Example" align="center" width="700px" />
</p>

### 💡 From Demo to Production: Important Considerations

*   **Raw Signals vs. Pure Alpha**: The signals generated by the model in this demo are raw predictions. In a real-world quantitative workflow, these signals would typically be fed into a portfolio optimization model. This model would apply constraints to neutralize exposure to common risk factors (e.g., market beta, style factors like size and value), thereby isolating the **"pure alpha"** and improving the strategy's robustness.
*   **Data Handling**: The provided `QlibDataset` is an example. For different data sources or formats, you will need to adapt the data loading and preprocessing logic.
*   **Strategy and Backtesting Complexity**: The simple top-K strategy used here is a basic starting point. Production-level strategies often incorporate more complex logic for portfolio construction, dynamic position sizing, and risk management (e.g., stop-loss/take-profit rules). Furthermore, a high-fidelity backtest should meticulously model transaction costs, slippage, and market impact to provide a more accurate estimate of real-world performance.

> **📝 AI-Generated Comments**: Please note that many of the code comments within the `finetune/` directory were generated by an AI assistant (Gemini 2.5 Pro) for explanatory purposes. While they aim to be helpful, they may contain inaccuracies. We recommend treating the code itself as the definitive source of logic.

## 📖 Citation

If you use Kronos in your research, we would appreciate a citation to our [paper](https://arxiv.org/abs/2508.02739):

```
@misc{shi2025kronos,
      title={Kronos: A Foundation Model for the Language of Financial Markets}, 
      author={Yu Shi and Zongliang Fu and Shuo Chen and Bohan Zhao and Wei Xu and Changshui Zhang and Jian Li},
      year={2025},
      eprint={2508.02739},
      archivePrefix={arXiv},
      primaryClass={q-fin.ST},
      url={https://arxiv.org/abs/2508.02739}, 
}
```

## 📜 License 
This project is licensed under the [MIT License](./LICENSE).
