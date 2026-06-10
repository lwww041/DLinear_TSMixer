# 时序预测实验 - TSMixer模型实现

基于TSMixer（Time Series Mixer）的多变量长期时间序列预测实验项目。

## 📋 项目概述

本项目实现了TSMixer模型用于多变量长期时间序列预测，并在多个公开数据集上进行了实验验证。TSMixer是一种纯MLP架构，通过时序混合和特征混合块实现端到端的时序预测，在多项基准测试中取得了优异性能。

### 核心特性

- 🎯 支持8个公开时间序列数据集
- 📊 支持多种预测任务模式（单变量、多变量）
- ⚡ 基于TensorFlow/Keras实现
- 🔧 包含超参数搜索脚本
- 📈 提供基准模型对比（Linear、CNN）

---

## 📁 项目结构

```
时序预测实验/
├── .gitignore                    # Git忽略文件配置
├── README.md                     # 本文件
├── 项目代码/
│   └── tsmixer_basic_S/
│       └── tsmixer_basic/        # TSMixer核心代码
│           ├── README.md         # 代码说明
│           ├── requirements.txt  # 依赖包
│           ├── run.py            # 主训练脚本
│           ├── data_loader.py    # 数据加载器
│           ├── hparam_search.py  # 超参数搜索
│           ├── models/           # 模型定义
│           │   ├── tsmixer.py        # TSMixer模型 ⭐
│           │   ├── tsmixer_rev_in.py # TSMixer + RevIN
│           │   ├── full_linear.py    # Linear基准
│           │   ├── cnn.py            # CNN基准
│           │   └── rev_in.py         # 可逆实例归一化
│           ├── run_tuned_hparam.sh   # 超参数运行脚本
│           ├── search_*.ps1          # 参数搜索脚本
│           ├── dataset/              # 数据集
│           ├── checkpoints/          # 模型权重
│           ├── result.csv            # 实验结果
│           └── search_results/       # 搜索结果
├── 数据集/                       # 原始数据集
├── 论文/                         # 相关论文
└── 时序预测实验（学生）.docx     # 实验要求文档
```

---

## 🚀 快速开始

### 环境要求

- Python 3.8+
- TensorFlow 2.x
- 其他依赖见 `requirements.txt`

### 安装依赖

```bash
cd 项目代码/tsmixer_basic_S/tsmixer_basic
pip install -r requirements.txt
```

### 准备数据集

项目使用Autoformer提供的预处理数据集：

```bash
cd dataset
# 从Google Drive下载数据并放置到dataset/目录
# 链接: https://drive.google.com/corp/drive/folders/1ZOYpTUa82_jCcxIdTmyr0LXQfvaM9vIy
unzip all_six_datasets.zip
mv all_six_datasets/*/*.csv ./
```

### 运行训练

使用预调优的超参数复现结果：

```bash
# Shell脚本（Linux/Mac）
sh run_tuned_hparam.sh weather
sh run_tuned_hparam.sh electricity
sh run_tuned_hparam.sh ETTm2
sh run_tuned_hparam.sh traffic
sh run_tuned_hparam.sh exchange_rate
sh run_tuned_hparam.sh national_illness
```

或直接使用Python命令：

```bash
python run.py \
    --model tsmixer \
    --data weather \
    --feature_type M \
    --seq_len 336 \
    --pred_len 96 \
    --n_block 2 \
    --ff_dim 2048 \
    --dropout 0.05 \
    --norm_type L \
    --activation relu \
    --learning_rate 0.0001 \
    --batch_size 32 \
    --train_epochs 100
```

---

## 📊 支持的数据集

| 数据集 | 维度 | 训练/验证/测试 | 描述 |
|--------|------|----------------|------|
| ETTh1 | 7 | 12/4/4 月 | 电力变压器温度数据（1小时） |
| ETTh2 | 7 | 12/4/4 月 | 电力变压器温度数据（1小时） |
| ETTm1 | 7 | 12/4/4 月 | 电力变压器温度数据（15分钟） |
| ETTm2 | 7 | 12/4/4 月 | 电力变压器温度数据（15分钟） |
| Weather | 21 | 70/10/20 % | 天气气象数据 |
| Electricity | 321 | 70/10/20 % | 电力消耗数据 |
| Traffic | 862 | 70/10/20 % | 交通流量数据 |
| Exchange Rate | 8 | 70/10/20 % | 汇率数据 |

---

## 🎛️ 预测任务模式

- **S (Univariate-Univariate)**: 单变量输入预测单变量
- **M (Multivariate-Multivariate)**: 多变量输入预测多变量
- **MS (Multivariate-Univariate)**: 多变量输入预测单变量

---

## 📈 模型架构

### TSMixer核心组件

```
Input [B, L, C]
    ↓
┌──────────────────────────────────┐
│  Temporal Mixing Block           │  ← 时间维度混合
│  - LayerNorm / BatchNorm         │
│  - Dense (Channel mixing)        │
│  - Residual Connection           │
└──────────────────────────────────┘
    ↓
┌──────────────────────────────────┐
│  Feature Mixing Block            │  ← 特征维度混合
│  - LayerNorm / BatchNorm         │
│  - Dense (Feed-forward)          │
│  - Residual Connection           │
└──────────────────────────────────┘
    ↓
  (重复 N 块)
    ↓
  Output [B, pred_len, C]
```

### 超参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `n_block` | Mixer块的堆叠数量 | 2 |
| `ff_dim` | 特征混合层的隐藏维度 | 2048 |
| `dropout` | Dropout率 | 0.05 |
| `norm_type` | 归一化类型 (L/B) | L |
| `activation` | 激活函数 (relu/gelu) | relu |

---

## 📝 评估指标

- **MSE**: 均方误差
- **MAE**: 平均绝对误差
- **MAPE**: 平均绝对百分比误差
- **MSMAPE**: 修正的平均绝对百分比误差

---

## 🔬 超参数搜索

项目提供了参数搜索脚本（PowerShell）：

```powershell
# Weather数据集参数搜索
.\search_weather.ps1

# Electricity数据集参数搜索
.\search_electricity.ps1

# ETTh1数据集参数搜索
.\search_ETTh1.ps1
```

搜索结果保存在 `search_results/` 目录下。

---

## 📚 参考资料

### 论文引用

```bibtex
@article{tsmixer2023,
  title={TSMixer: An All-MLP Architecture for Time Series Forecasting},
  author={Tay, Yi and De, Dara and Hoi, Steven CH and Jiao, Jinsung},
  journal={arXiv preprint arXiv:2303.06053},
  year={2023}
}
```

### 相关项目

- [TSMixer 原始实现](https://github.com/google-research/google-research/tree/master/tsmixer)
- [LTSF-Linear](https://github.com/cure-lab/LTSF-Linear) - Linear基准模型
- [Autoformer](https://github.com/thuml/Autoformer) - 数据集来源

---

## 📄 实验文档

- `时序预测实验（学生）.docx` - 实验要求与评分标准
- `论文/` - 相关研究论文
- `result.csv` - 实验结果记录
- `search_results/` - 超参数搜索结果

---

## 🤝 贡献

欢迎提交Issue和Pull Request来改进本项目。

---

## 📄 许可证

Copyright 2025 The Google Research Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.

---

## 📞 联系方式

如有问题或建议，欢迎联系。