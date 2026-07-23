# LED-Jittor: Lighting Every Darkness in Two Pairs 复现

基于 Jittor 的 LED 低光 RAW 图像去噪核心流程复现。

- 论文：Lighting Every Darkness in Two Pairs: A Calibration-Free Pipeline for RAW Denoising
- 会议：ICCV 2023
- 官方代码：https://github.com/Srameo/LED
- 复现框架：Jittor 1.3.9.14

## 项目简介

LED 研究如何减少低光 RAW 去噪对相机噪声标定和大量真实成对数据的依赖。其核心做法是先利用多个虚拟相机噪声模型预训练，再使用少量目标相机真实 RAW 对进行适配。

本项目使用 Jittor 实现以下主线：

```text
RAW 读取与 Bayer packing
-> 官方 ptrqc 虚拟相机噪声预训练
-> CSA 目标相机适配
-> OMNR 真实噪声残差学习
-> RepNR 部署重参数化
-> PSNR / SSIM 与可视化评估
```

## 已实现内容

- SID Sony `.ARW` 读取、黑白电平归一化和 `R/G1/B/G2` packing。
- 4 输入/4 输出通道的 Jittor U-Net。
- 五个虚拟相机 CSA 分支和目标相机 CSA 平均初始化。
- 零初始化 OMNR 并行卷积分支。
- E0、E1、E2 三组统一消融配置。
- 原子 checkpoint、Adam 与随机状态恢复、逐步 JSONL 日志。
- PSNR、SSIM、结果三联图和部署重参数化。
- WSL2 本地训练与 AutoDL RTX 4090 长训脚本。

## 实验设置

| 项目 | 设置 |
| --- | --- |
| 数据集 | SID Sony |
| clean patch | 1288 个 packed RAW patch，来自 161 个训练场景 |
| 噪声模型 | 官方 ELD `ptrqc` 五虚拟相机参数 |
| 网络宽度 | 32 |
| crop | packed RAW 512 x 512 |
| 预训练 | E0 与共享 RepNR 各 257600 步 |
| 少样本微调 | 两对真实 RAW；CSA 1000 步，OMNR 500 步 |
| 验证 | 100x 29 张、250x 29 张、300x 35 张 |

ELD 在本项目中仅用于提供 LED 官方 `ptrqc` 噪声模型，不是另一个待复现的数据集任务。

## 环境

推荐环境：

```text
Windows 11 + WSL2 Ubuntu 22.04
Python 3.10
Jittor 1.3.9.14
CUDA 12.2（本地）或 CUDA 11.8（AutoDL）
```

仓库目录说明：

```text
code / configs / scripts / tests   # Jittor 复现主代码
results/metrics / results/figures # 论文尺度评估结果
docs/                             # 实验记录与官方对照
slides/                           # 提交版 PPT（30 页 PDF）与逐页演讲稿
``` 

安装依赖：

```bash
pip install -r requirements.txt
```

Windows 下所有命令建议通过 `scripts/run_wsl.ps1` 进入已经配置好的 WSL 环境。

## 数据准备

数据目录不随仓库发布。请从 SID 官方渠道获取 Sony 数据，并按照以下结构放置：

```text
04_数据集/SID/
  Sony/
    short/
    long/
  txt/
    fewshot_2x.txt
    valid_100.txt
    valid_250.txt
    valid_300.txt
```

生成 clean patch：

```powershell
.\scripts\run_wsl.ps1 python scripts/make_real_patches.py --help
```

## 运行测试

```powershell
.\scripts\run_wsl.ps1 python scripts/check_env.py
.\scripts\run_wsl.ps1 pytest -q
```

## 论文尺度训练

完整自动流程：

```bash
bash scripts/run_paper_long.sh full
```

也可以按阶段运行：

```powershell
.\scripts\run_wsl.ps1 python train_pretrain.py --config configs/paper_long/e0_unet.yaml
.\scripts\run_wsl.ps1 python train_finetune.py --config configs/paper_long/e0_unet.yaml
.\scripts\run_wsl.ps1 python train_pretrain.py --config configs/paper_long/repnr_shared_pretrain.yaml
.\scripts\run_wsl.ps1 python train_finetune.py --config configs/paper_long/e1_csa.yaml
.\scripts\run_wsl.ps1 python train_finetune.py --config configs/paper_long/e2_repnr.yaml
```

训练时间与硬件相关。两轮 257600 步预训练在本次实验中分别耗时约 12 小时 54 分和 13 小时 06 分。

## 评估与部署

```powershell
.\scripts\run_wsl.ps1 python test.py --config configs/paper_long/eval/e2_100.yaml
.\scripts\run_wsl.ps1 python test.py --config configs/paper_long/eval/e2_250.yaml
.\scripts\run_wsl.ps1 python test.py --config configs/paper_long/eval/e2_300.yaml
.\scripts\run_wsl.ps1 python deploy.py --config configs/paper_long/e2_repnr.yaml
.\scripts\run_wsl.ps1 python scripts/summarize_ablation.py --metric-set paper_long
```

## 实验结果

| 倍率 | E0 PSNR / SSIM | E1 PSNR / SSIM | E2 PSNR / SSIM |
| --- | ---: | ---: | ---: |
| 100x | 40.2110 / 0.9481 | **40.7715 / 0.9516** | 40.6568 / 0.9510 |
| 250x | 38.0389 / 0.9238 | 38.2033 / 0.9289 | **38.3858 / 0.9301** |
| 300x | 35.6503 / 0.8974 | 35.6057 / 0.9104 | **35.9754 / 0.9152** |
| 93 张加权 | 37.8173 / 0.9214 | 38.0266 / 0.9290 | **38.1869 / 0.9310** |

总体增益：

- CSA：`+0.2093 dB / +0.0076 SSIM`。
- OMNR：`+0.1603 dB / +0.0020 SSIM`。
- E2 相比 E0：`+0.3696 dB / +0.0096 SSIM`。

局部结果并非全部正向：CSA 在 300x 上 PSNR 略降，OMNR 在 100x 上 PSNR/SSIM 略降。项目保留这些结果，不进行选择性删除。

## 部署结果

E2 训练态 RepNR 已融合为普通 U-Net：

- checkpoint 从 59.46 MB 减小到 31.04 MB，约缩小 47.8%。
- 512 x 512 输入最大绝对误差为 `5.75e-5`。
- 验证阈值为 `2e-4`，用于容纳 GPU float32 卷积执行顺序导致的累计误差。

## 说明

本仓库复现 LED 在 SID Sony 上的核心训练、评估与部署流程，并给出 E0--E2 消融结果。

- 实验范围：SID Sony、论文尺度预训练、两对微调、93 张验证图像。
- 未覆盖论文中的全部相机、数据集与对比方法。
- 结果预览图为 packed RAW 的快速 RGB 映射，不是完整相机 ISP。

## 致谢与引用

本项目基于 LED 论文和官方代码进行学习型复现。使用本项目时请优先引用原论文与官方仓库。


## 与官方 PyTorch 对齐证据（结构 + 工程 + 性能）

本项目不是直接运行官方仓库，而是用 Jittor 按官方行为重写。对齐证据如下。

### 1. 结构与流程对照

| 模块 | 官方 PyTorch 要点 | Jittor 文件 | 对齐方式 |
| --- | --- | --- | --- |
| RAW 处理 | RGGB packing、黑白电平归一化 | `data/raw_process.py` | 通道顺序与电平公式一致 |
| 数据集 | ratio 放大、同步 crop/增强 | `data/dataset.py` | 配对与增强参数一致 |
| U-Net | 4 通道、四层下采样 | `models/unet.py` | 拓扑一致 |
| RepNR | CSA + 共享卷积 + OMNR | `models/repnr.py` | 5+1 分支、零初始化 OMNR |
| 预训练 | 五虚拟相机、L1、LR 衰减 | `train_pretrain.py` | 257600 步与三段 LR |
| 微调 | CSA 1000 + OMNR 500 | `train_finetune.py` | 两阶段冻结策略一致 |
| 部署 | 多分支融合 | `deploy.py` | 数值等价性校验 |

更细对照见 `docs/官方代码对照.md`（本地路径：`03_Jittor复现/官方代码对照.md`）。

### 2. 实验 Log（论文尺度）

| 项目 | 记录 |
| --- | --- |
| E0 预训练 | `257600/257600`，loss `0.3478 → 0.0037486`，RTX 4060 Laptop ≈ 12h54m |
| 共享 RepNR 预训练 | `257600/257600`，最终 loss `0.0037746`，RTX 4090 ≈ 13h06m |
| 微调 | E0/E1 各 1000 步；E2：CSA 1000 + OMNR 500 |
| 验证 | 100x/250x/300x 共 93 张，9 组 metrics JSON |
| 消融加权 | E0 `37.8173/0.9214`，E1 `38.0266/0.9290`，E2 `38.1869/0.9310` |
| 部署 | checkpoint `59.46MB → 31.04MB`；512 输入 max abs err `5.75e-5` |
| 单元测试 | 14 文件 / 52 passed |

日志路径示例：

```text
artifacts/paper_long/logs/e0_pretrain.jsonl
artifacts/paper_long/logs/repnr_shared_pretrain.jsonl
artifacts/paper_long/logs/e2_finetune.jsonl
artifacts/paper_long/logs/e*_***_metrics.json
```

### 3. 性能 Log

| 阶段 | 设备 | 规模 | 耗时 / 结果 |
| --- | --- | --- | --- |
| 论文尺度预训练（E0） | RTX 4060 Laptop 8GB | 257600 steps, ch=32, 512 | ≈ 12h54m |
| 论文尺度预训练（RepNR） | AutoDL RTX 4090 | 257600 steps, ch=32, 512 | ≈ 13h06m |
| 部署融合 | 本地 GPU | 512×512 随机输入 | max abs err `5.75e-5` |
| 测试回归 | WSL2 | full suite | 52 passed |

说明：受计算资源限制，本项目以 **结构/流程对齐 + 同设置消融趋势** 为主；未宣称与官方 PyTorch 全部 benchmark 数值逐项一致。若需更强对齐，可在相同配置下加载官方权重做同验证集评估。

### 4. 训练 / 测试命令（演示）

```powershell
.\scripts
un_wsl.ps1 python scripts/check_env.py
.\scripts
un_wsl.ps1 pytest -q
.\scripts
un_wsl.ps1 python train_pretrain.py --config configs/paper_long/e0_unet.yaml
.\scripts
un_wsl.ps1 python train_finetune.py --config configs/paper_long/e2_repnr.yaml
.\scripts
un_wsl.ps1 python test.py --config configs/paper_long/eval/e2_300.yaml
.\scripts
un_wsl.ps1 python deploy.py --config configs/paper_long/e2_repnr.yaml
```

### 5. PPT 提交版

- 页数：30 页
- 体积：约 1.4 MB（≤ 50 MB）
- 文件：`slides/LED_Jittor复现报告.pdf`（同 `卢彬-培育期.pdf`）
- 讲稿：`slides/LED_Jittor复现_逐页演讲稿.md`

