# mIF DAPI 非配对去污染

本仓库只保留主模型训练、简单测试和推理。污染 DAPI `H` 与 clean DAPI `C` 来自不同图像，不要求像素配对。模型是单向 `H -> G(H)`，没有反向生成器或 cycle consistency。

生成器固定使用加性单调分解：

```text
background = min(0.8 * sigmoid(background_head), H)
clean = H - background
```

因此 `clean >= 0`、`background >= 0`、`clean <= H` 且 `clean + background = H`。主方法还包括 PatchGAN、ODCR Weighted PatchNCE、CUT target identity PatchNCE、动态 DWFC、两层 OrthogonalMLP、RiemannianSGD、DAPI-aware patch sampling、foreground gradient、background TV 与 background sparsity。

## 数据

```text
data/
├── polluted/
│   ├── sample1_0001.tif
│   └── ...
├── clean/
│   ├── sample2_0001.tif
│   └── ...
└── nuclei_masks/
    ├── sample1_0001.tif
    └── ...
```

目录会递归扫描 PNG/TIF/TIFF。支持 uint8 或 uint16，但一个训练任务不能混用两种 bit depth，除非先在仓库外完成显式标定。小图只做 reflect padding。`max_images` 是固定 seed 的随机抽样。

外部 nuclei mask 是正式训练的推荐方式，路径必须保持 polluted 目录的相对结构；未提供时才使用自动 foreground confidence fallback。

## 安装

先根据 CPU/CUDA 环境安装 PyTorch，然后：

```bash
python -m pip install -r requirements.txt
```

## 训练

```bash
python train.py \
  --polluted-dir data/polluted \
  --clean-dir data/clean \
  --nucleus-mask-dir data/nuclei_masks \
  --output-dir output/train \
  --ckpt-dir checkpoints/main \
  --epochs 50 \
  --batch-size 8 \
  --crop-size 192 \
  --amp
```

每个 iteration 固定执行：训练判别器；用 detached encoder/OrthogonalMLP 特征训练 DWFC；训练 generator、NCE heads 与 OrthogonalMLP。DWFC CE 只更新 DWFC。OrthogonalMLP 不由 DWFC CE 更新，只由 generator 的 WPNCE 路径通过独立 RiemannianSGD 更新。

保存 `latest.pt`、按 `save_every` 保存的 `epoch_XXXX.pt` 以及 `final.pt`。当前没有可靠配对验证标准，因此不保存 `best.pt`。

## Resume

```bash
python train.py \
  --polluted-dir data/polluted \
  --clean-dir data/clean \
  --output-dir output/train_resume \
  --ckpt-dir checkpoints/main_resume \
  --epochs 100 \
  --resume checkpoints/main/latest.pt
```

`base_ch`、`nce_dim`、`nce_layers` 或 `max_background` 与 checkpoint 不一致时会明确拒绝恢复。

## 简单测试

```bash
python test.py \
  --checkpoint checkpoints/main/final.pt \
  --polluted-dir data/test_polluted \
  --output-dir output/test
```

输出 `test_metrics.json`，只统计输入、clean、background 均值、removed fraction、分解误差和单调违规率。提供 nuclei mask 时额外报告核区与背景区强度变化。它不是配对验证，不计算 PSNR、SSIM 或实例分割指标。

## 推理

```bash
python inference.py \
  --checkpoint checkpoints/main/final.pt \
  --input-dir data/inference \
  --output-dir output/inference \
  --save-background \
  --save-preview
```

输出目录：

- `clean/`：默认 original-scale uint8/uint16 TIFF，以及 `.normalized.tiff` float32 sidecar；
- `background/`：使用 `--save-background` 时保存同样两类 TIFF，background 逆缩放不加 scaling low；
- `preview/`：使用 `--save-preview` 时保存 `input | clean | background` uint8 PNG，仅供查看。

输入为 uint16 时 original-scale clean/background 仍为 uint16。所有子目录保持输入的相对路径。

## 当前限制

此版本只用于固定主模型训练和初步观察。仓库不包含 manifest/patient split、正式验证、合成污染、实例分割、论文级比较或消融实验。真实 polluted 图像没有配对 clean ground truth，简单测试指标不能解释为去污染准确率。后续需要正式实验时，可从 Git 历史恢复此前的实验框架，再单独维护。
