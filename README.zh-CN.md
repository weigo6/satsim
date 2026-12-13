# SatSim for PyTorch · DRO 适配版

[English](README.md) · [Windows 与 CUDA 配置](WINDOWS_PYTORCH.md) · [配置说明](docs/usage.md)

本项目基于 [SatSim 0.27.2](https://github.com/ssc-ai/satsim/tree/6e15f7a8bf067a963b5101cf0c52e55116d2dda3)，将光学成像的张量计算从 TensorFlow 迁移到 PyTorch，支持 CPU 和 NVIDIA CUDA。Python 包名与命令行工具仍为 `satsim`。请在独立虚拟环境中安装本仓库，以免与上游同名包混用。

给定相机视场、曝光时间、星场和目标运动，程序可以模拟点扩散、曝光期间的运动、天空背景、暗电流、散粒噪声、读出噪声和探测器量化。可选择 FFT 卷积或有效点扩散函数（ePSF）渲染。星表查询、天文坐标计算和文件写入仍会使用 CPU。

## 在 DRO 中使用 `dro-pytorch` 分支

本分支基于 `pytorch`，提供 DRO 适配器检测所需的 `satsim.DRO_API = 1`。本仓库包含 Python 渲染引擎。相机面板、序列调度器及 `exposure.py` 启动脚本位于独立的 DRO Unity 工程。

1. 按[安装说明](docs/installation.md)将本分支安装到 DRO 使用的 Python 环境。使用 `pip install -e .` 时，运行 DRO 期间请让该工作目录保持在 `dro-pytorch` 分支。
2. 在「SatSim 物理曝光」中选择 Python 环境、计算设备和 SSTRC7 星表，检测并应用设置。序列采集、图像集中存放和中断恢复详见 [DRO 接入与输出指南](docs/dro_pytorch.md)。
3. 如需保留恒星分割掩膜并省略 JSON 中的逐星标注，关闭「保存恒星标注」，开启「保存分割掩膜」，并保留数值型的恒星标注阈值。恒星仍参与成像。

[端到端测试脚本](benchmarks/dro_integration.py)依赖本机的 DRO 工程和历史相机快照，GPU 测试还需要 CUDA 设备。运行前请核对脚本中的目录和历史序列编号。仅验证引擎时，可运行下方的 PyTorch 后端测试。

## 生成第一组图像

下面的示例使用合成星场，无需下载 SSTRC7 星表。建议使用 Python 3.11，在仓库根目录运行。Windows PowerShell 可直接调用虚拟环境内的程序，无需激活环境。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
.\.venv\Scripts\satsim.exe run --device cpu --output_dir output tests/config_static.json
```

如需使用 NVIDIA GPU，请在安装 PyTorch 时按 [CUDA 安装示例](docs/installation.md) 选择对应的包，再将运行参数改为 `--device cuda:0`。`--device auto` 会在没有可用 CUDA 设备时使用 CPU。

输出保存在 `output/<时间戳>/`。可先打开 `AnnotatedImages/` 中的预览，再读取 `ImageFiles/` 中的 FITS 像素值进行定量分析。`Annotations/` 包含 JSON 标注，启用 `sim.save_ground_truth` 后还会生成包含信号与噪声分量的 TIFF 文件。

## 在 Python 中获取图像

```python
from satsim import image_generator, load_json

config = load_json("tests/config_static.json")
for frame in image_generator(config, device="auto", num_sets=1):
    print(frame.shape, frame.dtype, frame.device)
```

## 使用真实星表

将环境变量 `SATSIM_SSTR7_PATH` 指向包含 `sstrc.acc` 和星表分区文件的目录，然后运行 [星表场景](examples/windows-sstr7.json)。配置中的 `geometry.stars.path` 优先于环境变量。部分场景还需要 Skyfield 的 `de421.bsp` 星历，首次运行可能需要联网。星表、星历和渲染结果均不随仓库分发。

## 验证与兼容性

安装测试依赖后，可在虚拟环境中执行 `python -m pytest -q tests/test_torch_backend.py`。运行完整测试前，请按 [回归测试说明](WINDOWS_PYTORCH.md#回归测试) 准备固定的测试星表。

- 在一组 180 帧的本地 Gaussian ePSF 星场回放中，CUDA 版与 TensorFlow 参考实现的无噪声星场相对 L2 误差逐帧最大值为 3.34 × 10⁻⁶。该样本覆盖静态和运动恒星，未包含独立卫星目标。原始任务和数据未随仓库分发。
- 两个框架的随机数生成器不同。对比物理信号时可使用真值图层，对比含噪图像时需考虑随机采样。极亮星的 ePSF 自动裁剪分档可能有所不同。
- 本分支支持 `sim.save_star_annotations` 独立开关。设为 `false` 时跳过恒星标注，分割掩膜仍可使用 `sim.star_annotation_threshold` 筛选恒星。省略开关时沿用原有阈值逻辑。
- 自定义 TensorFlow 回调需要逐个检查兼容性。更多调用方式见 [使用指南](docs/usage.md)，参数定义见 [JSON 配置结构](schema/v1/README.md)。

## 项目结构

| 路径 | 内容 |
|---|---|
| `satsim/` | 仿真入口、几何计算、成像与输出 |
| `examples/` | 场景配置示例 |
| `tests/` | 自动化测试和可运行的测试配置 |
| `benchmarks/` | 性能与数值对照脚本 |
| `docs/`、`schema/` | 使用文档和配置结构 |
