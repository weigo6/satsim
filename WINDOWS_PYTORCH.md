# SatSim 在 Windows 上使用 PyTorch 和 CUDA

本分支基于上游 SatSim 0.27.2（6e15f7a）。在项目根目录打开 PowerShell。已配置好 `.venv` 的机器可以直接运行示例。

## 用本机 SSTRC7 星表生成图像

请将示例星表路径替换为实际目录。无需星表的示例见[中文项目说明](README.zh-CN.md)。

```powershell
$env:SATSIM_SSTR7_PATH = 'D:\catalogs\sstrc7'
$env:SATSIM_SKYFIELD_LOAD_DIR = Join-Path $PWD 'share\skyfield'
.\.venv\Scripts\satsim.exe run --device cuda:0 --output_dir .\output .\examples\windows-sstr7.json
```

[示例配置](examples/windows-sstr7.json)使用 512×512 探测器、3 倍空间过采样、自动时间采样和 TLE 跟踪，生成 6 帧。输出在 `output\时间戳` 下，包含 FITS 图像、JSON 标注、带标注的 JPEG、APNG 和 CZML。需要的星历文件为 `de421.bsp`，首次缺少时 Skyfield 可能需要联网。

星表目录应直接包含 `sstrc.acc` 和分区文件。程序按视场读取相应分区。配置中的 `geometry.stars.path` 优先级最高，省略时可在导入 SatSim 前设置 `SATSIM_SSTR7_PATH`。未设置时优先检查当前目录的 `share/sstrc7`，最后沿用容器路径 `/workspace/share/sstrc7`。`share/sstrc7` 是上游精简测试星表的可选安装目录。

无需星表时可使用合成星场。

```powershell
.\.venv\Scripts\satsim.exe run --device cuda:0 --output_dir .\output .\tests\config_static.json
```

## 新环境安装

使用 Python 3.11 和 uv，在新目录中从本分支安装。以下版本已在本机实测。安装上游同名发行包会切换回上游代码。

```powershell
uv venv --python 3.11 .venv
uv pip install --python .\.venv\Scripts\python.exe torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .\.venv\Scripts\python.exe -e '.[test]'
uv pip check --python .\.venv\Scripts\python.exe
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
```

## Python 接口与并行

```python
from satsim import image_generator, load_json

config = load_json("examples/windows-sstr7.json")
for frame in image_generator(config, device="cuda:0", num_sets=1):
    print(frame.shape, frame.dtype, frame.device)
    array = frame.detach().cpu().numpy()
```

- `gen_multi`、`gen_images`、`image_generator` 均接受 `device`。动态配置使用 `gen_multi` 或命令行。默认 `auto` 优先用 CUDA，缺少 CUDA 时使用 CPU。强制 `cuda:0` 会在设备不可用时报错。
- 单进程已经能在 GPU 上并行运算。多组独立样本可提高 `sim.samples` 并设置 `--jobs 2`。Windows 使用 spawn 启动进程，每个进程有独立显存开销。显存紧张时先用一个进程，再调整 FFT 的 `sim.render_size` 或 ePSF 的 `batch_element_budget`。多卡索引写作 `--device 0,1`。
- PyTorch 执行 FFT 卷积、ePSF 累加、探测器采样、噪声和量化。星表读取、轨道与天文坐标、部分光学模型和文件写入仍使用 CPU。SatNet 数据增强输出 `IterableDataset`。旧配置中的 `tensorflow.image.adjust_brightness` 和 `adjust_gamma` 已映射到本地实现，其他自定义 TensorFlow 回调需要自行改为 PyTorch。

## 本机基准

Windows，RTX 5060 Laptop GPU（8 GB），PyTorch 2.10.0+cu128，CPU 使用 16 个 PyTorch 线程。使用全量星表文件按视场查询，每帧返回 47,522 至 48,463 颗候选星。每种模式各测 6 帧。表中耗时为第 2 至 6 帧的中位数，包含星表查询与帧生成，CUDA 计时前后同步，排除落盘和比较时的数据回传。

| 模式 | CPU 每帧 | CUDA 每帧 | 加速比 | CUDA 首帧 | PyTorch 峰值分配 |
|---|---:|---:|---:|---:|---:|
| FFT 卷积 | 171.0 ms | 80.9 ms | 2.11× | 3.13 s | 224 MiB |
| ePSF | 120.4 ms | 77.8 ms | 1.55× | 1.64 s | 487 MiB |

首帧包含 CUDA 初始化等开销，短序列可能在 CPU 上更快。显存统计仅计入 PyTorch 分配的张量。两种模式分别比较 CPU 和 CUDA 的加噪前恒星与目标图层，最大相对 L2 误差为 6.77×10⁻⁷ 以内，总光通量最大相对误差为 1.33×10⁻⁷ 以内。该基准比较 PyTorch 的两个设备后端。另一次 TensorFlow 对照见[验证与兼容性](README.zh-CN.md#验证与兼容性)。

```powershell
.\.venv\Scripts\python.exe benchmarks\torch_catalog.py --catalog $env:SATSIM_SSTR7_PATH --threads 16 --mode fftconv2p --output .\output
.\.venv\Scripts\python.exe benchmarks\torch_catalog.py --catalog $env:SATSIM_SSTR7_PATH --threads 16 --mode epsf
```

## 回归测试

如需运行全套测试，请先将[上游测试星表](https://github.com/ssc-ai/satsim/releases/download/test-assets-v1/sstrc7-test-catalog.zip)解压到空的 `share\sstrc7`。测试使用该固定星表和合成场景，全量星表对照由上面的独立脚本执行。

```powershell
$env:PATH = (Resolve-Path .\.venv\Scripts).Path + ';' + $env:PATH
$env:OMP_NUM_THREADS = '4'
$env:SATSIM_SKYFIELD_LOAD_DIR = Join-Path $PWD 'share\skyfield'
python -m pytest -q tests -rs
```
