# DRO 工程 使用外部 SatSim-PyTorch

## 启用与切换设备

在相机设置中展开 **SatSim 物理曝光 → 计算设置 · SatSim PyTorch**。配置对本机共享同一 SatSimRuntime 的相机生效。当前工程已绑定 `E:\HK-Projects\SatSim-Pytorch\.venv\Scripts\python.exe`，默认选择 CPU 和 4 个序列进程。

1. 点击「浏览环境」选择 Python 虚拟环境目录、Conda 环境目录或内含 .venv 的工程目录。也可以粘贴 python.exe 的完整路径。只选择可信环境，检测时将运行该解释器并导入依赖。
2. 选择 CPU 或 GPU · CUDA。GPU 编号从 0 开始，在本机选择 0。序列渲染进程数可设置为 1–8。切换到 CPU 时默认 4 个进程，切换到 GPU 时默认 1 个。每个进程内的 CPU 线程数自动分配。单帧固定使用 1 个进程。
3. 点击「检测并应用」。检测会核对 SatSim 接口，选择 GPU 时会实际执行一个 CUDA 算子。成功后保存设置，失败时保留上一次设置。当前运行的序列保持原计算配置。选择 GPU 后不会自动降级到 CPU。
4. 在「星表」选择包含有效 `sstrc.acc` 和分区数据的 SSTRC7 目录，点击「应用星表路径」。本机沿用 `C:\Users\yang9\Documents\ChatGPT\Satsim\data\sstrc7`。星表路径保存在每帧快照里。恢复旧序列时仍需能访问快照中显式指定的星表。
5. 生成当前帧 FITS 或开始连续输出。停止采样后，已提交的帧会继续完成。恢复序列时跳过已有 result.json 的帧，用本次启动的设备重试缺失或失败的帧，因此同一目录可能含不同设备或不同后端生成的帧。

## 默认输出产品

单帧和序列默认开启「自定义输出分辨率」，宽、高各为 512 像素。关闭后跟随相机输出纹理尺寸。「保存恒星标注」和「保存真值 TIFF」默认关闭。恒星仍参与成像，标注 JSON 保留曝光元数据及已开启的目标标注。

## 重复生成单帧

在「单帧输出」点击「生成当前帧 FITS」。每次点击使用当前相机姿态与最新参数，成功后可再次点击，结果分别写入独立目录。「打开单帧目录」指向最近提交的单帧任务。渲染期间按钮暂时变灰，任务结束或失败后可重试。连续采样占用相机时，先点击「停止序列采样」，等待已提交的帧完成。暂停任务播放不会自动结束连续采样。

## 连续输出的目录布局

「SatSim 物理曝光 → 连续输出」默认选择「按 BIN 原始帧」并勾选「集中输出序列图像」。使用实时数据时请切换到「按任务时间」。取消集中输出后，每个采集帧保留自己的序号目录。开启集中输出时，同一序列只使用下列布局，不再按帧建目录，也不会复制原图。点击「打开序列目录」，进入 `AnnotatedImages`，按名称升序排列即可连续浏览 JPEG。

| 文件位置示例 | 内容 |
|---|---|
| `AnnotatedImages/00000001.jpg`、`AnnotatedImages/00000002.jpg` | 主图，按采集顺序编号 |
| `Enhanced/00000001.jpg` | 仅在选择「JPEG：原始 + 增强」时输出的增强图 |
| `ImageFiles/00000001.fits` | 采集帧的 FITS 数据 |
| `Annotations/00000001.json` | 标注，启用的真值 TIFF 和分割掩膜也在此目录 |
| `Records/00000001.camera.json`、`Records/00000001.result.json` | 采集快照、完成记录及同帧的运行配置，记录内的相对路径从 Records 解析 |
| `calibration/` | 启用逐像素标定时归档的标定文件 |

采集和输出过程中锁定布局。按时间间隔和按源帧采集都使用此选项。多进程可能先完成后面的帧，文件名仍按采集顺序编号。恢复时选择整个序列目录，程序会按原布局跳过已完成的帧，重试缺少完成记录的帧。若旧版集中输出已将主图保存在序列根目录，续算时仍将主图放在原处。已有序列不会自动转换，单帧输出不受影响。

## 部署和排查

- Windows 上使用 Python 3.11 环境，需安装本工程提供的 SatSim-PyTorch（DRO_API ≥ 1）。两个后端共用同一个环境即可。GPU 还需要支持本机显卡的 CUDA 版 PyTorch。直接使用开源同名 TensorFlow 包或迁移前的旧 wheel 会被检测拒绝。
- 现有环境已可用。新建环境时可在 SatSim-Pytorch 根目录按 WINDOWS_PYTORCH.md 安装 PyTorch，再执行 `uv pip install --python .\.venv\Scripts\python.exe -e .`。开发模式绑定源码位置，分发时也可安装从本次源码重新构建的 wheel。
- `DRO_SATSIM_HOME` 可指向可写的运行数据目录，默认是 Unity 工程根目录或播放器旁的 SatSimRuntime。配置为 torch-settings.json 和 catalog-path.txt。缺少设置文件时可用 DRO_SATSIM_PYTHON 提供初始解释器路径。离线使用时在 data/skyfield 中保留 de421.bsp。运行时只从选定环境导入 SatSim，旧 TensorFlow 源码和旧安装脚本已保存在本机 SatSimRuntime/legacy-tensorflow，原 .venv 也保留在 SatSimRuntime 下。
- 单帧和序列仍使用原输出目录。编辑器的无界面批处理验证使用 Logs/SatSim-validation。每帧 result.json 中的 engineSource 记录解释器、SatSim 模块路径、版本、计算设备和 CPU 线程数。pid 标识实际工作进程。错误见逐帧目录的 error.txt 或集中模式的 Records/帧号.error.txt，以及序列的 series.log。显存不足时先将进程数改为 1，再恢复序列。
- 可选命令行配置只检测和绑定已有环境，不安装包。示例在 DRO 工程根目录运行。

```powershell
.\Assets\StreamingAssets\SatSim\Setup.ps1 -Python 'E:\HK-Projects\SatSim-Pytorch\.venv' -Device 'cuda:0' -Workers 1 -CatalogPath "$HOME\Documents\ChatGPT\Satsim\data\sstrc7"
```

## 调度方式和验证

Unity 按采样时刻原子发布相机快照，Python 按帧号读取。每个序列的调度器最多同时提交进程数两倍的任务，未提交的快照保存在磁盘。多进程采用 spawn，各进程复用引擎和星表缓存，独立设置随机种子、计算和写盘。只传递快照路径，不在进程之间复制显存数据。各帧可乱序完成，目录和曝光时间保持原顺序。只有调度器更新 progress.json。

单进程模式将渲染和产品输出分开，允许下一帧渲染与上一帧保存重叠。同一时刻只有一帧使用渲染器。GPU 多进程会在同一张选定显卡上分别建立 CUDA 上下文，进程越多所需显存通常越大。没有跨帧张量合批或多卡自动分配。

在 RTX 5060 Laptop GPU 8 GB 的本机上，使用历史序列 182156 的 512×512、120 秒曝光快照。每组先提交 4 帧预热，随后连续提交相同的 12 帧，计时至最后一帧产品完成。以下是一次本机测试，包含输入发布、运算和产品写盘，不含 Unity 场景运行负载。

| 设备 | 渲染进程 | 启动和前 4 帧（秒） | 后续 12 帧（秒） | 预热后帧/秒 |
|---|---:|---:|---:|---:|
| CPU | 1 | 5.016 | 1.953 | 6.14 |
| CPU | 2 | 5.406 | 1.360 | 8.82 |
| CUDA 0 | 1 | 8.031 | 1.359 | 8.83 |
| CUDA 0 | 2 | 7.203 | 1.235 | 9.72 |

相同设备下比较单、双进程的 12 帧 FITS，CPU 全部像素一致。CUDA 在 3,145,728 个像素中有 8 个不相同，最大差 44 ADU。GPU 浮点累加与噪声抽样可能造成差异，不保证按位一致。该样本没有覆盖最密集星区或超大幅面，短序列还需考虑启动时间。

在 SatSim-Pytorch 根目录可运行以下验证。脚本使用本机 DRO 和历史目录的快照副本，输出到 .test_output/dro-run 下的独立目录。

```powershell
.\.venv\Scripts\python.exe -B benchmarks/dro_integration.py
.\.venv\Scripts\python.exe -B benchmarks/dro_integration.py --flat
.\.venv\Scripts\python.exe -B benchmarks/dro_integration.py --benchmark
.\.venv\Scripts\python.exe -B -m pytest -q tests/test_torch_backend.py
```

Unity 6000.0.58f2 的批处理验证入口为 SatSimExposureValidation.RunTorchEnvironment。设置 DRO_TEST_DEVICE 为 cuda:0 可验证 GPU。该方法在 Logs 下使用独立配置，检查错误显卡不会替换原设置、星表切换、投影、目标标注、FFT、ePSF、POPPY、标定和分割。验证中的目标为合成点源。SatSimExposureValidation.RunMotionRecovery 检查曝光期间的姿态采样、单帧错误隔离和恢复。

SatSimExposureValidation.RunSequence 与 SatSimExposureValidation.RunFlatSequence 分别验证逐帧布局和集中布局，涵盖界面开关、三帧采集和恢复。Python 集成测试加上 `--flat` 可验证集中模式的 CPU 双进程、GPU 单进程和失败帧重试。

单帧按钮回归测试使用 Unity 参数 `-batchmode -nographics -executeMethod SatSimExposureValidation.RunRepeatedSingle`，由测试完成后自行退出，请省略 `-quit`。测试使用当前设备，检查重复点击、重新打开面板、序列进程退出及错误后重试。日志中有两次刻意触发的输入和渲染警告，成功标记为 `Repeated single exposure validation passed.`。
