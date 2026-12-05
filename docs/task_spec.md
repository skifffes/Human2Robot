# 项目背景

我们正在开展 Human-to-Robot Video Translation 研究，现阶段希望使用已有的开源方法，将单目第一视角 RGB 人类操作视频转换为机器人操作视频。

计划后续复现的主要方法包括：

* Ego2Robot：Inpainting + Robot Rendering
* Mitty：生成式视频转换
* Masquerade：传统 Inpainting + Rendering baseline
* HuRo：灵巧手渲染方案
* RoboTryOn：生成式灵巧手视频转换
* Wan2.1-VACE：通用视频编辑 baseline

当前阶段只负责数据集下载、检查及整理，不安装上述模型，不进行视频转换，不涉及 WAM、VLA 或 TTT。

# 一、硬件环境

目前有三套计算设备：

1. **主要计算服务器**

   * Linux
   * 5 × NVIDIA A40
   * 后续模型推理、数据处理和实验均优先在此服务器进行。
   * 本次数据集也下载到这台服务器。

2. **本地电脑**

   * Windows 11
   * NVIDIA RTX 5060，8 GB VRAM
   * 主要用于开发、SSH 远程控制、查看结果。

3. **备用服务器**

   * RTX 4090，24 GB VRAM
   * 暂时不使用。

如果当前运行环境是 Windows，请通过已有 SSH 配置连接 5×A40 服务器。如果已经运行在目标服务器上，则直接操作。如果无法确定服务器地址或身份，再向我询问必要的信息。

不要将完整数据集先下载到 Windows 本机再传输到服务器。

# 二、目标数据集

需要下载的数据集为 LIBERO-Ego。

参考入口：

* 项目主页：https://libero-ego.github.io/
* GitHub：https://github.com/LIBERO-EGO/LIBERO-Ego
* Hugging Face：https://huggingface.co/datasets/LIBERO-Ego/LIBERO-Ego

请首先核查这些官方入口及最新 README，确认实际可下载的 repo ID、文件结构、数据规模、许可证和下载方法，不要盲目假设上述链接和历史信息仍然准确。

此前调研表明，该数据集包含约 2,000 条人类操作示范，覆盖 LIBERO 的 40 个任务，包含第一视角 RGB 视频及对应的手部和相机信息。具体以实际下载的数据和官方说明为准。

# 三、研究约束

后续实验主要研究 RGB-only Human-to-Robot Video Translation。

正式的 RGB-only 实验中，只允许使用单目 RGB 视频作为视觉输入。

数据集提供的以下信息需要完整保留，但不能默认用于 RGB-only 方法的推理：

* 三维手部关键点
* 手部姿态
* 相机内外参
* 逐帧相机位姿
* 仿真状态
* 其他几何标注

后续可以使用这些信息作为评估参考，或用于单独的 Geometry-assisted 实验组。

允许保留语言任务描述，作为需要文本条件的模型的输入。

# 四、执行任务

## Step 1：检查服务器环境

连接目标服务器后，检查：

* 操作系统及当前用户
* GPU 型号、数量、显存和驱动版本
* CPU 和内存
* 磁盘挂载情况、可用空间及写入权限
* Python、Conda、Git、FFmpeg、FFprobe 是否可用
* Hugging Face 网络连接情况
* 是否已经存在 LIBERO-Ego 数据集，避免重复下载

优先使用容量充足、有写入权限的数据盘。

不要修改系统 CUDA、NVIDIA 驱动或现有研究环境，不要擅自使用 sudo，也不要影响其他用户的任务。

下载数据本身不需要占用 GPU。

## Step 2：建立项目目录

根据服务器实际存储情况选择合适的项目根目录，建议采用以下结构：

```text
Human2Robot/
├── datasets/
│   └── LIBERO-Ego/
│       ├── raw/
│       ├── metadata/
│       └── samples/
├── repositories/
├── checkpoints/
├── configs/
├── scripts/
├── outputs/
├── logs/
└── README.md
```

其中：

* raw：保存官方原始数据，保持原始目录结构。
* metadata：保存生成的数据索引及统计信息。
* samples：保存少量用于后续测试的样例。
* repositories：后续存放各开源方法的代码。
* checkpoints：后续存放模型权重。
* outputs：后续存放机器人视频。
* logs：保存下载和检查日志。

本阶段不下载模型权重，也不需要提前克隆所有模型仓库。

## Step 3：下载完整数据集

优先使用官方推荐的 Hugging Face 下载方式，例如 `hf download` 或 `huggingface_hub.snapshot_download`。

要求：

* 直接下载至 Linux 服务器的数据目录。
* 支持中断恢复和重复执行。
* 保留全部官方数据文件及标注。
* 记录数据集 revision 或 commit SHA。
* 保存下载命令及日志。
* 不修改或重新编码原始视频。
* 避免缓存和目标目录之间不必要的大量重复存储。

如果需要安装下载工具，请优先使用独立的轻量 Python 环境，不要污染现有环境。

如果需要 Hugging Face Token 或其他权限，请提示我提供，不要将凭证写入代码、日志或报告。

## Step 4：数据完整性及结构检查

下载完成后，实际遍历数据目录，检查：

1. 数据集总大小、文件数量、视频数量及标注文件数量。
2. 不同任务类别及每个任务的 episode 数量。
3. 视频分辨率、FPS、编码格式、帧数和持续时间。
4. 视频与 HDF5 等标注文件的对应关系。
5. 标注文件内部的 key、shape、dtype 和坐标系说明。
6. 视频帧数与标注长度是否一致。
7. 是否存在损坏、缺失、重复或无法解码的视频。
8. 是否提供机器人重放代码、机器人参考视频或仿真状态。

使用实际文件统计结果，不要直接复制论文中的数据规模作为检查结果。

若官方提供校验信息，请验证文件完整性。

## Step 5：建立统一的数据索引

编写可重复执行的 Python 脚本：

`scripts/inspect_libero_ego.py`

生成：

* `metadata/dataset_summary.json`
* `metadata/manifest.jsonl`
* `metadata/task_statistics.csv`

每条 episode 的 manifest 尽可能包含：

```json
{
  "episode_id": "...",
  "task_suite": "...",
  "task_name": "...",
  "instruction": "...",
  "video_path": "...",
  "annotation_path": "...",
  "width": 640,
  "height": 480,
  "fps": 62.5,
  "num_frames": 0,
  "duration_seconds": 0,
  "valid": true
}
```

上述字段和数值只是格式示例，必须根据实际文件结构读取。无法确认的字段使用 null 或明确注明缺失，不要编造。

尽量使用相对于数据集根目录的路径，方便后续迁移。

## Step 6：准备小规模测试子集

从完整数据集中选择约 20 条有代表性的 episode，供下一阶段测试视频转换模型。

尽量覆盖：

* 简单抓取与放置
* 不同物体
* 开合抽屉或其他关节物体操作
* 长时序操作
* 不同程度的遮挡
* 不同相机运动幅度

具体选择依据实际任务内容。

在 samples 目录中建立测试样例索引，可以使用软链接避免复制原始数据。

额外生成：

`metadata/smoke_test_20.jsonl`

后续所有视频转换方法优先使用相同的这批视频，保证实验对照公平。

可以抽取少量关键帧制作预览图，方便我在 Windows 本机查看实际视频内容。

暂时不要统一修改分辨率、帧率或视频长度，因为不同模型可能有不同的输入要求。

# 五、最终交付

执行完成后，向我提供一份中文报告，并保存至项目目录中的 `README.md` 或独立的数据准备报告。

报告必须包含：

* 服务器实际硬件及环境信息
* 项目根目录的绝对路径
* 数据集下载状态、来源和版本
* 数据集实际规模及任务分布
* 视频和标注的数据结构
* 完整性检查结果
* 20 条测试样例的位置
* 所有新增脚本及复现命令
* 后续进行 RGB-only 视频转换需要注意的问题
* 尚未解决的问题或阻塞项

不要仅仅给出操作建议，请在具备终端权限的情况下实际执行下载、检查及整理工作。

如果遇到错误，先定位原因并尝试不破坏现有环境的解决方案。如果确实需要我的权限或决策，再向我询问。

完成数据准备后停止，不要擅自进入模型安装、推理或训练阶段。



备注：服务器222.29.51.96 端口 22 用户名lijh   密码<REDACTED>
请在向我交差之前先把这个项目提交到https://github.com/skifffes/Human2Robot，git应该能直接用，如果用不了请从E盘的软件文件夹里寻找。
python和torch本机我都有，无需重新下载。
