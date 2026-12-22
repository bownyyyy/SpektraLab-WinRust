# SpektraLab-WinRust · 非官方 Windows 移植

**简体中文** · [English](README.md) · [返回 Fork 首页](../README.zh-CN.md)

用同一张照片，换一卷胶片，再换一种相纸，看看天空的高光和暗部的颜色分别怎么变。这个 Windows 11 暗房用 Rust 和 WGSL 实现，从 RAW 解码到胶片曝光、印相和导出，通过 wgpu 调用 Direct3D 12。

这是个人维护的源码 Fork，参考 [SpektraLab](https://github.com/JamesQiu2005/SpektraLab) 的界面、渲染实现和工作流。胶片模型和 28 份原始配置来自 Andrea Volpato 的 [spektrafilm](https://github.com/andreavolpato/spektrafilm)。上游另有自己的 [Windows 客户端](../README.md#windows-and-linux)。本目录的 Rust 移植未经上游背书。

![Windows 冲洗工作区。左侧为直方图、胶片和相纸选择，右侧为日落时的城市演示场景。](docs/images/develop.zh-CN.png)

*Windows 版离屏截图。场景由程序生成，界面上的文件名和拍摄参数均为演示数据。*

## 从源码运行

需要 Windows 11 x64、支持 Direct3D 12 的显卡、Visual Studio C++ 生成工具和 Windows SDK，以及 Rust 1.95 或更新版本的 MSVC 工具链。请检出整个 Fork，资源脚本会读取上一级的引擎数据。

从 **Fork 根目录** 打开 PowerShell。准备资源时，Python 3.14 可用标准库，Python 3.9–3.13 请先运行 `python -m pip install zstandard`。首次构建还需要 Cargo 下载锁定版本的依赖。

```powershell
cd windows-rust
python scripts/prepare_assets.py
cargo build --locked -p spk-app
.\target\debug\SpektraLab-WinRust.exe
```

准备脚本只读取本地文件。它会核对[来源清单](docs/ASSET_SOURCES.tsv)，把上游资源复制或压缩到 `assets/spektralab/`。更新上游后请再运行一次。若出现 `Unexpected asset contents`，先核对对应的文件和版本。应用运行时需要 `assets/` 和 `src/spektrafilm/data/`，无需启动 Python。

## 第一次冲洗

1. 直接使用内置场景，或在「图库」中新建测试目录，按 `Ctrl+Shift+I` 导入一张照片的副本。
2. 在「冲洗 → 胶片与相纸」里选 Portra 400 和 Portra Endura。保持相纸不变，换成 Gold 200，观察天空和阴影。按 `Y` 对照原图。
3. 在「编辑」中用曲线调整暗部，按 `Ctrl+Z` 撤销。按 `Ctrl+E` 导出 JPEG 到空文件夹，再打开成片核对尺寸和颜色。

内置目录有 121 款拍摄材料和 9 款印相材料。部分组合不可用。HEIF 导出取决于系统编码器。真实 RAW 的画幅、颜色与 HDR 显示仍需分机型和显示设备验证。详见 [Windows 测试范围](WINDOWS_MAC_PARITY.md) 和 [松下 RAW 验收](docs/WINDOWS_PANASONIC_RAW_ACCEPTANCE.md)。

## 本地命令

在 `windows-rust/` 下运行 `.\target\debug\SpektraLab-WinRust.exe cli tools` 查看可用工具。已有 MCP 客户端需要将命令改为 `SpektraLab-WinRust.exe`，可在「设置」里复制新配置。默认命名管道为 `\\.\pipe\SpektraLab-WinRust-Agent-<USERNAME>`。`ROOT`、`BACKEND`、`LOCALE_DIR`、`AGENT_PIPE` 等环境变量优先接受 `SPEKTRALAB_WINRUST_` 前缀，同时兼容旧版的 `SPEKTRALAB_` 前缀。

## 数据和反馈

全新安装使用 `%LOCALAPPDATA%\SpektraLab-WinRust`。如果该目录不存在，且旧版已有 `%LOCALAPPDATA%\SpektraLab\ui_settings.json`，应用将继续使用原目录，保留设置和图库。已用过同名开发版的用户请先备份图库。智能体访问默认关闭，开启后本地工具可以修改图库和导出照片。反馈问题请附复现步骤、系统版本和显卡型号，分享素材前请移除定位、序列号和私人路径。

[参与开发](CONTRIBUTING.md) · [来源、修改与授权](NOTICE.md) · [资源变更记录](CHANGELOG.txt)

Windows 软件采用 [GPL-3.0-or-later](LICENSE)。Andrea Volpato 的 spektrafilm 原始配置及相应 LUT 衍生物采用 [CC BY-SA 4.0](SPEKTRAFILM_LICENSE.txt)。扩展配置和 ICC 文件的来源单列在 [NOTICE.md](NOTICE.md)。本 Fork 使用独立的胶片图标，仓库名保留上游项目名以标明来源。向他人发布构建前，请遵循[上游品牌说明](../README.md#trademark)，使用独立名称和图标。
