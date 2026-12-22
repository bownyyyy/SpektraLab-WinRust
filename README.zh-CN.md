<h1 align="center">
  <img src="windows-rust/assets/spektralab/icons/winrust.png" width="72" height="72" alt=""><br>
  SpektraLab-WinRust
</h1>

<p align="center">
  <strong>简体中文</strong> · <a href="README.md">English</a> · <a href="windows-rust/README.zh-CN.md">安装与使用</a> · <a href="windows-rust/CONTRIBUTING.md">参与开发</a>
</p>

**Windows 11 上的光谱胶片暗房。** 导入一张 RAW，选好胶片和相纸，调节曝光，再把印相效果与原图并排比较。你可以保留同一张照片的多个版本，分别尝试不同的冲洗方案。

这是 SpektraLab 的非官方 Windows 移植版。[Windows 客户端](windows-rust/) 使用 Rust 和 WGSL 编写，通过 wgpu 调用 Direct3D 12。当前提供源码，需在本机编译。

![Windows 冲洗界面。左侧是直方图、胶片和相纸选择，右侧是日落时的城市天际线。](windows-rust/docs/images/develop.zh-CN.png)

*内置演示场景由程序生成。首次打开即可试用，无需导入私人照片。*

## 第一次冲洗

1. **挑胶片。** 在「冲洗 → 胶片与相纸」里选择 Portra 400 和 Portra Endura。保持相纸不变，把胶片换成 Gold 200，观察天空的高光和水面的暗部。
2. **看差异。** 按 `Y` 并排查看原图和冲洗结果。进入「编辑」，用曲线提亮暗部，或用蒙版只调整局部。按 `Ctrl+Z` 撤销。
3. **导出成片。** 按 `Ctrl+E` 选择 JPEG、PNG 或 16 位 TIFF。HEIF 导出需要兼容的 Windows 编码器。

引擎在 81 个波长上模拟胶片曝光与印相。内置目录包含 121 款拍摄胶片和 9 款印相材料，可选搭配取决于胶片类型。界面支持简体中文、繁体中文、英语和日语。

## 从源码运行

需要 Windows 11 x64、支持 Direct3D 12 的显卡、Git、Rust 1.95 或更高版本的 MSVC 工具链、Visual Studio C++ 生成工具和 Windows SDK。资源准备脚本可使用 Python 3.14 自带的 Zstandard 模块。使用 Python 3.9–3.13 时，先运行 `python -m pip install zstandard`。

在 PowerShell 中执行以下命令。请保留完整仓库，准备脚本需要读取 `windows-rust/` 以外的资源。

```powershell
git clone --depth 1 https://github.com/bownyyyy/SpektraLab-WinRust.git
Set-Location .\SpektraLab-WinRust\windows-rust
python scripts/prepare_assets.py
cargo run --release --locked -p spk-app
```

已经下载源码？从[编译指南](windows-rust/README.zh-CN.md)开始，里面也说明了如何打开已有图库、排查资源错误和配置本地自动化。

## 项目来源与许可

本项目独立维护，参考了 JamesQiu2005 及贡献者开发的 [SpektraLab](https://github.com/JamesQiu2005/SpektraLab) 的界面、工作流和渲染实现。光谱模型和 28 份原始配置来自 Andrea Volpato 的 [spektrafilm](https://github.com/andreavolpato/spektrafilm)。

Windows 软件采用 [GPL-3.0-or-later](windows-rust/LICENSE)。spektrafilm 的原始胶片、相纸配置及其直接衍生的 LUT 采用 [CC BY-SA 4.0](windows-rust/SPEKTRAFILM_LICENSE.txt)。扩展配置、ICC 文件和其他组件的来源见[署名与许可说明](windows-rust/NOTICE.md)。
