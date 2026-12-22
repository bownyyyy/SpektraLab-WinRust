# SpektraLab-WinRust 使用指南

**简体中文** · [English](README.md) · [项目首页](../README.zh-CN.md) · [参与开发](CONTRIBUTING.md)

## 编译与启动

请下载或克隆整个 [SpektraLab-WinRust](https://github.com/bownyyyy/SpektraLab-WinRust) 仓库。这个目录包含 Windows 客户端，胶片目录、印相查找表等资源则由准备脚本从仓库的其他目录读取。

| 环境 | 要求 |
| --- | --- |
| 系统和显卡 | Windows 11 x64，支持 Direct3D 12 的显卡 |
| Rust | 1.95 或更高版本，目标为 `x86_64-pc-windows-msvc` |
| Windows 工具链 | Visual Studio C++ 生成工具与 Windows SDK |
| Python | 3.14 可用内置的 `compression.zstd`。3.9–3.13 请先运行 `python -m pip install zstandard` |

在仓库根目录打开 PowerShell。如果已经位于 `windows-rust/`，跳过第一行。

```powershell
Set-Location .\windows-rust
python scripts/prepare_assets.py
cargo build --release --locked -p spk-app
.\target\release\SpektraLab-WinRust.exe
```

脚本会按照[资源清单](docs/ASSET_SOURCES.tsv)校验本地文件，生成运行所需的副本。更新仓库后可再次执行。首次编译时 Cargo 会下载尚未缓存的依赖。

再次启动时可以直接运行上面的 EXE。应用运行时不需要 Python，但需要 `windows-rust/assets/` 和 `windows-rust/src/spektrafilm/data/`，请保留这两处目录。

## 导入和管理照片

在「图库」左侧栏底部点击 **＋**。

- **首次使用**可选择「新建目录…」，再按 `Ctrl+Shift+I` 导入照片。默认按原路径引用文件。选择复制模式会额外占用磁盘空间。
- **已有图库**可选择「打开目录或文件夹…」。如果 `.spkcatalog` 在 Windows 中显示为文件夹，请选「关联文件夹…」，直接选中该目录。应用会识别其中的图库数据库。
- **想保留两种冲洗结果**时，选中照片后按 `F3` 克隆当前变体，再更换胶片或相纸。`F2` 用于新建变体。

新安装默认使用 `%LOCALAPPDATA%\SpektraLab-WinRust`。若该目录不存在且旧版已有 `%LOCALAPPDATA%\SpektraLab\ui_settings.json`，应用会继续使用旧数据目录。用已有图库试用新版本前，请先备份。

## 常用快捷键

| 按键 | 操作 |
| --- | --- |
| `Y` | 并排对照原图和冲洗结果 |
| `C` | 进入或退出裁切 |
| `Ctrl+Alt+H` | 查看编辑历史 |
| `Ctrl+Shift+L` | 打开观片台 |
| `Ctrl+E` | 选择导出格式、尺寸和目标文件夹 |
| `Ctrl+,` | 打开设置 |

## 常见问题

| 现象 | 处理方式 |
| --- | --- |
| 找不到 `zstandard` 模块 | 用运行脚本的同一个 Python 执行 `python -m pip install zstandard`。 |
| 出现 `Unexpected asset contents` | 核对报错文件和[资源清单](docs/ASSET_SOURCES.tsv)是否来自同一提交，确认本地修改后再重新准备资源。 |
| 移动 EXE 后找不到资源 | 保留上面的目录结构，将环境变量 `SPEKTRALAB_WINRUST_ROOT` 指向包含 `assets/` 和 `src/` 的 `windows-rust/` 目录。 |
| HEIF 导出不可用 | 检查 Windows 是否有兼容的编码器。也可以先用 JPEG 或 16 位 TIFF 核对画面。 |

不同相机的 RAW 裁切、颜色和 HDR 显示需要分别验证。可查阅 [Windows 测试范围](WINDOWS_MAC_PARITY.md)和[松下 RAW 验收记录](docs/WINDOWS_PANASONIC_RAW_ACCEPTANCE.md)。

## 本地自动化

在 `windows-rust/` 下运行 `.\target\release\SpektraLab-WinRust.exe cli tools` 查看可用工具。智能体访问默认关闭。开启后，本地工具可以修改图库和导出照片。

如需使用 MCP，打开「设置 → 通用」，允许智能体访问并复制 MCP 配置。客户端使用 `SpektraLab-WinRust.exe mcp` 启动服务。若程序不在 `PATH` 中，请在配置中填写 EXE 的完整路径。调用图库工具时需要保持桌面应用运行。

默认命名管道为 `\\.\pipe\SpektraLab-WinRust-Agent-<USERNAME>`。`ROOT`、`BACKEND`、`LOCALE_DIR`、`AGENT_PIPE` 等环境变量优先使用 `SPEKTRALAB_WINRUST_` 前缀，兼容旧版 `SPEKTRALAB_` 前缀。

[来源和许可](NOTICE.md) · [资源变更](CHANGELOG.txt) · [反馈问题](CONTRIBUTING.md#report-a-problem-or-propose-a-fix)
