# SpektraLab-WinRust · Unofficial Windows port

**English** · [简体中文](README.zh-CN.md) · [Fork home](../README.md)

Start with one frame, keep the paper fixed and change the film. Watch how the sky rolls into the highlights and how the shadows shift. This Windows 11 darkroom runs the film and print simulation on the GPU using Rust, WGSL, wgpu and Direct3D 12.

This personal source fork follows the interface, rendering implementation and workflow of [SpektraLab](https://github.com/JamesQiu2005/SpektraLab). The film model and 28 original profiles come from Andrea Volpato’s [spektrafilm](https://github.com/andreavolpato/spektrafilm). The upstream team maintains [its own Windows clients](../README.md#windows-and-linux). This Rust port is independently maintained and has no upstream endorsement.

![The Windows Develop view with the histogram, film and paper controls, and a generated sunset skyline.](docs/images/develop.en.png)

*Offscreen capture of the Windows UI. The scene, filename and camera readings are synthetic.*

## Build from source

Use Windows 11 x64, a Direct3D 12 GPU, Visual Studio C++ Build Tools with the Windows SDK and Rust 1.95 or newer for `x86_64-pc-windows-msvc`. Check out the entire fork so the setup script can read its engine resources.

Open PowerShell at the **fork root**. Python 3.14 includes Zstandard support. With Python 3.9–3.13, run `python -m pip install zstandard` first. Cargo downloads locked dependencies on the first build unless cached.

```powershell
cd windows-rust
python scripts/prepare_assets.py
cargo build --locked -p spk-app
.\target\debug\SpektraLab-WinRust.exe
```

The script checks the [asset inventory](docs/ASSET_SOURCES.tsv) and copies or compresses files locally into `assets/spektralab/`. Run it again after updating the fork. If it reports `Unexpected asset contents`, check the indicated source file and revision before rebuilding. The running application reads both `assets/` and `src/spektrafilm/data/` from disk. Python is only a setup and test tool.

## Develop a first image

1. Use the built-in scene or create a disposable catalog in **Library** and press `Ctrl+Shift+I` to import a copy of a photo.
2. In **Develop → Film & Paper**, choose Portra 400 and Portra Endura. Switch to Gold 200 while keeping the paper fixed. Press `Y` to compare against the original.
3. In **Edit**, adjust a curve and undo with `Ctrl+Z`. Press `Ctrl+E` to export a JPEG to an empty folder. Reopen the file and check its dimensions and color.

The catalog contains 121 camera stocks and 9 print stocks. Some pairings are unavailable. HEIF export depends on Windows codecs. RAW geometry, color and HDR display results need verification per camera and display. See [Windows validation coverage](WINDOWS_MAC_PARITY.md) and [Panasonic RAW checks](docs/WINDOWS_PANASONIC_RAW_ACCEPTANCE.md).

## Local commands

From `windows-rust/`, run `.\target\debug\SpektraLab-WinRust.exe cli tools` to inspect the available tools. The `mcp` subcommand connects over the local named pipe. To use an existing MCP client, update the command to `SpektraLab-WinRust.exe` and copy the new configuration from Settings. The default pipe is `\\.\pipe\SpektraLab-WinRust-Agent-<USERNAME>`. The port accepts `SPEKTRALAB_WINRUST_` environment overrides before their original `SPEKTRALAB_` equivalents, including `ROOT`, `BACKEND`, `LOCALE_DIR` and `AGENT_PIPE`.

## Local data and feedback

New installations use `%LOCALAPPDATA%\SpektraLab-WinRust`. When that folder is absent and `%LOCALAPPDATA%\SpektraLab\ui_settings.json` exists, the port reuses the earlier Windows data folder in place. Back up existing catalogs before testing. Agent access defaults to off. Enabling it allows local tools to change catalogs and export images. When reporting issues, include reproduction steps, OS version and GPU. Strip locations, serial numbers and private paths from attachments.

[Contributing](CONTRIBUTING.md) · [Origins and notices](NOTICE.md) · [Asset changes](CHANGELOG.txt)

Windows software is [GPL-3.0-or-later](LICENSE). Andrea Volpato’s original spektrafilm profiles and their direct LUT derivatives are [CC BY-SA 4.0](SPEKTRAFILM_LICENSE.txt). See [NOTICE.md](NOTICE.md) for product profiles and ICC credits. The fork uses its own film-frame icon. The repository name identifies the upstream project. Follow the [upstream trademark guidance](../README.md#trademark) and use a distinct name and icon before distributing builds to others.
