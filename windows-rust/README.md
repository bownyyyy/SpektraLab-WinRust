# SpektraLab-WinRust for Windows

**English** · [简体中文](README.zh-CN.md) · [Project home](../README.md) · [Contributing](CONTRIBUTING.md)

## Build and launch

Download or clone the full [SpektraLab-WinRust repository](https://github.com/bownyyyy/SpektraLab-WinRust). This directory contains the Windows client. The setup script also reads the stock catalog, print lookup tables and other resources from the rest of the checkout.

| Component | Requirement |
| --- | --- |
| OS and GPU | Windows 11 x64 and a Direct3D 12 GPU |
| Rust | Version 1.95 or newer for `x86_64-pc-windows-msvc` |
| Windows toolchain | Visual Studio C++ Build Tools with the Windows SDK |
| Python | Python 3.14 can use `compression.zstd`. For 3.9–3.13, run `python -m pip install zstandard` first. |

Open PowerShell at the repository root. Skip the first line if you are already in `windows-rust/`.

```powershell
Set-Location .\windows-rust
python scripts/prepare_assets.py
cargo build --release --locked -p spk-app
.\target\release\SpektraLab-WinRust.exe
```

The script checks local files against the [asset inventory](docs/ASSET_SOURCES.tsv) and prepares runtime copies. Run it again after updating the checkout. Cargo downloads any uncached dependencies on the first build.

For subsequent launches, run the EXE directly. The application runs without Python. Keep `windows-rust/assets/` and `windows-rust/src/spektrafilm/data/` in place so it can find the runtime files.

## Import and organize photos

In **Library**, select **＋** at the bottom of the left sidebar.

- **Starting fresh?** Choose **New Catalog…**, then press `Ctrl+Shift+I` to import photos. By default, the catalog references originals in place. Copying them into the catalog uses additional disk space.
- **Opening an existing catalog?** Choose **Open Catalog or Folder…**. If Windows shows the `.spkcatalog` as a directory, use **Link a Folder…** and select the catalog directory itself. The app recognizes the database inside.
- **Keeping two edits?** Select the image and press `F3` to clone the current variant before changing the film or paper. Use `F2` for a fresh variant.

New installations store data in `%LOCALAPPDATA%\SpektraLab-WinRust`. If that folder is absent and `%LOCALAPPDATA%\SpektraLab\ui_settings.json` exists, the app reuses the earlier data directory. Back up existing catalogs before testing a new build.

## Keyboard shortcuts

| Key | Action |
| --- | --- |
| `Y` | Compare the original and the print side by side |
| `C` | Toggle cropping |
| `Ctrl+Alt+H` | Open edit history |
| `Ctrl+Shift+L` | Open the Light Table |
| `Ctrl+E` | Choose the export format, dimensions and destination |
| `Ctrl+,` | Open Settings |

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Python cannot find `zstandard` | Run `python -m pip install zstandard` with the interpreter you use for the setup script. |
| `Unexpected asset contents` | Check that the file and [inventory](docs/ASSET_SOURCES.tsv) come from the same revision. Review local edits before running setup again. |
| Missing assets after moving the EXE | Keep the directory structure above and set `SPEKTRALAB_WINRUST_ROOT` to the `windows-rust/` directory containing both `assets/` and `src/`. |
| HEIF export is unavailable | Check for a compatible Windows encoder. Export a JPEG or 16-bit TIFF to review the image in the meantime. |

RAW cropping, color and HDR display behavior need testing on each camera and display. See [Windows test coverage](WINDOWS_MAC_PARITY.md) and the [Panasonic RAW checks](docs/WINDOWS_PANASONIC_RAW_ACCEPTANCE.md).

## Local automation

Run `.\target\release\SpektraLab-WinRust.exe cli tools` from `windows-rust/` to list available tools. Agent access defaults to off. Enabling access lets local tools modify catalogs and export photos.

For MCP, go to **Settings → General**, enable agent access and copy the MCP configuration. The client starts the server with `SpektraLab-WinRust.exe mcp`. If the EXE is outside `PATH`, enter its full path in the configuration. Keep the desktop app running while using catalog tools.

The default named pipe is `\\.\pipe\SpektraLab-WinRust-Agent-<USERNAME>`. Environment overrides for `ROOT`, `BACKEND`, `LOCALE_DIR` and `AGENT_PIPE` use the `SPEKTRALAB_WINRUST_` prefix first, then fall back to the older `SPEKTRALAB_` prefix.

[Credits and licenses](NOTICE.md) · [Asset changes](CHANGELOG.txt) · [Reporting problems](CONTRIBUTING.md#report-a-problem-or-propose-a-fix)
