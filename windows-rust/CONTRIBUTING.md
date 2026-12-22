# Contributing to the Windows Rust port

Keep Windows-specific changes in `windows-rust/`. Start from the [build guide](README.md) and run the commands below there. Use a disposable catalog and photos you can share.

## Where to work

| Area | Code |
| --- | --- |
| Studio, shortcuts, import and export controls | [spk-app](crates/spk-app/) |
| Shared parameters, asset lookup and language packs | [spk-contracts](crates/spk-contracts/) · [translations](assets/spektralab/i18n/) |
| Film exposure, printing and GPU passes | [spk-engine](crates/spk-engine/) |
| RAW, color management and image formats | [spk-io](crates/spk-io/) |
| Curves, local masks and retouching | [spk-grading](crates/spk-grading/) |
| Catalogs, history and named-pipe tools | [spk-storage](crates/spk-storage/) |

## Verify a change

```powershell
python scripts/prepare_assets.py
cargo test --locked -p spk-contracts
cargo test --workspace --locked -- --test-threads=1
cargo run --locked -p spk-app -- i18n audit zh-Hans --strict
```

The regular suite uses Windows, a native GPU and local named pipes. Optional RAW tests need separately verified sample files. Follow the [camera test notes](docs/WINDOWS_PANASONIC_RAW_ACCEPTANCE.md) for those. The [comparison checklist](WINDOWS_MAC_PARITY.md) distinguishes a Windows regression test from a side-by-side check on Mac hardware.

For a visual change, describe the view, language and display scale. You can capture an isolated demo without opening a personal catalog.

```powershell
cargo run --locked -p spk-app -- --capture-screenshots .\screenshots --lang en
```

## Report a problem or propose a fix

Include the revision, Windows version, GPU and driver, the smallest reproduction, expected result and actual result. For color issues, give the camera, input profile, film, paper and output settings. For a patch, list tests run and any checks that need specific hardware. Keep reports about this implementation with this fork.

Review all attachments for personal data. Remove private paths, camera serials, GPS and faces that you lack permission to share. Use generated images or link to an authorized sample. Keep catalogs, original RAWs, settings, credentials, private keys and build output out of commits. Send sensitive security details through a private maintainer channel when available.

## Data changes

Generated files under `assets/spektralab/` are local copies, apart from the language packs, Windows manifest and WinRust icons. Update the source and [inventory](docs/ASSET_SOURCES.tsv) together when changing an input. Review the original terms, preserve attribution, identify modifications and record profile or LUT changes in [CHANGELOG.txt](CHANGELOG.txt). See [NOTICE.md](NOTICE.md).
