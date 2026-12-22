# SpektraLab-WinRust · Origin and modifications

This personal fork adds a Windows 11 implementation under `windows-rust/` and links to it from both repository home pages. Windows work began on 6 December 2026. This source snapshot was assembled on 22 December 2026. The Rust port is unofficial. The upstream maintainers have neither released nor endorsed it.

## What the port changes

The port implements a Windows studio, a spectral rendering pipeline, local edits, RAW import, export, SQLite catalogs and local automation. It uses Rust, WGSL, egui, wgpu, Direct3D 12 and Windows APIs. The UI, algorithms and product data draw on the projects below. The fork retains the upstream frontends and their notices. The Windows workspace declares [GPL-3.0-or-later](LICENSE). Preserve the original copyright, license and warranty notices when sharing copies.

## Sources and assets

| Source | How this port uses it |
| --- | --- |
| [SpektraLab by JamesQiu2005 and contributors](https://github.com/JamesQiu2005/SpektraLab/tree/7c3196a7210d404bb17e4563a4edc4b8acbe1578) | Reference implementation, darkroom workflow and interface. The port locally stages the catalog, product data, filter tables, spectral constants, lookup tables, upstream community credits and notices. See the [original modification notice](../license/NOTICE.md). |
| [spektrafilm by Andrea Volpato](https://github.com/andreavolpato/spektrafilm) | The model, [28 original profiles](src/spektrafilm/data/profiles/), neutral print filter table and [five numerical test fixtures](tests/baselines/) came from [revision 3bb2c2d](https://github.com/andreavolpato/spektrafilm/tree/3bb2c2d2801ff68b92019cf1dbcbb133d60832bc). Original profiles and direct derivatives, including the relevant print and minilab LUTs, carry [CC BY-SA 4.0](SPEKTRAFILM_LICENSE.txt). See the [change record](CHANGELOG.txt). |
| [SpektraLab product resources](../engine/resources_product/NOTICE.md) | 102 additional profile entries include independent measurements and an alias. The upstream notice describes their sources and assumptions. The Windows port reads them from the parent checkout. No separate license is asserted here for the collection. |
| [Elle Stone](https://github.com/ellelstone/elles_icc_profiles) | © 2016 Elle Stone. Unmodified `LargeRGB-elle-V4-g10.icc`, [CC BY-SA 3.0 Unported](https://creativecommons.org/licenses/by-sa/3.0/). |
| [Compact ICC Profiles by saucecontrol](https://github.com/saucecontrol/Compact-ICC-Profiles) | Unmodified `sRGB-v4.icc`, `AdobeCompat-v4.icc`, `DisplayP3Compat-v4.icc` and `ProPhoto-v4.icc`. Their embedded copyright fields identify [CC0](https://creativecommons.org/publicdomain/zero/1.0/). |

[ASSET_SOURCES.tsv](docs/ASSET_SOURCES.tsv) maps each file to its source. The 125 staged inputs also match the files in [the fork base](https://github.com/JamesQiu2005/SpektraLab/tree/9eb06d8cedc3edeeb27d9cb3e47f73b101aa342b). Local rows identify the Windows language packs, manifest and original film-frame icon. Tracked rows are spektrafilm inputs. Copy and Zstandard rows identify resources prepared from the parent tree. The Git object IDs refer to the original uncompressed content.

The README images are offscreen captures of the Rust UI using [procedural demo data](crates/spk-app/src/sample_photo.rs). The optional [Panasonic checks](docs/WINDOWS_PANASONIC_RAW_ACCEPTANCE.md) use separately obtained samples. The port adds no camera originals.

## Libraries and naming

Dependencies retain their own copyright and license terms. [Cargo.lock](Cargo.lock) pins the dependency versions. The Rust RAW decoder is [rawler 0.8.0](https://github.com/dnglab/dnglab/tree/ae01bcb2d0f8a74f9dfbb9f7b5c7e315c8e668b7/rawler), licensed under [LGPL-2.1](../vendor/libraw/LICENSE.LGPL). The optional comparison script uses the [LibRaw reference pin](../engine/third_party/libraw-pin/). Upstream notices about bundled Mac helper programs describe the upstream application.

SpektraLab-WinRust is the name of this personal source fork. It has its own film-frame icon. The upstream name refers to the project this port is based on. See [SpektraLab’s trademark guidance](https://github.com/JamesQiu2005/SpektraLab/blob/9eb06d8cedc3edeeb27d9cb3e47f73b101aa342b/README.md#trademark) before distributing any build, including a free download. Film, paper, camera and software names identify their respective products. The names in the upstream supporter list acknowledge the original project’s community.
