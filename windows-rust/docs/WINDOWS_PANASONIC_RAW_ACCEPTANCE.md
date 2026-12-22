# Panasonic RAW：Windows 画幅与 EXIF 验收

这不是 Windows/macOS 整体等价证明。针对 3 个逐文件 CC0、SHA-256 验证的公开样本，Windows 实际跑了 Rust/rawler → GPU 解码，以及 G9 的新建目录、非破坏性裁切和 JPEG 导出；没有打开私人相片或既有图库。

## 三个不同的矩形

坐标均从原始传感器左上角起算，写作 `(left,top) width×height`，右、下边界不包含在内。不要把嵌入 JPEG、品牌标称比例或软件可见区当作相机指定输出。

| 样本 | 传感器阵列，RAW 活动区 | 固定 LibRaw 可见区；左/上边距 | 独立读取的 RAW 相机子框，也等于 LibRaw slot 0 | Windows GPU 实际原生画幅；ISO |
|---|---|---|---|---|
| [3217 · G9 16:9](https://raw.pixls.us/getfile.php/3217/nice/Panasonic%20-%20DC-G9%20-%2016%3A9.RW2) | 5264×3904；(12,8) 5184×3888 | 5208×3904；0/0 | (12,492) 5184×2920 | **5184×2920**；200 |
| [3219 · G9 4:3](https://raw.pixls.us/getfile.php/3219/nice/Panasonic%20-%20DC-G9%20-%204%3A3.RW2) | 5264×3904；(12,8) 5184×3888 | 5208×3904；0/0 | (12,8) 5184×3888 | 5184×3888；200 |
| [4096 · S5 3:2](https://raw.pixls.us/getfile.php/4096/nice/Panasonic%20-%20DC-S5%20-%203%3A2.RW2) | 6072×4016；(12,8) 6000×4000 | 6024×4016；0/0 | (12,8) 6000×4000 | 6000×4000；640 |

三份原始文件的主 IFD 方向均为 1。两份 G9 的曝光为 1/60 s、f/8，S5 为 1/20 s、f/8。SHA-256 由 [PIXLS 逐条原始目录](https://raw.pixls.us/json/getrepository.php) 及本地实际字节交叉核对，均使用 [CC0](https://creativecommons.org/publicdomain/zero/1.0/)：

- 3217：`d14e7823411f247ae3b95df30e68c7cc32f7e1d54b2e10396f406ed985579686`
- 3219：`cfb015a89d7af92306328868e6d87ac7974c427612608016821dfb336e8e3faa`
- 4096：`350f4ad0839383b3e7bcb0feb2dda827fc81e97ab59917df2a1d824bb979234d`

## 为什么修，怎么验证

- **相机裁切**：旧 rawler 的 RW2 分支有活动区时把同一矩形赋给输出裁切，导致 G9 16:9 错出 5184×3888。新路径读取 RAW 首个 IFD 的 0x002f–0x0032（不是预览图），仅在数据完整且矩形落在有效范围内才采用；缺失、重复或无效裁切保留原逻辑。
- **ISO**：三份输入原来都读成空。现优先读有效 ISOSpeed，再回退至有效 ISOSpeedRatings；G9 的导出 JPEG 独立读回也保留 ISO 200。
- **方向**：另建一份公开 G9 的临时衍生件，仅将根 IFD 方向 1 改成 6，不改嵌入 JPEG，**它不是实际拍出的竖片**。修改前元数据显示 6，GPU 仍报 5184×2920；修改后先裁相机框再转为 2920×5184。288×512 代理 RGB 和原 512×288 代理顺时针映射的平均绝对误差约 1.71×10⁻⁷（线性浮点）。不以这个结果推广到其他厂牌。按 RW2/RWL 更新代理缓存标识，无需手动清库。
- **实际应用链路**：独立新目录引用同一 G9 RAW，统一关闭胶片模拟以隔离几何，不加用户裁切。JPEG 原尺寸 5184×2920，长边 648 得 648×365。施加偏心裁切 `x=.51, y=.125, w=.4, h=.5`，撤销并关闭/重新打开，导出与原先 648×365 JPEG 的解码 RGB 逐像素相同；重做、再次关闭/打开，原尺寸导出 2074×1460，缩小导出 648×456。缩小图与目标区域的平均差为 3.198/255，对照错误的左侧区域为 55.167/255；不是仅检查尺寸。所有导出读回相机/ISO/方向均正确，原始 RAW SHA 不变。

## 参考与边界

Mac 依据是 [同一开源提交的 helper](https://github.com/JamesQiu2005/SpektraLab/blob/7c3196a7210d404bb17e4563a4edc4b8acbe1578/engine/raw-helper/main.cpp) 与 [Swift wrapper](https://github.com/JamesQiu2005/SpektraLab/blob/7c3196a7210d404bb17e4563a4edc4b8acbe1578/app/SpektraLab/Sources/Engine/LibRawDecode.swift)，不是外观设计稿。可选 LibRaw 分支传入 `--crop camera`，以首个有效 inset 减去边距并核验是否落在可见区；Swift 还可根据 Core Image 的实际尺寸协调输出。本次在 **Windows MinGW** 自行编译 [同一版本锁](https://github.com/JamesQiu2005/SpektraLab/blob/7c3196a7210d404bb17e4563a4edc4b8acbe1578/engine/third_party/libraw-pin/README.md) 的 LibRaw `42f89c165763272a5482a254c446337f8048e0df`，校验 ZIP 和 227 个源码文件后用 `LibRaw::open_file` 实读上表可见区、边距、slot 0 及 flip。它不是运行 Mac helper 或 Core Image，更不是两端渲染色彩、HDR、EDR 或 UI 像素等价证明。真实竖拍 RAW/WIC 首选路径也不在这次实拍样本验收范围内。

## 从 Windows 仓库根目录复现

```powershell
python -B scripts/fetch_camera_geometry_fixtures.py
python -B scripts/probe_panasonic_reference.py --build-libraw
cargo test --offline -p spk-io --test panasonic_camera_geometry -- --ignored --nocapture --test-threads=1
cargo test --offline -p spk-app --test real_panasonic_crop_workflow -- --ignored --nocapture
cargo test --offline -p spk-io --lib -- --test-threads=1
```

前两步只取公开素材/依赖；第二步需要现有 MinGW g++，不安装软件。普通 spk-io 单元测试本轮 15 通过、3 项既有测试保持忽略；以上定向真实素材测试另计 2+1 通过。原始素材、隔离目录、导出样例、前后日志、机器可读 `source.json` 和 `source-geometry.json` 位于本机忽略的 `target/raw-camera-geometry/`，没有提交或发布。
