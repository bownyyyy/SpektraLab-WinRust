//! Run only with public, per-file CC0/hash-verified originals; never scans photo directories.
//! Expected frames are independently read from the Panasonic RAW root IFD, not extracted JPEGs.
use sha2::{Digest, Sha256};
use spk_contracts::{gpu_types::GpuContext, model::DecodeSettings};
use spk_io::{decode_rawler_to_gpu, ExifMetadata, GpuRawDemosaicRunner};
use std::path::Path;
#[test]
#[ignore = "public PIXLS RAW fixtures and native Windows GPU required"]
fn verified_panasonic_camera_frames_and_exposure() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/raw-camera-geometry");
    let gpu = GpuContext::new_headless().unwrap();
    let dm = GpuRawDemosaicRunner::new();
    let mut obs = vec![];
    for (id, hash, m, w, h, iso, shutter) in [
        (
            "3217",
            "d14e7823411f247ae3b95df30e68c7cc32f7e1d54b2e10396f406ed985579686",
            "DC-G9",
            5184,
            2920,
            200,
            1. / 60.,
        ),
        (
            "3219",
            "cfb015a89d7af92306328868e6d87ac7974c427612608016821dfb336e8e3faa",
            "DC-G9",
            5184,
            3888,
            200,
            1. / 60.,
        ),
        (
            "4096",
            "350f4ad0839383b3e7bcb0feb2dda827fc81e97ab59917df2a1d824bb979234d",
            "DC-S5",
            6000,
            4000,
            640,
            1. / 20.,
        ),
    ] {
        let path = root.join(format!("{id}.RW2"));
        let hash_file = || format!("{:x}", Sha256::digest(std::fs::read(&path).unwrap()));
        assert_eq!(hash_file(), hash);
        let raw = rawler::decode_file(&path).unwrap();
        println!(
            "{id} mosaic={}x{}, rawler active={:?} reported crop={:?} orientation={:?}",
            raw.width, raw.height, raw.active_area, raw.crop_area, raw.orientation
        );
        drop(raw);
        let ex = ExifMetadata::read_from_path(&path);
        let dec =
            decode_rawler_to_gpu(&gpu, &dm, &path, &DecodeSettings::default(), Some(512)).unwrap();
        println!("{id}: native={}x{}, proxy={}x{}, EXIF {:?}/{:?}, ISO {:?}, exposure {:?}, aperture {:?}, orientation {}",dec.native_width,dec.native_height,dec.linear_prophoto.width,dec.linear_prophoto.height,ex.camera_make,ex.camera_model,ex.iso,ex.shutter_seconds,ex.aperture_f,ex.orientation);
        assert_eq!(hash_file(), hash);
        obs.push((
            id,
            (
                dec.native_width,
                dec.native_height,
                dec.is_raw,
                ex.camera_model,
                ex.orientation,
                ex.iso,
                ex.shutter_seconds.map(|v| (1. / v).round() as u32),
            ),
            (
                w,
                h,
                true,
                Some(m.to_owned()),
                1,
                Some(iso),
                Some((1_f64 / shutter).round() as u32),
            ),
        ));
    }
    for (id, got, want) in obs {
        assert_eq!(got, want, "native Windows {id}");
    }
}
/// A synthetic orientation-tag variant of the CC0 file, not a genuine portrait capture.
/// Only the primary raw IFD tag is changed in a scratch copy; its preview JPEG is deliberately unchanged.
#[test]
#[ignore = "public CC0 source + native GPU required"]
fn sensor_inset_precedes_uprighting_and_embedded_jpeg_is_not_oracle() {
    use std::fs::File;
    use std::io::{Read, Seek, SeekFrom, Write};
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/raw-camera-geometry/3217.RW2");
    let bytes = std::fs::read(&p).unwrap();
    let hash = format!("{:x}", Sha256::digest(&bytes));
    assert_eq!(
        hash,
        "d14e7823411f247ae3b95df30e68c7cc32f7e1d54b2e10396f406ed985579686"
    );
    let tmp = tempfile::tempdir().unwrap();
    let rotated = tmp.path().join("orientation6.RW2");
    std::fs::write(&rotated, bytes).unwrap();
    {
        let mut f = File::options()
            .read(true)
            .write(true)
            .open(&rotated)
            .unwrap();
        let mut hdr = [0; 8];
        f.read_exact(&mut hdr).unwrap();
        assert_eq!(&hdr[..4], b"II\x55\0");
        let at = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as u64;
        f.seek(SeekFrom::Start(at)).unwrap();
        let mut count = [0u8; 2];
        f.read_exact(&mut count).unwrap();
        let mut patched = 0;
        for _ in 0..u16::from_le_bytes(count) {
            let mut entry = [0u8; 12];
            f.read_exact(&mut entry).unwrap();
            if u16::from_le_bytes([entry[0], entry[1]]) == 274 {
                assert_eq!(&entry[2..10], &[3, 0, 1, 0, 0, 0, 1, 0]);
                f.seek(SeekFrom::Current(-4)).unwrap();
                f.write_all(&[6, 0, 0, 0]).unwrap();
                patched += 1;
            }
        }
        assert_eq!(patched, 1);
    }
    let gpu = GpuContext::new_headless().unwrap();
    let dm = GpuRawDemosaicRunner::new();
    let dec = |path: &Path| {
        decode_rawler_to_gpu(&gpu, &dm, path, &DecodeSettings::default(), Some(512)).unwrap()
    };
    let normal = dec(&p);
    let turn = dec(&rotated);
    let ex = ExifMetadata::read_from_path(&rotated);
    println!(
        "synthetic primary-IFD orientation={} yielded {}x{}, proxy {}x{}",
        ex.orientation,
        turn.native_width,
        turn.native_height,
        turn.linear_prophoto.width,
        turn.linear_prophoto.height
    );
    assert_eq!(ex.orientation, 6);
    assert_eq!((turn.native_width, turn.native_height), (2920, 5184));
    let (w, h) = (
        normal.linear_prophoto.width as usize,
        normal.linear_prophoto.height as usize,
    );
    assert_eq!(
        (
            turn.linear_prophoto.width as usize,
            turn.linear_prophoto.height as usize
        ),
        (h, w)
    );
    let a = spk_io::readback_rgba16f_bytes(&gpu, &normal.linear_prophoto).unwrap();
    let b = spk_io::readback_rgba16f_bytes(&gpu, &turn.linear_prophoto).unwrap();
    let mut sum = 0.;
    let mut n = 0;
    for y in (2..h - 2).step_by(3) {
        for x in (2..w - 2).step_by(3) {
            for c in 0..3 {
                let i = (y * w + x) * 8 + c * 2;
                let j = (x * h + (h - 1 - y)) * 8 + c * 2;
                let val = |v: &[u8], k: usize| half::f16::from_le_bytes([v[k], v[k + 1]]).to_f32();
                sum += (val(&a, i) - val(&b, j)).abs();
                n += 1;
            }
        }
    }
    let avg = sum / n as f32;
    println!("rotation 6 vs requested clockwise mapping pixel MAE={avg}");
    assert!(avg < 0.003);
    assert_eq!(
        format!("{:x}", Sha256::digest(std::fs::read(&p).unwrap())),
        hash
    );
}
