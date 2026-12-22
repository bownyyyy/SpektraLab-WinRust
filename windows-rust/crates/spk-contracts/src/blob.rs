//! Reader for `spektralab_constants.bin` (`"SPKR"` v1 binary container, `engine/src/core/blob.cpp`).

use std::collections::HashMap;
use std::io::Read;
use std::path::Path;

use crate::SpkError;

pub const SPKR_MAGIC: [u8; 4] = *b"SPKR";
pub const SPKR_VERSION: u32 = 1;
pub const SPKR_NAME_LEN: usize = 64;
pub const SPKR_ENTRY_SIZE: usize = SPKR_NAME_LEN + 4 * 6 + 8 * 2; // 104 bytes

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlobDType {
    Float64 = 0,
    Float32 = 1,
    Float16 = 2,
    Int32 = 3,
    UInt8 = 4,
}

impl BlobDType {
    pub fn from_tag(tag: u32) -> Result<Self, SpkError> {
        match tag {
            0 => Ok(Self::Float64),
            1 => Ok(Self::Float32),
            2 => Ok(Self::Float16),
            3 => Ok(Self::Int32),
            4 => Ok(Self::UInt8),
            other => Err(SpkError::Asset(format!("Unknown SPKR dtype tag {other}"))),
        }
    }

    pub fn elem_bytes(self) -> usize {
        match self {
            Self::Float64 => 8,
            Self::Float32 | Self::Int32 => 4,
            Self::Float16 => 2,
            Self::UInt8 => 1,
        }
    }
}

#[derive(Clone, Debug)]
pub struct BlobEntry {
    pub name: String,
    pub dtype: BlobDType,
    pub ndim: u32,
    pub dims: [u32; 4],
    pub offset: usize,
    pub nbytes: usize,
}

impl BlobEntry {
    pub fn element_count(&self) -> usize {
        if self.ndim == 0 {
            return 0;
        }
        (0..self.ndim.min(4) as usize)
            .map(|i| self.dims[i] as usize)
            .product()
    }
}

/// Parsed `"SPKR"` v1 constants archive holding all 71 baked engine tables
/// (including the 8 x `33^3` `print_lut/*` & `print_lut_axes/*` arrays, `hanatos/spectra_lut`, `spectral/wavelengths`, `filters/*`, and `colour/*`).
#[derive(Clone, Debug)]
pub struct SpkrBlob {
    raw: Vec<u8>,
    entries: Vec<BlobEntry>,
    index: HashMap<String, usize>,
}

impl SpkrBlob {
    /// Parses an uncompressed `"SPKR"` v1 byte buffer.
    pub fn from_bytes(raw: Vec<u8>) -> Result<Self, SpkError> {
        if raw.len() < 16 {
            return Err(SpkError::Asset("SPKR blob shorter than 16-byte header".into()));
        }
        if raw[0..4] != SPKR_MAGIC {
            return Err(SpkError::Asset("Invalid magic: expected 'SPKR'".into()));
        }
        let version = u32::from_le_bytes(raw[4..8].try_into().unwrap());
        let count = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
        if version != SPKR_VERSION {
            return Err(SpkError::Asset(format!(
                "Unsupported SPKR blob version {version}, expected {SPKR_VERSION}"
            )));
        }
        let table_end = 16usize
            .checked_add(count.checked_mul(SPKR_ENTRY_SIZE).ok_or_else(|| SpkError::Asset("SPKR count overflow".into()))?)
            .ok_or_else(|| SpkError::Asset("SPKR table offset overflow".into()))?;
        if table_end > raw.len() {
            return Err(SpkError::Asset("Truncated SPKR entry table".into()));
        }

        let mut entries = Vec::with_capacity(count);
        let mut index = HashMap::with_capacity(count);
        for i in 0..count {
            let p = 16 + i * SPKR_ENTRY_SIZE;
            let name_bytes = &raw[p..p + SPKR_NAME_LEN];
            let nul_pos = name_bytes.iter().position(|&b| b == 0).unwrap_or(SPKR_NAME_LEN);
            let name = std::str::from_utf8(&name_bytes[..nul_pos])
                .map_err(|e| SpkError::Asset(format!("Invalid UTF-8 entry name at {i}: {e}")))?
                .to_owned();

            let dtype_tag = u32::from_le_bytes(raw[p + 64..p + 68].try_into().unwrap());
            let dtype = BlobDType::from_tag(dtype_tag)?;
            let ndim = u32::from_le_bytes(raw[p + 68..p + 72].try_into().unwrap());
            let mut dims = [0u32; 4];
            for d in 0..4 {
                dims[d] = u32::from_le_bytes(raw[p + 72 + d * 4..p + 76 + d * 4].try_into().unwrap());
            }
            let offset = u64::from_le_bytes(raw[p + 88..p + 96].try_into().unwrap()) as usize;
            let nbytes = u64::from_le_bytes(raw[p + 96..p + 104].try_into().unwrap()) as usize;
            if offset.saturating_add(nbytes) > raw.len() {
                return Err(SpkError::Asset(format!("SPKR entry '{name}' exceeds file bounds")));
            }
            let entry = BlobEntry {
                name: name.clone(),
                dtype,
                ndim,
                dims,
                offset,
                nbytes,
            };
            if entry.nbytes != entry.element_count() * dtype.elem_bytes() {
                return Err(SpkError::Asset(format!(
                    "SPKR entry '{name}' byte count {} != shape*dtype",
                    entry.nbytes
                )));
            }
            index.insert(name, i);
            entries.push(entry);
        }

        Ok(Self { raw, entries, index })
    }

    /// Loads either a `.zst` compressed or raw `.bin` `"SPKR"` v1 file using pure-Rust `ruzstd`.
    pub fn open_file(path: &Path) -> Result<Self, SpkError> {
        let file_bytes = std::fs::read(path)
            .map_err(|e| SpkError::Asset(format!("Cannot read {}: {e}", path.display())))?;
        let is_zst = path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("zst"))
            || (file_bytes.len() >= 4 && file_bytes[0..4] == [0x28, 0xB5, 0x2F, 0xFD]);
        if is_zst {
            let mut cursor = std::io::Cursor::new(&file_bytes);
            let mut decoder = ruzstd::decoding::StreamingDecoder::new(&mut cursor)
                .map_err(|e| SpkError::Asset(format!("Zstd init failed on {}: {e}", path.display())))?;
            let mut out = Vec::with_capacity(9_500_000);
            decoder
                .read_to_end(&mut out)
                .map_err(|e| SpkError::Asset(format!("Zstd decode failed on {}: {e}", path.display())))?;
            Self::from_bytes(out)
        } else {
            Self::from_bytes(file_bytes)
        }
    }

    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    pub fn entries(&self) -> &[BlobEntry] {
        &self.entries
    }

    pub fn find(&self, name: &str) -> Option<&BlobEntry> {
        self.index.get(name).map(|&idx| &self.entries[idx])
    }

    /// Reads any entry converted losslessly to `f64` (matching `Blob::get` in `blob.cpp`, including IEEE-754 half subnormals).
    pub fn get_f64(&self, name: &str) -> Result<(Vec<f64>, [u32; 4], u32), SpkError> {
        let e = self
            .find(name)
            .ok_or_else(|| SpkError::Asset(format!("Missing SPKR constant '{name}'")))?;
        let n = e.element_count();
        let src = &self.raw[e.offset..e.offset + e.nbytes];
        let mut out = Vec::with_capacity(n);
        match e.dtype {
            BlobDType::Float64 => {
                for chunk in src.chunks_exact(8) {
                    out.push(f64::from_le_bytes(chunk.try_into().unwrap()));
                }
            }
            BlobDType::Float32 => {
                for chunk in src.chunks_exact(4) {
                    out.push(f32::from_le_bytes(chunk.try_into().unwrap()) as f64);
                }
            }
            BlobDType::Float16 => {
                for chunk in src.chunks_exact(2) {
                    let bits = u16::from_le_bytes(chunk.try_into().unwrap());
                    out.push(half_to_f64(bits));
                }
            }
            BlobDType::Int32 => {
                for chunk in src.chunks_exact(4) {
                    out.push(i32::from_le_bytes(chunk.try_into().unwrap()) as f64);
                }
            }
            BlobDType::UInt8 => {
                for &b in src {
                    out.push(b as f64);
                }
            }
        }
        Ok((out, e.dims, e.ndim))
    }

    /// Reads an entry directly as `f32` values for GPU upload (e.g. `print_lut/<stock>`)
    /// without allocating a transient `Vec<f64>`.
    pub fn get_f32(&self, name: &str) -> Result<(Vec<f32>, [u32; 4], u32), SpkError> {
        let e = self
            .find(name)
            .ok_or_else(|| SpkError::Asset(format!("Missing SPKR constant '{name}'")))?;
        let n = e.element_count();
        let src = &self.raw[e.offset..e.offset + e.nbytes];
        let mut out = Vec::with_capacity(n);
        match e.dtype {
            BlobDType::Float32 => {
                for chunk in src.chunks_exact(4) {
                    out.push(f32::from_le_bytes(chunk.try_into().unwrap()));
                }
            }
            BlobDType::Float64 => {
                for chunk in src.chunks_exact(8) {
                    out.push(f64::from_le_bytes(chunk.try_into().unwrap()) as f32);
                }
            }
            BlobDType::Float16 => {
                for chunk in src.chunks_exact(2) {
                    let bits = u16::from_le_bytes(chunk.try_into().unwrap());
                    out.push(half::f16::from_bits(bits).to_f32());
                }
            }
            BlobDType::Int32 => {
                for chunk in src.chunks_exact(4) {
                    out.push(i32::from_le_bytes(chunk.try_into().unwrap()) as f32);
                }
            }
            BlobDType::UInt8 => {
                for &b in src {
                    out.push(b as f32);
                }
            }
        }
        Ok((out, e.dims, e.ndim))
    }
}

/// Exact port of `blob.cpp::half_to_double` handling subnormals (`2^-24`) and IEEE specials.
#[inline]
pub fn half_to_f64(h: u16) -> f64 {
    let sign = (h >> 15) & 1;
    let exp = ((h >> 10) & 0x1F) as i32;
    let man = (h & 0x03FF) as u32;
    let val = if exp == 0 {
        if man == 0 {
            0.0
        } else {
            (man as f64) * 5.9604644775390625e-8 // 2^-24
        }
    } else if exp == 31 {
        if man == 0 {
            f64::INFINITY
        } else {
            f64::NAN
        }
    } else {
        let e = exp - 15;
        (1.0 + (man as f64) / 1024.0) * 2.0f64.powi(e)
    };
    if sign != 0 { -val } else { val }
}
