//! 81-wavelength spectral setup, `"SPKR"` v1 constants loader, 130-stock profile compiler,
//! `tc_lut` contraction, H&D / DIR / Gumbel curves, CAM16 `C_max` cusp tables, Minilab / DI / SlideHDR,
//! Scene Latitude & Family-A HDR curves, and `SetupCache`.

pub mod cache;
pub mod cam16;
pub mod colour;
pub mod curves;
pub mod di_minilab;
pub mod diffusion;
pub mod edr_tables;
pub mod hanatos;
pub mod latitude_hdr;
pub mod numeric;
pub mod params;
pub mod printing;
pub mod profile;
pub mod spectral;
