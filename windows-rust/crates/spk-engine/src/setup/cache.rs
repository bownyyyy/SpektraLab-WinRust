//! Thread-safe `SetupCache` caching per-film `192x192` `tc_lut`s, per-colourspace `Cam16Setup`s,
//! `MinilabCatalog` `65^3` tables, and `PrintLutLibrary` `33^3` stock-preview LUTs.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use parking_lot::Mutex;
use spk_contracts::blob::SpkrBlob;
use spk_contracts::{AssetLocator, SpkError};

use super::cam16::{
    cam16_setup_for, oklch_setup_for, Cam16Setup, GamutCompressSpec, OklchSetup,
};
use super::colour::Colour;
use super::di_minilab::{MinilabCatalog, MinilabTable, PrintLut, PrintLutLibrary};
use super::hanatos::{build_tc_lut, HanatosSettings};
use super::profile::Profile;

#[derive(Clone, Debug)]
pub struct CachedTcLut {
    pub lut_f64: Arc<Vec<f64>>,
    pub lut_f32: Arc<Vec<f32>>,
    pub side: usize,
}

// These caches are tiny by design: both lookup and promotion scan at most N keys,
// and no copy of a multi-megabyte table is made on a hit. Eviction only releases
// our reference; an in-flight pipeline may still own the data.
#[derive(Debug)]
struct Recent<K, V, const N: usize>(VecDeque<(K, V)>);

impl<K: PartialEq, V, const N: usize> Recent<K, V, N> {
    fn new() -> Self {
        Self(VecDeque::new())
    }

    fn get(&mut self, key: &K) -> Option<&V> {
        let i = self.0.iter().position(|(k, _)| k == key)?;
        if i + 1 != self.0.len() {
            let pair = self.0.remove(i)?;
            self.0.push_back(pair);
        }
        self.0.back().map(|(_, v)| v)
    }

    fn insert(&mut self, key: K, value: V) {
        if let Some(i) = self.0.iter().position(|(k, _)| k == &key) {
            self.0.remove(i);
        } else if self.0.len() == N {
            self.0.pop_front();
        }
        self.0.push_back((key, value));
    }
}

#[derive(Debug, PartialEq, Eq)]
struct TcKey {
    film: String,
    filter: String,
    uv: [u64; 3],
    ir: [u64; 3],
    window: bool,
    surface: bool,
    blur: u64,
    compress: bool,
    knee: [u64; 3],
}

#[derive(Debug)]
struct InnerCache {
    tc_luts: Recent<TcKey, CachedTcLut, 16>, // 16 x 192^2 x 3 x (8+4) = 20.25 MiB
    cam16: HashMap<String, Arc<Cam16Setup>>,
    oklch: HashMap<String, Arc<OklchSetup>>,
    minilab: Recent<String, Option<Arc<MinilabTable>>, 8>, // 8 x 65^3 x 3 x 4 < 26 MiB
    print_luts: HashMap<String, Arc<PrintLut>>,
}

#[derive(Debug)]
pub struct SetupCache {
    locator: AssetLocator,
    minilab_catalog: MinilabCatalog,
    print_lut_lib: PrintLutLibrary,
    inner: Mutex<InnerCache>,
}

impl SetupCache {
    pub fn new(locator: AssetLocator) -> Result<Self, SpkError> {
        let minilab_catalog = MinilabCatalog::open(&locator)?;
        let print_lut_lib = PrintLutLibrary::open(&locator)?;
        Ok(Self {
            locator,
            minilab_catalog,
            print_lut_lib,
            inner: Mutex::new(InnerCache {
                tc_luts: Recent::new(),
                cam16: HashMap::new(),
                oklch: HashMap::new(),
                minilab: Recent::new(),
                print_luts: HashMap::new(),
            }),
        })
    }

    pub fn locator(&self) -> &AssetLocator {
        &self.locator
    }

    pub fn tc_lut(
        &self,
        colour: &Colour,
        blob: &SpkrBlob,
        film: &Profile,
        camera_filter: &str,
        filter_uv: [f64; 3],
        filter_ir: [f64; 3],
        settings: &HanatosSettings,
        compress: &GamutCompressSpec,
        sensitivity: &[f64],
    ) -> Result<CachedTcLut, SpkError> {
        // Decimal rounding previously aliased distinct settings: whichever render
        // warmed the cache first could change the next render's colour.
        let key = TcKey {
            film: film.info.stock.clone(),
            filter: camera_filter.to_owned(),
            uv: filter_uv.map(f64::to_bits),
            ir: filter_ir.map(f64::to_bits),
            window: settings.apply_adaptation_window,
            surface: settings.apply_adaptation_surface,
            blur: settings.spectral_gaussian_blur.to_bits(),
            compress: compress.active,
            knee: compress.knee.map(f64::to_bits),
        };
        if let Some(hit) = self.inner.lock().tc_luts.get(&key).cloned() {
            return Ok(hit);
        }
        let (lut_f64, side) = build_tc_lut(colour, blob, film, settings, compress, sensitivity)?;
        let lut_f32: Vec<f32> = lut_f64.iter().map(|&v| v as f32).collect();
        let entry = CachedTcLut {
            lut_f64: Arc::new(lut_f64),
            lut_f32: Arc::new(lut_f32),
            side,
        };
        self.inner.lock().tc_luts.insert(key, entry.clone());
        Ok(entry)
    }

    pub fn cam16(&self, colour: &Colour, cs_name: &str) -> Result<Arc<Cam16Setup>, SpkError> {
        if let Some(hit) = self.inner.lock().cam16.get(cs_name).cloned() {
            return Ok(hit);
        }
        let baked_dir = self.locator.spektralab_assets_dir().join("luts").join("cam16");
        let setup = cam16_setup_for(colour, cs_name, Some(&baked_dir))?;
        let arc = Arc::new(setup);
        self.inner
            .lock()
            .cam16
            .insert(cs_name.to_owned(), arc.clone());
        Ok(arc)
    }

    pub fn oklch(&self, colour: &Colour, cs_name: &str) -> Result<Arc<OklchSetup>, SpkError> {
        if let Some(hit) = self.inner.lock().oklch.get(cs_name).cloned() {
            return Ok(hit);
        }
        let setup = oklch_setup_for(colour, cs_name)?;
        let arc = Arc::new(setup);
        self.inner
            .lock()
            .oklch
            .insert(cs_name.to_owned(), arc.clone());
        Ok(arc)
    }

    pub fn minilab(
        &self,
        film: &str,
        paper: &str,
        space: &str,
    ) -> Result<Option<Arc<MinilabTable>>, SpkError> {
        let space_key = if space == "sRGB" { "sRGB" } else { "ProPhoto RGB" };
        let key = format!("{film}|{paper}|{space_key}");
        if let Some(hit) = self.inner.lock().minilab.get(&key) {
            return Ok(hit.clone());
        }
        let loaded = self
            .minilab_catalog
            .load(&self.locator, film, paper, space_key)?
            .map(Arc::new);
        self.inner.lock().minilab.insert(key, loaded.clone());
        Ok(loaded)
    }

    pub fn print_lut(&self, blob: &SpkrBlob, stock: &str) -> Result<Arc<PrintLut>, SpkError> {
        if let Some(hit) = self.inner.lock().print_luts.get(stock).cloned() {
            return Ok(hit);
        }
        let lut = Arc::new(self.print_lut_lib.load(blob, stock)?);
        self.inner
            .lock()
            .print_luts
            .insert(stock.to_owned(), lut.clone());
        Ok(lut)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recent_promotes_hits_replaces_duplicates_and_bounds_residency() {
        let mut cache = Recent::<usize, Arc<usize>, 2>::new();
        let first = Arc::new(1);
        cache.insert(1, first.clone());
        cache.insert(2, Arc::new(2));
        assert!(Arc::ptr_eq(cache.get(&1).unwrap(), &first));
        cache.insert(3, Arc::new(3));
        assert!(cache.get(&2).is_none());
        cache.insert(1, Arc::new(10));
        assert_eq!(**cache.get(&1).unwrap(), 10);
        for i in 4..1024 {
            cache.insert(i, Arc::new(i));
        }
        assert_eq!(cache.0.len(), 2);
        assert_eq!(*first, 1); // Evicted data stays valid for any in-flight render.
    }
}
