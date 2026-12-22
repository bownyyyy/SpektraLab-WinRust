//! Stock catalog (`StockCatalog.json` — 121 filming + 9 printing = 130 stocks),
//! 16 film-edge overscan formats (`overscan_formats.json`), `Supporters.json`, `print_luts.json`, and `paper_grades.json`.

use std::collections::HashMap;
use std::path::Path;
use serde::{Deserialize, Serialize};

use crate::SpkError;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StockEntry {
    pub id: String,
    pub name: String,
    #[serde(rename = "shortName")]
    pub short_name: String,
    pub kind: String,
    pub stage: String,
    #[serde(default)]
    pub r#use: Option<String>,
    #[serde(rename = "type", default)]
    pub stock_type: Option<String>,
    #[serde(rename = "targetPrint", default)]
    pub target_print: Option<String>,
    #[serde(default)]
    pub iso: Option<u32>,
    #[serde(default)]
    pub swatch: Option<String>,
    #[serde(default)]
    pub grain: Option<f64>,
    #[serde(default)]
    pub monochrome: Option<bool>,
}

impl StockEntry {
    pub fn is_filming(&self) -> bool {
        self.stage == "filming"
    }

    pub fn is_printing(&self) -> bool {
        self.stage == "printing"
    }

    pub fn is_slide(&self) -> bool {
        self.stock_type.as_deref() == Some("positive") || self.kind.contains("slide")
    }

    pub fn is_monochrome(&self) -> bool {
        self.monochrome.unwrap_or(false) || self.kind.contains("b&w")
    }

    pub fn is_cine(&self) -> bool {
        self.r#use.as_deref() == Some("cine") || self.kind.contains("cine")
    }
}

#[derive(Clone, Debug, Deserialize)]
struct RawStockCatalog {
    stocks: Vec<StockEntry>,
}

/// Complete 130-entry stock catalog enforcing `PAGES.md` §4 Rules 8 & 9:
/// - Slide films are scanned, never printed.
/// - Silver (B&W) prints only on silver paper (`ilford_multigrade_iv_rc`); colour prints only on colour paper/film.
#[derive(Clone, Debug)]
pub struct StockCatalog {
    stocks: Vec<StockEntry>,
    by_id: HashMap<String, usize>,
}

impl StockCatalog {
    pub fn load_from_file(path: &Path) -> Result<Self, SpkError> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| SpkError::Asset(format!("Cannot read {}: {e}", path.display())))?;
        let raw: RawStockCatalog = serde_json::from_str(&text)
            .map_err(|e| SpkError::Asset(format!("Invalid StockCatalog JSON {}: {e}", path.display())))?;
        let mut by_id = HashMap::with_capacity(raw.stocks.len());
        for (i, s) in raw.stocks.iter().enumerate() {
            by_id.insert(s.id.clone(), i);
        }
        Ok(Self {
            stocks: raw.stocks,
            by_id,
        })
    }

    pub fn all(&self) -> &[StockEntry] {
        &self.stocks
    }

    pub fn get(&self, id: &str) -> Option<&StockEntry> {
        self.by_id.get(id).map(|&i| &self.stocks[i])
    }

    pub fn filming_stocks(&self) -> impl Iterator<Item = &StockEntry> {
        self.stocks.iter().filter(|s| s.is_filming())
    }

    pub fn printing_stocks(&self) -> impl Iterator<Item = &StockEntry> {
        self.stocks.iter().filter(|s| s.is_printing())
    }

    /// Returns `Some(reason)` if `film_id` cannot be optically printed on `paper_id`, or `None` if valid.
    pub fn why_not_printed(&self, film_id: &str, paper_id: &str) -> Option<&'static str> {
        let film = self.get(film_id)?;
        let paper = self.get(paper_id)?;
        if !film.is_filming() || !paper.is_printing() {
            return Some("Invalid film/paper stage pairing.");
        }
        if film.is_slide() {
            return Some("This film is a slide: it is scanned, not printed.");
        }
        if film.is_monochrome() != paper.is_monochrome() {
            if film.is_monochrome() {
                return Some("Black-and-white film prints on black-and-white paper.");
            } else {
                return Some("Colour film prints on colour paper or print film.");
            }
        }
        None
    }

    /// Resolves the recommended default print stock when switching to `film_id` (`None` for slides).
    pub fn default_print_for_film(&self, film_id: &str) -> Option<&str> {
        let film = self.get(film_id)?;
        if film.is_slide() {
            return None;
        }
        if let Some(tp) = film.target_print.as_deref() {
            if self.get(tp).is_some() {
                return Some(tp);
            }
        }
        if film.is_monochrome() {
            Some("ilford_multigrade_iv_rc")
        } else {
            Some("kodak_portra_endura")
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CineGaugeSpec {
    pub adv_err_mm: f64,
    pub aspect: [u32; 2],
    pub at_line: bool,
    pub guided_mm: f64,
    pub hole_across_mm: f64,
    pub hole_along_mm: f64,
    pub hole_edge_mm: f64,
    pub hole_r_mm: f64,
    pub jit: f64,
    pub mech: f64,
    pub neighbours: bool,
    pub perfs: u32,
    pub pitch_mm: f64,
    pub r_max_mm: f64,
    pub r_min_mm: f64,
    pub reg_mm: f64,
    pub rows: u32,
    pub shape: u32,
    pub t_tol_mm: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OverscanFormat {
    pub name: String,
    pub film_mm: f64,
    pub across_mm: f64,
    pub along_mm: f64,
    pub families: String,
    pub perforated: bool,
    #[serde(default)]
    pub cine: Option<CineGaugeSpec>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OverscanCatalog {
    pub formats: Vec<OverscanFormat>,
}

impl OverscanCatalog {
    pub fn load_from_file(path: &Path) -> Result<Self, SpkError> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| SpkError::Asset(format!("Cannot read {}: {e}", path.display())))?;
        serde_json::from_str(&text)
            .map_err(|e| SpkError::Asset(format!("Invalid overscan_formats JSON {}: {e}", path.display())))
    }

    pub fn get(&self, name: &str) -> Option<&OverscanFormat> {
        self.formats.iter().find(|f| f.name == name)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SupporterEntry {
    pub name: String,
}

pub fn load_supporters(path: &Path) -> Result<Vec<SupporterEntry>, SpkError> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| SpkError::Asset(format!("Cannot read {}: {e}", path.display())))?;
    serde_json::from_str(&text)
        .map_err(|e| SpkError::Asset(format!("Invalid Supporters JSON {}: {e}", path.display())))
}
