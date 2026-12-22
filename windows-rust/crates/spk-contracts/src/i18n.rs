//! Dynamic BCP-47 localization store (`en`, `zh-Hans`, `zh-Hant`, `ja` built-in + external `.json`
//! locale packs), Win32 OS display-language detection, multi-stage fallback chains, CLDR cardinal
//! plurals, named/positional formatters, and coverage auditing.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use serde_json::{Map as JsonMap, Value as JsonValue};

use crate::SpkError;

static NEXT_STORE_ID: AtomicU64 = AtomicU64::new(1);

/// Built-in 4-language enum retained for 100% backwards compatibility with existing callers and
/// persisted V1/Phase-1 preferences.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Language {
    #[default]
    #[serde(rename = "en")]
    English,
    #[serde(rename = "zh-Hans")]
    SimplifiedChinese,
    #[serde(rename = "zh-Hant")]
    TraditionalChinese,
    #[serde(rename = "ja")]
    Japanese,
}

impl Language {
    pub const ALL: [Self; 4] = [
        Self::English,
        Self::SimplifiedChinese,
        Self::TraditionalChinese,
        Self::Japanese,
    ];

    pub const fn code(self) -> &'static str {
        match self {
            Self::English => "en",
            Self::SimplifiedChinese => "zh-Hans",
            Self::TraditionalChinese => "zh-Hant",
            Self::Japanese => "ja",
        }
    }

    pub const fn native_label(self) -> &'static str {
        match self {
            Self::English => "English",
            Self::SimplifiedChinese => "简体中文",
            Self::TraditionalChinese => "繁體中文",
            Self::Japanese => "日本語",
        }
    }

    pub const fn english_label(self) -> &'static str {
        match self {
            Self::English => "English",
            Self::SimplifiedChinese => "Simplified Chinese",
            Self::TraditionalChinese => "Traditional Chinese",
            Self::Japanese => "Japanese",
        }
    }

    /// Maps exact or regional built-in BCP-47 tags (`en*`, `zh-Hans*`/`zh-CN`/`zh-SG`,
    /// `zh-Hant*`/`zh-TW`/`zh-HK`/`zh-MO`, `ja*`) to the corresponding [`Language`] variant.
    pub fn from_bcp47(code: &str) -> Option<Self> {
        let norm = normalize_bcp47_locale(code);
        match norm.as_str() {
            "en" => Some(Self::English),
            "zh-Hans" => Some(Self::SimplifiedChinese),
            "zh-Hant" => Some(Self::TraditionalChinese),
            "ja" => Some(Self::Japanese),
            _ => None,
        }
    }
}

/// Metadata descriptor for a built-in or externally loaded BCP-47 locale pack.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocaleDescriptor {
    pub code: String,
    pub native_name: String,
    pub english_name: String,
    pub fallback_chain: Vec<String>,
    pub font_families: Vec<String>,
    pub rtl: bool,
    pub is_builtin: bool,
    pub source_path: Option<PathBuf>,
}

/// Translation completeness audit report against the canonical `"en"` reference key set.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LocaleCoverageReport {
    pub code: String,
    pub total_reference_keys: usize,
    pub translated_keys: usize,
    pub missing_keys: Vec<String>,
    pub extra_keys: Vec<String>,
    pub coverage_pct: f32,
}

/// CLDR cardinal plural forms (`zero`, `one`, `two`, `few`, `many`, `other`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluralForms {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub zero: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub one: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub two: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub few: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub many: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub other: Option<String>,
}

impl PluralForms {
    fn is_non_empty(&self) -> bool {
        [
            self.zero.as_deref(),
            self.one.as_deref(),
            self.two.as_deref(),
            self.few.as_deref(),
            self.many.as_deref(),
            self.other.as_deref(),
        ]
        .into_iter()
        .flatten()
        .any(|s| !s.trim().is_empty())
    }

    fn select(&self, locale_code: &str, count: usize) -> Option<&str> {
        fn non_empty(opt: &Option<String>) -> Option<&str> {
            opt.as_deref().filter(|s| !s.trim().is_empty())
        }
        // Honor explicit zero/one overrides when provided by a pack author even for invariable
        // East Asian languages (e.g. Korean/Chinese custom plural packs).
        if count == 0 {
            if let Some(z) = non_empty(&self.zero) {
                return Some(z);
            }
        }
        let cat = cldr_plural_category(locale_code, count);
        let picked = match cat {
            "zero" => non_empty(&self.zero),
            "one" => non_empty(&self.one),
            "two" => non_empty(&self.two),
            "few" => non_empty(&self.few),
            "many" => non_empty(&self.many),
            _ => {
                if count == 1 {
                    non_empty(&self.one).or_else(|| non_empty(&self.other))
                } else if count == 2 {
                    non_empty(&self.two).or_else(|| non_empty(&self.other))
                } else {
                    non_empty(&self.other)
                }
            }
        };
        picked.or_else(|| non_empty(&self.other)).or_else(|| {
            if count == 1 {
                non_empty(&self.one)
            } else {
                None
            }
        })
    }
}

#[derive(Clone, Debug)]
struct ExternalLocalePack {
    descriptor: LocaleDescriptor,
    strings: HashMap<String, String>,
    stripped_strings: HashMap<String, String>,
    plurals: HashMap<String, PluralForms>,
    stripped_plurals: HashMap<String, PluralForms>,
    from_external_dir: bool,
}

#[derive(Clone, Debug)]
struct DynamicState {
    active_lang: Language,
    active_code: String,
    external_packs: HashMap<String, ExternalLocalePack>,
    revision: u64,
    synced_source: Option<(u64, u64)>,
}

/// Thread-safe localization store supporting instant live language switching, multi-stage BCP-47
/// fallback chains, and hot-reloadable external `.json` locale packs without app restart.
#[derive(Debug)]
pub struct I18nStore {
    store_id: u64,
    builtin_tables: HashMap<Language, HashMap<String, String>>,
    builtin_stripped_tables: HashMap<Language, HashMap<String, String>>,
    builtin_descriptors: HashMap<Language, LocaleDescriptor>,
    external_dirs: Vec<PathBuf>,
    dynamic: RwLock<DynamicState>,
}

/// Canonicalizes arbitrary POSIX or Windows locale tags (`"fr_ca.UTF-8"` -> `"fr-CA"`,
/// `"zh_hans"` -> `"zh-Hans"`, `"ko"` -> `"ko"`), preserving regional subtags.
pub fn canonicalize_bcp47_tag(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let without_modifier = trimmed.split('@').next().unwrap_or(trimmed);
    let without_encoding = without_modifier
        .split('.')
        .next()
        .unwrap_or(without_modifier)
        .trim();
    if without_encoding.is_empty()
        || without_encoding.eq_ignore_ascii_case("c")
        || without_encoding.eq_ignore_ascii_case("posix")
    {
        return "en".to_owned();
    }

    let mut out: Vec<String> = Vec::new();
    let mut after_singleton = false;
    for (idx, seg) in without_encoding
        .split(['-', '_'])
        .filter(|s| !s.is_empty())
        .enumerate()
    {
        if idx == 0 {
            out.push(seg.to_ascii_lowercase());
            continue;
        }
        if seg.len() == 1 {
            after_singleton = true;
            out.push(seg.to_ascii_lowercase());
            continue;
        }
        if after_singleton {
            out.push(seg.to_ascii_lowercase());
        } else if seg.len() == 4 && seg.chars().all(|c| c.is_ascii_alphabetic()) {
            let mut chars = seg.chars();
            let first = chars
                .next()
                .map(|c| c.to_ascii_uppercase())
                .unwrap_or_default();
            let rest: String = chars.map(|c| c.to_ascii_lowercase()).collect();
            out.push(format!("{first}{rest}"));
        } else if (seg.len() == 2 && seg.chars().all(|c| c.is_ascii_alphabetic()))
            || (seg.len() == 3 && seg.chars().all(|c| c.is_ascii_digit()))
        {
            out.push(seg.to_ascii_uppercase());
        } else {
            out.push(seg.to_ascii_lowercase());
        }
    }
    out.join("-")
}

/// Normalizes OS / user BCP-47 tags into `SpektraLab`'s canonical locale space:
/// - `zh-CN` / `zh-SG` / `zh-MY` / `zh-Hans*` / bare `zh` -> `"zh-Hans"`
/// - `zh-TW` / `zh-HK` / `zh-MO` / `zh-Hant*` -> `"zh-Hant"`
/// - `ja*` -> `"ja"`
/// - `en*` / `C` / `POSIX` / empty -> `"en"`
/// - All other locales keep their canonical BCP-47 tag (e.g. `"ko-KR"`, `"de-DE"`, `"fr-FR"`).
pub fn normalize_bcp47_locale(raw: &str) -> String {
    let canon = canonicalize_bcp47_tag(raw);
    if canon.is_empty() {
        return "en".to_owned();
    }
    let parts: Vec<&str> = canon.split('-').collect();
    match parts[0] {
        "zh" => {
            let is_hant = parts[1..].iter().any(|p| {
                p.eq_ignore_ascii_case("hant")
                    || p.eq_ignore_ascii_case("tw")
                    || p.eq_ignore_ascii_case("hk")
                    || p.eq_ignore_ascii_case("mo")
            });
            if is_hant {
                "zh-Hant".to_owned()
            } else {
                "zh-Hans".to_owned()
            }
        }
        "ja" => "ja".to_owned(),
        "en" => "en".to_owned(),
        _ => canon,
    }
}

#[cfg(target_os = "windows")]
fn query_win32_user_locale() -> Option<String> {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetUserPreferredUILanguages(
            dwFlags: u32,
            pulNumLanguages: *mut u32,
            pwszLanguagesBuffer: *mut u16,
            pcchLanguagesBuffer: *mut u32,
        ) -> i32;
        fn GetUserDefaultLocaleName(lpLocaleName: *mut u16, cchLocaleName: i32) -> i32;
    }

    const MUI_LANGUAGE_NAME: u32 = 0x0000_0008;
    unsafe {
        // 1. Read the active Windows OS User UI Display Language first.
        let mut num_langs: u32 = 0;
        let mut cch_buf: u32 = 256;
        let mut ui_buf = [0u16; 256];
        if GetUserPreferredUILanguages(
            MUI_LANGUAGE_NAME,
            &mut num_langs,
            ui_buf.as_mut_ptr(),
            &mut cch_buf,
        ) != 0
            && num_langs > 0
        {
            let first_len = ui_buf.iter().position(|&c| c == 0).unwrap_or(0);
            if first_len > 0 {
                let s = String::from_utf16_lossy(&ui_buf[..first_len]);
                let trimmed = s.trim();
                if !trimmed.is_empty() {
                    return Some(trimmed.to_owned());
                }
            }
        }

        // 2. Fallback to Win32 GetUserDefaultLocaleName (LOCALE_NAME_MAX_LENGTH = 85).
        let mut buf = [0u16; 85];
        let len = GetUserDefaultLocaleName(buf.as_mut_ptr(), buf.len() as i32);
        if len > 1 {
            let slice_len = buf[..len as usize]
                .iter()
                .position(|&c| c == 0)
                .unwrap_or((len as usize).saturating_sub(1));
            if slice_len > 0 {
                let s = String::from_utf16_lossy(&buf[..slice_len]);
                let trimmed = s.trim();
                if !trimmed.is_empty() {
                    return Some(trimmed.to_owned());
                }
            }
        }
    }
    None
}

#[cfg(not(target_os = "windows"))]
fn query_win32_user_locale() -> Option<String> {
    None
}

/// Detects the Windows OS user UI language (falling back to `GetUserDefaultLocaleName` and
/// `LC_ALL` / `LC_MESSAGES` / `LANG` environment variables) and normalizes it via
/// [`normalize_bcp47_locale`].
pub fn detect_windows_system_locale() -> String {
    if let Some(win_tag) = query_win32_user_locale() {
        return normalize_bcp47_locale(&win_tag);
    }
    for var in ["LC_ALL", "LC_MESSAGES", "LANG"] {
        if let Ok(val) = std::env::var(var) {
            if !val.trim().is_empty() {
                return normalize_bcp47_locale(&val);
            }
        }
    }
    "en".to_owned()
}

/// Returns the user external locale pack directory:
/// - `SPEKTRALAB_LOCALE_DIR` when set and non-empty;
/// - otherwise `%LOCALAPPDATA%\SpektraLab-WinRust\Locales` on Windows (with `USERPROFILE` / `HOME` fallback).
pub fn default_user_locales_dir() -> Option<PathBuf> {
    if let Some(custom) = std::env::var_os("SPEKTRALAB_WINRUST_LOCALE_DIR").or_else(|| std::env::var_os("SPEKTRALAB_LOCALE_DIR")) {
        if !custom.is_empty() {
            return Some(PathBuf::from(custom));
        }
    }
    if let Some(local_app_data) = std::env::var_os("LOCALAPPDATA") {
        if !local_app_data.is_empty() {
            return Some(crate::identity::data_dir_under(std::path::Path::new(&local_app_data)).join("Locales"));
        }
    }
    if let Some(profile) = std::env::var_os("USERPROFILE") {
        if !profile.is_empty() {
            return Some(
                PathBuf::from(profile)
                    .join("AppData")
                    .join("Local")
                    .join(crate::identity::NAME)
                    .join("Locales"),
            );
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        if !home.is_empty() {
            return Some(
                PathBuf::from(home)
                    .join(".local")
                    .join("share")
                    .join(crate::identity::NAME)
                    .join("Locales"),
            );
        }
    }
    None
}

/// Strips any trailing Xcode `.xcstrings` disambiguator suffix `" {comment}"` while preserving
/// numeric positional placeholders such as `"{0}"`..`"{9}"` and empty `"{}"`.
pub fn strip_xcstrings_note(s: &str) -> &str {
    strip_xcstrings_note_preserving(s, &[])
}

fn strip_xcstrings_note_preserving<'a>(s: &'a str, keep_tokens: &[&str]) -> &'a str {
    if s.ends_with('}') {
        if let Some(pos) = s.rfind(" {") {
            let inner = &s[pos + 2..s.len() - 1];
            if !inner.is_empty()
                && !inner.chars().all(|c| c.is_ascii_digit())
                && !keep_tokens.contains(&inner)
            {
                return &s[..pos];
            }
        }
    }
    s
}

/// Computes the CLDR cardinal plural category (`"zero"`, `"one"`, `"two"`, `"few"`, `"many"`, `"other"`)
/// for integer `count` in `locale_code`.
pub fn cldr_plural_category(locale_code: &str, count: usize) -> &'static str {
    let canon = canonicalize_bcp47_tag(locale_code);
    let primary = canon.split('-').next().unwrap_or("en");
    match primary {
        "zh" | "ja" | "ko" | "vi" | "th" | "id" | "ms" | "my" | "lo" | "km" => "other",
        "ar" => match count {
            0 => "zero",
            1 => "one",
            2 => "two",
            n if (3..=10).contains(&(n % 100)) => "few",
            n if (11..=99).contains(&(n % 100)) => "many",
            _ => "other",
        },
        "ru" | "uk" | "be" | "sr" | "hr" | "bs" => {
            let n10 = count % 10;
            let n100 = count % 100;
            if n10 == 1 && n100 != 11 {
                "one"
            } else if (2..=4).contains(&n10) && !(12..=14).contains(&n100) {
                "few"
            } else {
                "many"
            }
        }
        "pl" => {
            let n10 = count % 10;
            let n100 = count % 100;
            if count == 1 {
                "one"
            } else if (2..=4).contains(&n10) && !(12..=14).contains(&n100) {
                "few"
            } else {
                "many"
            }
        }
        "cs" | "sk" => match count {
            1 => "one",
            2..=4 => "few",
            _ => "other",
        },
        "he" | "iw" => match count {
            1 => "one",
            2 => "two",
            n if n > 10 && n % 10 == 0 => "many",
            _ => "other",
        },
        "ga" => match count {
            1 => "one",
            2 => "two",
            3..=6 => "few",
            7..=10 => "many",
            _ => "other",
        },
        "fr" => {
            if count <= 1 {
                "one"
            } else {
                "other"
            }
        }
        "pt" if canon.eq_ignore_ascii_case("pt-BR") => {
            if count <= 1 {
                "one"
            } else {
                "other"
            }
        }
        _ => {
            if count == 1 {
                "one"
            } else {
                "other"
            }
        }
    }
}

impl I18nStore {
    /// Loads the 4 built-in bundles from `i18n_dir` and automatically mounts external `.json`
    /// locale packs from [`default_user_locales_dir`] if present.
    pub fn load_from_dir(i18n_dir: &Path, initial: Language) -> Result<Self, SpkError> {
        let user_dir = default_user_locales_dir();
        let mut store = Self::load_builtin_only(
            i18n_dir,
            user_dir.iter().map(PathBuf::as_path).collect::<Vec<_>>().as_slice(),
            initial,
        )?;
        if let Some(dir) = &user_dir {
            if dir.is_dir() {
                if let Err(err) = store.reload_external_packs_lenient() {
                    log::warn!("Skipping malformed external locale pack in {}: {err}", dir.display());
                }
            }
        }
        store.set_language(initial);
        let _ = &mut store;
        Ok(store)
    }

    /// Loads the 4 built-in bundles from `builtin_i18n_dir`, loads all external `.json` locale
    /// packs across `extra_dirs`, and activates `initial_locale` (supporting `"system"`, exact,
    /// or primary-language prefix matching).
    pub fn load_with_external_dirs(
        builtin_i18n_dir: &Path,
        extra_dirs: &[&Path],
        initial_locale: &str,
    ) -> Result<Self, SpkError> {
        let store = Self::load_builtin_only(builtin_i18n_dir, extra_dirs, Language::English)?;
        let _ = store.reload_external_packs()?;
        if !store.set_locale_code(initial_locale) {
            store.set_language(Language::English);
        }
        Ok(store)
    }

    fn load_builtin_only(
        builtin_i18n_dir: &Path,
        extra_dirs: &[&Path],
        initial: Language,
    ) -> Result<Self, SpkError> {
        let mut builtin_tables = HashMap::with_capacity(4);
        let mut builtin_stripped_tables = HashMap::with_capacity(4);
        let mut builtin_descriptors = HashMap::with_capacity(4);

        for lang in Language::ALL {
            let p = builtin_i18n_dir.join(format!("{}.json", lang.code()));
            let text = std::fs::read_to_string(&p)
                .map_err(|e| SpkError::Asset(format!("Failed reading {}: {e}", p.display())))?;
            let map: HashMap<String, String> = serde_json::from_str(&text)
                .map_err(|e| SpkError::Asset(format!("Invalid JSON in {}: {e}", p.display())))?;
            let stripped = build_stripped_map(&map);
            builtin_tables.insert(lang, map);
            builtin_stripped_tables.insert(lang, stripped);
            builtin_descriptors.insert(lang, builtin_descriptor_for(lang, Some(p)));
        }

        let mut dedup_dirs = Vec::new();
        for &d in extra_dirs {
            let pb = d.to_path_buf();
            if !dedup_dirs.contains(&pb) {
                dedup_dirs.push(pb);
            }
        }

        Ok(Self {
            store_id: NEXT_STORE_ID.fetch_add(1, Ordering::Relaxed),
            builtin_tables,
            builtin_stripped_tables,
            builtin_descriptors,
            external_dirs: dedup_dirs,
            dynamic: RwLock::new(DynamicState {
                active_lang: initial,
                active_code: initial.code().to_owned(),
                external_packs: HashMap::new(),
                revision: 1,
                synced_source: None,
            }),
        })
    }

    /// Monotonic state revision counter incremented whenever active locale or external packs change.
    pub fn revision(&self) -> u64 {
        self.dynamic.read().revision
    }

    /// Synchronizes active locale and externally registered packs from `source` into `self`
    /// (`O(1)` lock check when already in sync).
    pub fn sync_from(&self, source: &Self) {
        if self.store_id == source.store_id {
            return;
        }
        let src = source.dynamic.read();
        {
            let cur = self.dynamic.read();
            if cur.synced_source == Some((source.store_id, src.revision))
                && cur.active_code == src.active_code
                && cur.active_lang == src.active_lang
            {
                return;
            }
        }
        let mut dst = self.dynamic.write();
        dst.active_lang = src.active_lang;
        dst.active_code = src.active_code.clone();
        dst.external_packs = src.external_packs.clone();
        dst.revision = dst.revision.wrapping_add(1);
        dst.synced_source = Some((source.store_id, src.revision));
    }

    /// Returns the configured external locale pack search directories.
    pub fn external_locales_dirs(&self) -> Vec<PathBuf> {
        self.external_dirs.clone()
    }

    /// Thread-safely rescans all configured external locale directories (`*.json`), hot-swapping
    /// external packs at runtime and returning the number of external packs loaded from disk.
    pub fn reload_external_packs(&self) -> Result<usize, SpkError> {
        self.reload_external_packs_inner(true)
    }

    fn reload_external_packs_lenient(&self) -> Result<usize, SpkError> {
        self.reload_external_packs_inner(false)
    }

    fn reload_external_packs_inner(&self, strict: bool) -> Result<usize, SpkError> {
        let mut disk_packs: Vec<ExternalLocalePack> = Vec::new();
        for dir in &self.external_dirs {
            if !dir.is_dir() {
                continue;
            }
            let entries = std::fs::read_dir(dir).map_err(|e| {
                SpkError::Asset(format!("Failed reading locale directory {}: {e}", dir.display()))
            })?;
            let mut json_paths: Vec<PathBuf> = entries
                .filter_map(Result::ok)
                .map(|e| e.path())
                .filter(|p| {
                    p.is_file()
                        && p.extension()
                            .and_then(|ext| ext.to_str())
                            .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
                })
                .collect();
            json_paths.sort();

            for path in json_paths {
                let stem = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("custom");
                match std::fs::read_to_string(&path).map_err(|e| {
                    SpkError::Asset(format!("Failed reading locale pack {}: {e}", path.display()))
                }) {
                    Ok(json_text) => {
                        match parse_external_locale_pack(stem, &json_text, Some(path.clone()), true)
                        {
                            Ok(pack) => disk_packs.push(pack),
                            Err(err) if !strict => {
                                log::warn!("Ignoring invalid locale pack {}: {err}", path.display());
                            }
                            Err(err) => return Err(err),
                        }
                    }
                    Err(err) if !strict => {
                        log::warn!("{err}");
                    }
                    Err(err) => return Err(err),
                }
            }
        }

        let loaded_count = disk_packs.len();
        let active_before = {
            let mut state = self.dynamic.write();
            state.external_packs.retain(|_, p| !p.from_external_dir);
            for pack in disk_packs {
                state
                    .external_packs
                    .insert(pack.descriptor.code.clone(), pack);
            }
            state.revision = state.revision.wrapping_add(1);
            state.synced_source = None;
            state.active_code.clone()
        };

        // Re-validate active locale in case an active external pack was removed from disk.
        if !self.set_locale_code(&active_before) {
            self.set_language(Language::English);
        }
        Ok(loaded_count)
    }

    /// Registers an external or in-memory locale pack JSON (supporting both flat key-value JSON
    /// and rich `_meta` + `strings` + `plurals` manifests), returning the canonical locale code.
    pub fn register_locale_pack_json(
        &self,
        fallback_code: &str,
        json_text: &str,
        source_path: Option<PathBuf>,
    ) -> Result<String, SpkError> {
        let pack = parse_external_locale_pack(fallback_code, json_text, source_path, false)?;
        let code = pack.descriptor.code.clone();
        let mut state = self.dynamic.write();
        state.external_packs.insert(code.clone(), pack);
        state.revision = state.revision.wrapping_add(1);
        state.synced_source = None;
        Ok(code)
    }

    /// Returns all available locales: the 4 built-in languages in fixed canonical order followed
    /// by all loaded external locales sorted lexicographically by `code`.
    pub fn available_locales(&self) -> Vec<LocaleDescriptor> {
        let state = self.dynamic.read();
        let mut out = Vec::with_capacity(4 + state.external_packs.len());
        for lang in Language::ALL {
            if let Some(desc) = self.builtin_descriptors.get(&lang) {
                out.push(desc.clone());
            }
        }
        let mut extras: Vec<LocaleDescriptor> = state
            .external_packs
            .values()
            .filter(|p| !is_builtin_code(&p.descriptor.code))
            .map(|p| p.descriptor.clone())
            .collect();
        extras.sort_by(|a, b| a.code.cmp(&b.code));
        out.extend(extras);
        out
    }

    /// Returns the currently active BCP-47 locale code (e.g. `"en"`, `"zh-Hans"`, `"ko"`).
    pub fn active_locale_code(&self) -> String {
        self.dynamic.read().active_code.clone()
    }

    /// Returns the [`LocaleDescriptor`] for the currently active locale.
    pub fn active_locale_descriptor(&self) -> LocaleDescriptor {
        let state = self.dynamic.read();
        if let Some(ext) = state.external_packs.get(&state.active_code) {
            if !is_builtin_code(&state.active_code) {
                return ext.descriptor.clone();
            }
        }
        if let Some(lang) = Language::from_bcp47(&state.active_code) {
            if let Some(desc) = self.builtin_descriptors.get(&lang) {
                return desc.clone();
            }
        }
        if let Some(ext) = state.external_packs.get(&state.active_code) {
            return ext.descriptor.clone();
        }
        self.builtin_descriptors
            .get(&Language::English)
            .cloned()
            .unwrap_or_else(|| builtin_descriptor_for(Language::English, None))
    }

    /// Switches the active locale by BCP-47 code (or `"system"` to follow Windows OS display
    /// language), supporting exact match, CJK script normalization (`"zh-CN"` -> `"zh-Hans"`,
    /// `"zh-TW"` -> `"zh-Hant"`), and primary-language prefix fallback (`"ko-KR"` -> `"ko"`).
    /// Synchronizes the legacy [`Language`] slot and returns `true` when matched.
    pub fn set_locale_code(&self, code: &str) -> bool {
        let trimmed = code.trim();
        if trimmed.is_empty() {
            return false;
        }
        let is_system = trimmed.eq_ignore_ascii_case("system");
        let target = if is_system {
            detect_windows_system_locale()
        } else {
            trimmed.to_owned()
        };

        let mut state = self.dynamic.write();
        let resolved = resolve_available_code(&target, &state.external_packs).or_else(|| {
            if is_system {
                Some("en".to_owned())
            } else {
                None
            }
        });

        let Some(matched_code) = resolved else {
            return false;
        };

        let compat_lang = compat_language_for(&matched_code, &state.external_packs);
        if state.active_code != matched_code || state.active_lang != compat_lang {
            state.active_code = matched_code;
            state.active_lang = compat_lang;
            state.revision = state.revision.wrapping_add(1);
            state.synced_source = None;
        }
        true
    }

    pub fn language(&self) -> Language {
        self.dynamic.read().active_lang
    }

    pub fn set_language(&self, lang: Language) {
        let mut state = self.dynamic.write();
        let code = lang.code();
        if state.active_lang != lang || state.active_code != code {
            state.active_lang = lang;
            state.active_code = code.to_owned();
            state.revision = state.revision.wrapping_add(1);
            state.synced_source = None;
        }
    }

    pub fn key_count(&self, lang: Language) -> usize {
        self.builtin_tables.get(&lang).map_or(0, HashMap::len)
    }

    /// Returns `true` if `key` has a translation in the active locale (or any **non-English**
    /// locale in its fallback chain). When the active locale itself is `"en"`, checks the `"en"`
    /// bundle directly. Never treats the terminal `"en"` fallback as translated for non-English
    /// active locales, allowing UI helpers like `tr_quad` to detect external 5th+ language packs.
    pub fn has_translation_in_active(&self, key: &str) -> bool {
        let state = self.dynamic.read();
        let active_is_en = state.active_code.eq_ignore_ascii_case("en")
            || state
                .active_code
                .to_ascii_lowercase()
                .starts_with("en-");

        if active_is_en {
            if let Some(pack) = state.external_packs.get(&state.active_code) {
                if pack_contains_key(pack, key) {
                    return true;
                }
            }
            if let Some(pack) = state.external_packs.get("en") {
                if pack_contains_key(pack, key) {
                    return true;
                }
            }
            return self.builtin_contains_key(Language::English, key);
        }

        let chain = self.expand_fallback_chain(&state.active_code, &state.external_packs);
        for loc in chain {
            if loc.eq_ignore_ascii_case("en") || loc.to_ascii_lowercase().starts_with("en-") {
                continue;
            }
            if let Some(pack) = state.external_packs.get(&loc) {
                if pack_contains_key(pack, key) {
                    return true;
                }
            }
            if let Some(lang) = exact_builtin_language(&loc) {
                if lang != Language::English
                    && (self.builtin_contains_key(lang, key)
                        || supplemental_studio_tr(lang, key).is_some()
                        || supplemental_studio_tr(lang, strip_xcstrings_note(key)).is_some())
                {
                    return true;
                }
            }
        }
        false
    }

    /// Translates `key` in the active locale via its multi-stage BCP-47 fallback chain,
    /// automatically stripping any trailing `.xcstrings` disambiguator suffix `" {comment}"`.
    pub fn tr(&self, key: &str) -> String {
        let raw = self.lookup_raw(key);
        strip_xcstrings_note(&raw).to_owned()
    }

    /// Legacy zero-allocation lookup across the 4 built-in [`Language`] tables.
    pub fn tr_in<'a>(&'a self, lang: Language, key: &'a str) -> &'a str {
        if let Some(val) = self.builtin_tables.get(&lang).and_then(|m| m.get(key)) {
            return strip_xcstrings_note(val.as_str());
        }
        if let Some(sup) = supplemental_studio_tr(lang, key) {
            return sup;
        }
        if let Some(val) = self
            .builtin_tables
            .get(&Language::English)
            .and_then(|m| m.get(key))
        {
            return strip_xcstrings_note(val.as_str());
        }
        strip_xcstrings_note(key)
    }

    /// Formats positional placeholders (`%@`, `%1$@`..`%9$@`, `%d`, `%1$d`..`%9$d`, `{0}`..`{9}`, `{}`)
    /// after stripping any trailing `.xcstrings` disambiguator comment from the raw template so user
    /// arguments ending in `" {...}"` are never truncated.
    pub fn tr_fmt(&self, key: &str, args: &[&str]) -> String {
        let raw = self.lookup_raw(key);
        let template = strip_xcstrings_note_preserving(&raw, &[]);
        format_positional_template(template, args)
    }

    /// Formats named placeholders (`{name}`) from `args` after stripping any trailing
    /// `.xcstrings` disambiguator comment from the raw template (preserving `{name}` tokens) so user
    /// arguments ending in `" {...}"` are never truncated.
    pub fn tr_named(&self, key: &str, args: &[(&str, &str)]) -> String {
        let raw = self.lookup_raw(key);
        let keep_keys: Vec<&str> = args.iter().map(|&(k, _)| k).collect();
        let template = strip_xcstrings_note_preserving(&raw, &keep_keys);
        format_named_template(template, args)
    }

    /// Selects the CLDR cardinal plural form (`zero`, `one`, `two`, `few`, `many`, `other`) for
    /// `count` across the active locale's fallback chain, strips any trailing `.xcstrings`
    /// disambiguator comment from the raw template, and formats `count` and `args`.
    pub fn tr_plural(&self, key: &str, count: usize, args: &[&str]) -> String {
        let raw_template = self
            .lookup_plural_raw(key, count)
            .unwrap_or_else(|| default_english_plural_or_raw(self, key, count));
        let clean_template = strip_xcstrings_note_preserving(&raw_template, &["count"]);
        let count_s = count.to_string();
        let with_named_count =
            format_named_template(clean_template, &[("count", count_s.as_str())]);
        if args.is_empty() {
            format_positional_template(&with_named_count, &[count_s.as_str()])
        } else {
            format_positional_template(&with_named_count, args)
        }
    }

    /// Audits direct translation completeness of `code` against the canonical `"en"` reference keys.
    pub fn audit_locale(&self, code: &str) -> LocaleCoverageReport {
        let en_map = self.builtin_tables.get(&Language::English);
        let ref_keys: BTreeSet<&String> = en_map.map(|m| m.keys().collect()).unwrap_or_default();
        let total_reference_keys = ref_keys.len();

        let state = self.dynamic.read();
        let target_code = resolve_audit_target_code(code, &state.external_packs);

        let mut direct_map: HashMap<&str, &str> = HashMap::new();
        if let Some(lang) = exact_builtin_language(&target_code) {
            if let Some(bmap) = self.builtin_tables.get(&lang) {
                for (k, v) in bmap {
                    if !v.trim().is_empty() {
                        direct_map.insert(k.as_str(), v.as_str());
                    }
                }
            }
        }
        if let Some(ext) = state.external_packs.get(&target_code) {
            for (k, v) in &ext.strings {
                if !v.trim().is_empty() {
                    direct_map.insert(k.as_str(), v.as_str());
                }
            }
        }

        let mut translated_keys = 0usize;
        let mut missing_keys = Vec::new();
        for &rk in &ref_keys {
            if direct_map
                .get(rk.as_str())
                .is_some_and(|v| !v.trim().is_empty())
            {
                translated_keys += 1;
            } else {
                missing_keys.push(rk.clone());
            }
        }

        let mut extra_keys: Vec<String> = direct_map
            .keys()
            .filter(|&&k| !en_map.is_some_and(|m| m.contains_key(k)))
            .map(|&k| k.to_owned())
            .collect();
        extra_keys.sort();

        let coverage_pct = if total_reference_keys == 0 {
            100.0
        } else {
            (translated_keys as f32 * 100.0) / (total_reference_keys as f32)
        };

        LocaleCoverageReport {
            code: target_code,
            total_reference_keys,
            translated_keys,
            missing_keys,
            extra_keys,
            coverage_pct,
        }
    }

    /// Exports a pretty-printed UTF-8 JSON locale pack template containing `_meta`, all sorted
    /// canonical reference keys under `"strings"`, and a sample `"plurals"` section.
    pub fn export_locale_template_json(
        &self,
        target_code: &str,
        native_name: &str,
        english_name: &str,
    ) -> String {
        let code = {
            let c = canonicalize_bcp47_tag(target_code);
            if c.is_empty() {
                "custom".to_owned()
            } else {
                c
            }
        };
        let (def_native, def_english, def_fonts, def_rtl) = infer_locale_metadata(&code);
        let final_native = if native_name.trim().is_empty() {
            def_native
        } else {
            native_name.trim().to_owned()
        };
        let final_english = if english_name.trim().is_empty() {
            def_english
        } else {
            english_name.trim().to_owned()
        };
        let fallback = default_fallback_chain(&code);

        let mut meta = JsonMap::new();
        meta.insert("code".to_owned(), JsonValue::String(code));
        meta.insert("native_name".to_owned(), JsonValue::String(final_native));
        meta.insert("english_name".to_owned(), JsonValue::String(final_english));
        meta.insert(
            "fallback".to_owned(),
            JsonValue::Array(fallback.into_iter().map(JsonValue::String).collect()),
        );
        meta.insert(
            "fonts".to_owned(),
            JsonValue::Array(def_fonts.into_iter().map(JsonValue::String).collect()),
        );
        meta.insert("rtl".to_owned(), JsonValue::Bool(def_rtl));

        let mut sorted_keys: BTreeSet<&String> = BTreeSet::new();
        if let Some(en_map) = self.builtin_tables.get(&Language::English) {
            sorted_keys.extend(en_map.keys());
        }
        let mut strings_obj = JsonMap::with_capacity(sorted_keys.len());
        for k in sorted_keys {
            strings_obj.insert(k.clone(), JsonValue::String(String::new()));
        }

        let mut sample_plural = JsonMap::new();
        sample_plural.insert("one".to_owned(), JsonValue::String(String::new()));
        sample_plural.insert("other".to_owned(), JsonValue::String(String::new()));
        let mut plurals_obj = JsonMap::new();
        plurals_obj.insert("%d photos".to_owned(), JsonValue::Object(sample_plural));

        let mut root = JsonMap::new();
        root.insert("_meta".to_owned(), JsonValue::Object(meta));
        root.insert("strings".to_owned(), JsonValue::Object(strings_obj));
        root.insert("plurals".to_owned(), JsonValue::Object(plurals_obj));

        let mut json = serde_json::to_string_pretty(&JsonValue::Object(root))
            .unwrap_or_else(|_| "{}".to_owned());
        json.push('\n');
        json
    }

    fn builtin_contains_key(&self, lang: Language, key: &str) -> bool {
        if self
            .builtin_tables
            .get(&lang)
            .is_some_and(|m| m.get(key).is_some_and(|v| !v.trim().is_empty()))
        {
            return true;
        }
        let stripped = strip_xcstrings_note(key);
        if stripped != key {
            if self
                .builtin_tables
                .get(&lang)
                .is_some_and(|m| m.get(stripped).is_some_and(|v| !v.trim().is_empty()))
            {
                return true;
            }
        } else if self
            .builtin_stripped_tables
            .get(&lang)
            .is_some_and(|m| m.get(key).is_some_and(|v| !v.trim().is_empty()))
        {
            return true;
        }
        false
    }

    fn lookup_raw(&self, key: &str) -> String {
        let state = self.dynamic.read();
        let chain = self.expand_fallback_chain(&state.active_code, &state.external_packs);

        for loc in &chain {
            if loc.eq_ignore_ascii_case("en") {
                continue;
            }
            if let Some(pack) = state.external_packs.get(loc) {
                if let Some(v) = lookup_in_pack(pack, key) {
                    return v.to_owned();
                }
            }
            if let Some(lang) = exact_builtin_language(loc) {
                if lang != Language::English {
                    if let Some(v) = self.lookup_in_builtin(lang, key) {
                        return v.to_owned();
                    }
                    if let Some(sup) = supplemental_studio_tr(lang, key)
                        .or_else(|| supplemental_studio_tr(lang, strip_xcstrings_note(key)))
                    {
                        return sup.to_owned();
                    }
                }
            }
        }

        if let Some(pack) = state.external_packs.get("en") {
            if let Some(v) = lookup_in_pack(pack, key) {
                return v.to_owned();
            }
        }
        if let Some(v) = self.lookup_in_builtin(Language::English, key) {
            return v.to_owned();
        }
        key.to_owned()
    }

    fn lookup_plural_raw(&self, key: &str, count: usize) -> Option<String> {
        let state = self.dynamic.read();
        let chain = self.expand_fallback_chain(&state.active_code, &state.external_packs);
        let stripped = strip_xcstrings_note(key);

        for loc in &chain {
            if let Some(pack) = state.external_packs.get(loc) {
                if let Some(forms) = pack.plurals.get(key).or_else(|| {
                    if stripped != key {
                        pack.plurals.get(stripped)
                    } else {
                        pack.stripped_plurals.get(key)
                    }
                }) {
                    if let Some(chosen) = forms.select(loc, count) {
                        return Some(chosen.to_owned());
                    }
                }
                // If no plural entry exists for `key` in `loc`, check `loc`'s regular string table
                // before falling through to a lower-priority language!
                if !loc.eq_ignore_ascii_case("en") {
                    if let Some(v) = lookup_in_pack(pack, key) {
                        return Some(v.to_owned());
                    }
                }
            }
            if let Some(lang) = exact_builtin_language(loc) {
                if lang != Language::English {
                    if let Some(v) = self.lookup_in_builtin(lang, key) {
                        return Some(v.to_owned());
                    }
                }
            }
        }
        None
    }

    fn lookup_in_builtin<'a>(&'a self, lang: Language, key: &str) -> Option<&'a str> {
        if let Some(v) = self.builtin_tables.get(&lang).and_then(|m| m.get(key)) {
            if !v.trim().is_empty() {
                return Some(v.as_str());
            }
        }
        let stripped = strip_xcstrings_note(key);
        if stripped != key {
            if let Some(v) = self.builtin_tables.get(&lang).and_then(|m| m.get(stripped)) {
                if !v.trim().is_empty() {
                    return Some(v.as_str());
                }
            }
        } else if let Some(v) = self
            .builtin_stripped_tables
            .get(&lang)
            .and_then(|m| m.get(key))
        {
            if !v.trim().is_empty() {
                return Some(v.as_str());
            }
        }
        None
    }

    fn expand_fallback_chain(
        &self,
        start_code: &str,
        external_packs: &HashMap<String, ExternalLocalePack>,
    ) -> Vec<String> {
        let mut ordered = Vec::with_capacity(6);
        let mut visited: HashSet<String> = HashSet::with_capacity(6);
        self.visit_locale_chain(start_code, external_packs, &mut visited, &mut ordered);
        if !visited.contains("en") {
            ordered.push("en".to_owned());
        }
        ordered
    }

    fn visit_locale_chain(
        &self,
        code: &str,
        external_packs: &HashMap<String, ExternalLocalePack>,
        visited: &mut HashSet<String>,
        ordered: &mut Vec<String>,
    ) {
        let canon = resolve_known_key_case(code, external_packs);
        if canon.is_empty() || !visited.insert(canon.clone()) {
            return;
        }
        ordered.push(canon.clone());

        let next_list: Vec<String> = if let Some(ext) = external_packs.get(&canon) {
            ext.descriptor.fallback_chain.clone()
        } else if let Some(lang) = exact_builtin_language(&canon) {
            self.builtin_descriptors
                .get(&lang)
                .map(|d| d.fallback_chain.clone())
                .unwrap_or_default()
        } else {
            default_fallback_chain(&canon)
        };

        for next in next_list {
            self.visit_locale_chain(&next, external_packs, visited, ordered);
        }
    }
}

fn default_english_plural_or_raw(store: &I18nStore, key: &str, count: usize) -> String {
    let raw = store.lookup_raw(key);
    if count == 1 {
        let stripped = strip_xcstrings_note(&raw);
        if let Some(singular) = stripped
            .strip_suffix(" photos")
            .map(|p| format!("{p} photo"))
            .or_else(|| {
                stripped
                    .strip_suffix(" pictures")
                    .map(|p| format!("{p} picture"))
            })
            .or_else(|| stripped.strip_suffix(" files").map(|p| format!("{p} file")))
            .or_else(|| stripped.strip_suffix(" items").map(|p| format!("{p} item")))
        {
            return singular;
        }
    }
    raw
}

fn build_stripped_map(map: &HashMap<String, String>) -> HashMap<String, String> {
    // Sort keys first so deterministic insertion order applies if two `.xcstrings` keys share a stem.
    let mut sorted_keys: Vec<&String> = map.keys().collect();
    sorted_keys.sort();
    let mut out = HashMap::new();
    for k in sorted_keys {
        let stripped = strip_xcstrings_note(k);
        if stripped != k && !map.contains_key(stripped) {
            if let Some(v) = map.get(k) {
                out.entry(stripped.to_owned()).or_insert_with(|| v.clone());
            }
        }
    }
    out
}

fn pack_contains_key(pack: &ExternalLocalePack, key: &str) -> bool {
    if pack.strings.get(key).is_some_and(|v| !v.trim().is_empty())
        || pack.plurals.get(key).is_some_and(PluralForms::is_non_empty)
    {
        return true;
    }
    let stripped = strip_xcstrings_note(key);
    if stripped != key {
        if pack
            .strings
            .get(stripped)
            .is_some_and(|v| !v.trim().is_empty())
            || pack
                .plurals
                .get(stripped)
                .is_some_and(PluralForms::is_non_empty)
        {
            return true;
        }
    } else if pack
        .stripped_strings
        .get(key)
        .is_some_and(|v| !v.trim().is_empty())
        || pack
            .stripped_plurals
            .get(key)
            .is_some_and(PluralForms::is_non_empty)
    {
        return true;
    }
    false
}

fn lookup_in_pack<'a>(pack: &'a ExternalLocalePack, key: &str) -> Option<&'a str> {
    if let Some(v) = pack.strings.get(key) {
        if !v.trim().is_empty() {
            return Some(v.as_str());
        }
    }
    let stripped = strip_xcstrings_note(key);
    if stripped != key {
        if let Some(v) = pack.strings.get(stripped) {
            if !v.trim().is_empty() {
                return Some(v.as_str());
            }
        }
    } else if let Some(v) = pack.stripped_strings.get(key) {
        if !v.trim().is_empty() {
            return Some(v.as_str());
        }
    }
    None
}

fn is_builtin_code(code: &str) -> bool {
    exact_builtin_language(code).is_some()
}

fn exact_builtin_language(code: &str) -> Option<Language> {
    if code.eq_ignore_ascii_case("en") {
        Some(Language::English)
    } else if code.eq_ignore_ascii_case("zh-Hans") {
        Some(Language::SimplifiedChinese)
    } else if code.eq_ignore_ascii_case("zh-Hant") {
        Some(Language::TraditionalChinese)
    } else if code.eq_ignore_ascii_case("ja") {
        Some(Language::Japanese)
    } else {
        None
    }
}

fn builtin_descriptor_for(lang: Language, source_path: Option<PathBuf>) -> LocaleDescriptor {
    let (fallback_chain, font_families) = match lang {
        Language::English => (vec![], vec!["Segoe UI".to_owned()]),
        Language::SimplifiedChinese => (
            vec!["en".to_owned()],
            vec![
                "Microsoft YaHei UI".to_owned(),
                "Microsoft YaHei".to_owned(),
                "Segoe UI".to_owned(),
            ],
        ),
        Language::TraditionalChinese => (
            vec!["zh-Hans".to_owned(), "en".to_owned()],
            vec![
                "Microsoft JhengHei UI".to_owned(),
                "Microsoft JhengHei".to_owned(),
                "Segoe UI".to_owned(),
            ],
        ),
        Language::Japanese => (
            vec!["en".to_owned()],
            vec![
                "Yu Gothic UI".to_owned(),
                "Meiryo UI".to_owned(),
                "Meiryo".to_owned(),
                "Segoe UI".to_owned(),
            ],
        ),
    };
    LocaleDescriptor {
        code: lang.code().to_owned(),
        native_name: lang.native_label().to_owned(),
        english_name: lang.english_label().to_owned(),
        fallback_chain,
        font_families,
        rtl: false,
        is_builtin: true,
        source_path,
    }
}

fn resolve_known_key_case(
    raw_code: &str,
    external_packs: &HashMap<String, ExternalLocalePack>,
) -> String {
    let canon = canonicalize_bcp47_tag(raw_code);
    if let Some(lang) = exact_builtin_language(&canon) {
        return lang.code().to_owned();
    }
    if external_packs.contains_key(&canon) {
        return canon;
    }
    for k in external_packs.keys() {
        if k.eq_ignore_ascii_case(&canon) {
            return k.clone();
        }
    }
    if let Some(lang) = Language::from_bcp47(&canon) {
        return lang.code().to_owned();
    }
    canon
}

fn resolve_available_code(
    requested: &str,
    external_packs: &HashMap<String, ExternalLocalePack>,
) -> Option<String> {
    let canon = canonicalize_bcp47_tag(requested);
    if canon.is_empty() {
        return None;
    }

    // 1. Exact match against built-in or external packs (case-insensitive).
    if let Some(lang) = exact_builtin_language(&canon) {
        return Some(lang.code().to_owned());
    }
    if external_packs.contains_key(&canon) {
        return Some(canon);
    }
    let mut sorted_ext_keys: Vec<&String> = external_packs.keys().collect();
    sorted_ext_keys.sort();
    for &k in &sorted_ext_keys {
        if k.eq_ignore_ascii_case(&canon) {
            return Some(k.clone());
        }
    }

    // 2. Normalized CJK / English regional mapping (`zh-CN` -> `zh-Hans`, `zh-TW` -> `zh-Hant`, `ja-JP` -> `ja`, `en-US` -> `en`).
    let norm = normalize_bcp47_locale(&canon);
    if let Some(lang) = exact_builtin_language(&norm) {
        return Some(lang.code().to_owned());
    }
    for &k in &sorted_ext_keys {
        if k.eq_ignore_ascii_case(&norm) {
            return Some(k.clone());
        }
    }

    // 3. Progressive BCP-47 subtag truncation (`fr-CA` -> `fr`, `ko-KR` -> `ko`, `sr-Cyrl-RS` -> `sr-Cyrl` -> `sr`).
    let mut prefix = canon.as_str();
    while let Some(dash_pos) = prefix.rfind('-') {
        prefix = &prefix[..dash_pos];
        if let Some(lang) = exact_builtin_language(prefix) {
            return Some(lang.code().to_owned());
        }
        for &k in &sorted_ext_keys {
            if k.eq_ignore_ascii_case(prefix) {
                return Some(k.clone());
            }
        }
    }

    // 4. Primary-language sibling fallback (`pt` -> `pt-BR` if only `pt-BR` is installed).
    let primary = canon.split('-').next().unwrap_or_default();
    let primary_dash = format!("{primary}-");
    for &k in &sorted_ext_keys {
        if k.to_ascii_lowercase()
            .starts_with(&primary_dash.to_ascii_lowercase())
        {
            return Some(k.clone());
        }
    }

    None
}

fn resolve_audit_target_code(
    code: &str,
    external_packs: &HashMap<String, ExternalLocalePack>,
) -> String {
    let canon = canonicalize_bcp47_tag(code);
    if external_packs.contains_key(&canon) {
        return canon;
    }
    for k in external_packs.keys() {
        if k.eq_ignore_ascii_case(&canon) {
            return k.clone();
        }
    }
    let norm = normalize_bcp47_locale(&canon);
    if let Some(lang) = exact_builtin_language(&norm) {
        return lang.code().to_owned();
    }
    canon
}

fn compat_language_for(
    code: &str,
    external_packs: &HashMap<String, ExternalLocalePack>,
) -> Language {
    if let Some(lang) = Language::from_bcp47(code) {
        return lang;
    }
    if let Some(ext) = external_packs.get(code) {
        for fb in &ext.descriptor.fallback_chain {
            if let Some(lang) = exact_builtin_language(fb) {
                if lang != Language::English {
                    return lang;
                }
            }
        }
    }
    Language::English
}

fn default_fallback_chain(code: &str) -> Vec<String> {
    let canon = canonicalize_bcp47_tag(code);
    if canon.is_empty() || canon.eq_ignore_ascii_case("en") {
        return Vec::new();
    }
    let mut chain: Vec<String> = Vec::new();
    let norm = normalize_bcp47_locale(&canon);
    if norm != canon && !norm.eq_ignore_ascii_case("en") {
        chain.push(norm.clone());
    }
    if norm == "zh-Hant" && canon != "zh-Hans" {
        chain.push("zh-Hans".to_owned());
    }
    let mut prefix = canon.as_str();
    while let Some(pos) = prefix.rfind('-') {
        prefix = &prefix[..pos];
        if !prefix.is_empty()
            && !prefix.eq_ignore_ascii_case("en")
            && !prefix.eq_ignore_ascii_case("zh")
            && !chain.iter().any(|c| c.eq_ignore_ascii_case(prefix))
            && !canon.eq_ignore_ascii_case(prefix)
        {
            chain.push(prefix.to_owned());
        }
    }
    if !chain.iter().any(|c| c.eq_ignore_ascii_case("en")) {
        chain.push("en".to_owned());
    }
    chain
}

fn infer_locale_metadata(code: &str) -> (String, String, Vec<String>, bool) {
    let canon = canonicalize_bcp47_tag(code);
    let primary = canon.split('-').next().unwrap_or("en");
    let rtl = matches!(
        primary,
        "ar" | "he" | "iw" | "fa" | "ur" | "ps" | "sd" | "ug" | "yi" | "dv" | "ckb" | "syr"
    );

    let fonts = match primary {
        "zh" => {
            if normalize_bcp47_locale(&canon) == "zh-Hant" {
                vec![
                    "Microsoft JhengHei UI".to_owned(),
                    "Microsoft JhengHei".to_owned(),
                    "Segoe UI".to_owned(),
                ]
            } else {
                vec![
                    "Microsoft YaHei UI".to_owned(),
                    "Microsoft YaHei".to_owned(),
                    "Segoe UI".to_owned(),
                ]
            }
        }
        "ja" => vec![
            "Yu Gothic UI".to_owned(),
            "Meiryo UI".to_owned(),
            "Segoe UI".to_owned(),
        ],
        "ko" => vec!["Malgun Gothic".to_owned(), "Segoe UI".to_owned()],
        "th" => vec!["Leelawadee UI".to_owned(), "Segoe UI".to_owned()],
        "hi" | "mr" | "ne" => vec!["Nirmala UI".to_owned(), "Segoe UI".to_owned()],
        _ => vec!["Segoe UI".to_owned()],
    };

    let (native, english) = match canon.as_str() {
        "en" => ("English", "English"),
        "en-GB" => ("English (UK)", "British English"),
        "en-US" => ("English (US)", "American English"),
        "zh-Hans" | "zh-CN" => ("简体中文", "Simplified Chinese"),
        "zh-SG" => ("简体中文（新加坡）", "Simplified Chinese (Singapore)"),
        "zh-Hant" | "zh-TW" => ("繁體中文", "Traditional Chinese"),
        "zh-HK" => ("繁體中文（香港）", "Traditional Chinese (Hong Kong)"),
        "ja" | "ja-JP" => ("日本語", "Japanese"),
        "ko" | "ko-KR" => ("한국어", "Korean"),
        "fr" | "fr-FR" => ("Français", "French"),
        "fr-CA" => ("Français (Canada)", "French (Canada)"),
        "de" | "de-DE" => ("Deutsch", "German"),
        "es" | "es-ES" => ("Español", "Spanish"),
        "es-MX" | "es-419" => ("Español (Latinoamérica)", "Spanish (Latin America)"),
        "it" | "it-IT" => ("Italiano", "Italian"),
        "pt" | "pt-PT" => ("Português", "Portuguese"),
        "pt-BR" => ("Português (Brasil)", "Portuguese (Brazil)"),
        "ru" | "ru-RU" => ("Русский", "Russian"),
        "uk" | "uk-UA" => ("Українська", "Ukrainian"),
        "pl" | "pl-PL" => ("Polski", "Polish"),
        "cs" | "cs-CZ" => ("Čeština", "Czech"),
        "sk" | "sk-SK" => ("Slovenčina", "Slovak"),
        "nl" | "nl-NL" => ("Nederlands", "Dutch"),
        "sv" | "sv-SE" => ("Svenska", "Swedish"),
        "da" | "da-DK" => ("Dansk", "Danish"),
        "fi" | "fi-FI" => ("Suomi", "Finnish"),
        "no" | "nb" | "nb-NO" => ("Norsk bokmål", "Norwegian Bokmål"),
        "tr" | "tr-TR" => ("Türkçe", "Turkish"),
        "ar" | "ar-SA" => ("العربية", "Arabic"),
        "he" | "he-IL" | "iw" => ("עברית", "Hebrew"),
        "fa" | "fa-IR" => ("فارسی", "Persian"),
        "hi" | "hi-IN" => ("हिन्दी", "Hindi"),
        "th" | "th-TH" => ("ไทย", "Thai"),
        "vi" | "vi-VN" => ("Tiếng Việt", "Vietnamese"),
        "id" | "id-ID" => ("Bahasa Indonesia", "Indonesian"),
        "ms" | "ms-MY" => ("Bahasa Melayu", "Malay"),
        "el" | "el-GR" => ("Ελληνικά", "Greek"),
        "hu" | "hu-HU" => ("Magyar", "Hungarian"),
        "ro" | "ro-RO" => ("Română", "Romanian"),
        _ => match primary {
            "ko" => ("한국어", "Korean"),
            "fr" => ("Français", "French"),
            "de" => ("Deutsch", "German"),
            "es" => ("Español", "Spanish"),
            "it" => ("Italiano", "Italian"),
            "pt" => ("Português", "Portuguese"),
            "ru" => ("Русский", "Russian"),
            "uk" => ("Українська", "Ukrainian"),
            "pl" => ("Polski", "Polish"),
            "nl" => ("Nederlands", "Dutch"),
            "sv" => ("Svenska", "Swedish"),
            "tr" => ("Türkçe", "Turkish"),
            "ar" => ("العربية", "Arabic"),
            "he" | "iw" => ("עברית", "Hebrew"),
            "th" => ("ไทย", "Thai"),
            "vi" => ("Tiếng Việt", "Vietnamese"),
            "id" => ("Bahasa Indonesia", "Indonesian"),
            _ => (canon.as_str(), canon.as_str()),
        },
    };
    (native.to_owned(), english.to_owned(), fonts, rtl)
}

fn parse_external_locale_pack(
    fallback_code: &str,
    json_text: &str,
    source_path: Option<PathBuf>,
    from_external_dir: bool,
) -> Result<ExternalLocalePack, SpkError> {
    let trimmed = json_text.trim_start_matches('\u{feff}');
    let root: JsonValue = serde_json::from_str(trimmed)
        .map_err(|e| SpkError::Asset(format!("Invalid locale pack JSON ({fallback_code}): {e}")))?;
    let Some(obj) = root.as_object() else {
        return Err(SpkError::Asset(format!(
            "Locale pack '{fallback_code}' root must be a JSON object"
        )));
    };

    let meta_obj = obj
        .get("_meta")
        .and_then(JsonValue::as_object)
        .or_else(|| obj.get("__meta__").and_then(JsonValue::as_object));

    let raw_code = meta_obj
        .and_then(|m| m.get("code"))
        .and_then(JsonValue::as_str)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(fallback_code);
    let canon_code = canonicalize_bcp47_tag(raw_code);
    if canon_code.is_empty() {
        return Err(SpkError::Asset(
            "Locale pack code must not be empty".to_owned(),
        ));
    }
    let code = if let Some(lang) = exact_builtin_language(&canon_code) {
        lang.code().to_owned()
    } else {
        canon_code
    };

    let (def_native, def_english, def_fonts, def_rtl) = infer_locale_metadata(&code);

    let native_name = meta_obj
        .and_then(|m| m.get("native_name"))
        .and_then(JsonValue::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_owned)
        .unwrap_or(def_native);

    let english_name = meta_obj
        .and_then(|m| m.get("english_name"))
        .and_then(JsonValue::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_owned)
        .unwrap_or(def_english);

    let fallback_chain = meta_obj
        .and_then(|m| m.get("fallback").or_else(|| m.get("fallback_chain")))
        .and_then(JsonValue::as_array)
        .map(|arr| {
            let mut chain = Vec::new();
            for item in arr {
                if let Some(s) = item.as_str() {
                    let c = canonicalize_bcp47_tag(s);
                    if !c.is_empty()
                        && !c.eq_ignore_ascii_case(&code)
                        && !chain.iter().any(|existing: &String| existing.eq_ignore_ascii_case(&c))
                    {
                        chain.push(c);
                    }
                }
            }
            if !code.eq_ignore_ascii_case("en")
                && !chain.iter().any(|c| c.eq_ignore_ascii_case("en"))
            {
                chain.push("en".to_owned());
            }
            chain
        })
        .unwrap_or_else(|| default_fallback_chain(&code));

    let font_families = meta_obj
        .and_then(|m| m.get("fonts").or_else(|| m.get("font_families")))
        .and_then(JsonValue::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(JsonValue::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect::<Vec<_>>()
        })
        .filter(|v| !v.is_empty())
        .unwrap_or(def_fonts);

    let rtl = meta_obj
        .and_then(|m| m.get("rtl"))
        .and_then(JsonValue::as_bool)
        .unwrap_or(def_rtl);

    let mut strings = HashMap::new();
    let mut plurals: HashMap<String, PluralForms> = HashMap::new();

    if let Some(plurals_val) = obj.get("plurals") {
        if let Some(plurals_map) = plurals_val.as_object() {
            for (pk, pv) in plurals_map {
                let forms: PluralForms = serde_json::from_value(pv.clone()).map_err(|e| {
                    SpkError::Asset(format!(
                        "Invalid plural entry '{pk}' in locale '{code}': {e}"
                    ))
                })?;
                if forms.is_non_empty() {
                    plurals.insert(pk.clone(), forms);
                }
            }
        }
    }

    if let Some(strings_val) = obj.get("strings") {
        let Some(strings_map) = strings_val.as_object() else {
            return Err(SpkError::Asset(format!(
                "'strings' field in locale pack '{code}' must be a JSON object"
            )));
        };
        for (k, v) in strings_map {
            let Some(s) = v.as_str() else {
                return Err(SpkError::Asset(format!(
                    "Non-string translation value for key '{k}' in locale '{code}'"
                )));
            };
            if !s.trim().is_empty() {
                strings.insert(k.clone(), s.to_owned());
            }
        }
    } else if meta_obj.is_some() && obj.get("plurals").is_some_and(JsonValue::is_object) && obj.len() <= 2 {
        // Valid manifest containing only `_meta` and `plurals`.
    } else {
        for (k, v) in obj {
            if (k == "_meta" || k == "__meta__") && v.is_object() {
                continue;
            }
            if k == "plurals" && v.is_object() {
                continue;
            }
            if let Some(s) = v.as_str() {
                if !s.trim().is_empty() {
                    strings.insert(k.clone(), s.to_owned());
                }
            } else if v.is_object() {
                let forms: PluralForms = serde_json::from_value(v.clone()).map_err(|e| {
                    SpkError::Asset(format!(
                        "Invalid inline plural object for key '{k}' in locale '{code}': {e}"
                    ))
                })?;
                if forms.is_non_empty() {
                    plurals.insert(k.clone(), forms);
                }
            } else {
                return Err(SpkError::Asset(format!(
                    "Unsupported value type for key '{k}' in flat locale pack '{code}'"
                )));
            }
        }
    }

    let stripped_strings = build_stripped_map(&strings);
    let mut stripped_plurals = HashMap::new();
    let mut sorted_pkeys: Vec<&String> = plurals.keys().collect();
    sorted_pkeys.sort();
    for pk in sorted_pkeys {
        let stripped = strip_xcstrings_note(pk);
        if stripped != pk && !plurals.contains_key(stripped) {
            if let Some(forms) = plurals.get(pk) {
                stripped_plurals
                    .entry(stripped.to_owned())
                    .or_insert_with(|| forms.clone());
            }
        }
    }

    let descriptor = LocaleDescriptor {
        code,
        native_name,
        english_name,
        fallback_chain,
        font_families,
        rtl,
        is_builtin: false,
        source_path,
    };

    Ok(ExternalLocalePack {
        descriptor,
        strings,
        stripped_strings,
        plurals,
        stripped_plurals,
        from_external_dir,
    })
}

fn format_positional_template(template: &str, args: &[&str]) -> String {
    let bytes = template.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len + args.iter().map(|a| a.len()).sum::<usize>());
    let mut i = 0usize;
    let mut seq_idx = 0usize;

    while i < len {
        if bytes[i] == b'%' {
            // Positional `%1$@`..`%9$@`, `%1$d`..`%9$d`, `%1$lld`..`%9$lld`
            if i + 3 < len
                && (b'1'..=b'9').contains(&bytes[i + 1])
                && bytes[i + 2] == b'$'
            {
                let pos_idx = (bytes[i + 1] - b'1') as usize;
                let spec_len = if bytes[i + 3] == b'@' || bytes[i + 3] == b'd' || bytes[i + 3] == b'u' {
                    Some(4usize)
                } else if i + 5 < len && &bytes[i + 3..i + 6] == b"lld" {
                    Some(6usize)
                } else {
                    None
                };
                if let Some(step) = spec_len {
                    if let Some(&val) = args.get(pos_idx) {
                        out.push_str(val);
                        i += step;
                        continue;
                    }
                }
            }
            // Sequential `%@`, `%d`, `%u`, `%lld`
            if i + 1 < len && (bytes[i + 1] == b'@' || bytes[i + 1] == b'd' || bytes[i + 1] == b'u') {
                if let Some(&val) = args.get(seq_idx) {
                    out.push_str(val);
                    seq_idx += 1;
                    i += 2;
                    continue;
                }
            } else if i + 3 < len && &bytes[i + 1..i + 4] == b"lld" {
                if let Some(&val) = args.get(seq_idx) {
                    out.push_str(val);
                    seq_idx += 1;
                    i += 4;
                    continue;
                }
            }
        } else if bytes[i] == b'{' {
            // Positional `{0}`..`{9}`
            if i + 2 < len && (b'0'..=b'9').contains(&bytes[i + 1]) && bytes[i + 2] == b'}' {
                let pos_idx = (bytes[i + 1] - b'0') as usize;
                if let Some(&val) = args.get(pos_idx) {
                    out.push_str(val);
                    i += 3;
                    continue;
                }
            } else if i + 1 < len && bytes[i + 1] == b'}' {
                if let Some(&val) = args.get(seq_idx) {
                    out.push_str(val);
                    seq_idx += 1;
                    i += 2;
                    continue;
                }
            }
        }

        let ch = template[i..].chars().next().unwrap_or('\0');
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

fn format_named_template(template: &str, args: &[(&str, &str)]) -> String {
    if args.is_empty() || !template.contains('{') {
        return template.to_owned();
    }
    let mut out = String::with_capacity(template.len() + 16);
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        let after_open = &rest[open + 1..];
        if let Some(close) = after_open.find('}') {
            let token = &after_open[..close];
            if !token.is_empty()
                && !token.contains('{')
                && !token.chars().any(char::is_whitespace)
            {
                if let Some(&(_, val)) = args.iter().find(|&&(k, _)| k == token) {
                    out.push_str(val);
                    rest = &after_open[close + 1..];
                    continue;
                }
            }
        }
        out.push('{');
        rest = after_open;
    }
    out.push_str(rest);
    out
}

/// Built-in studio supplemental translations retained as a secondary fallback when callers load
/// minimal/custom JSON directories in tests. Authoritative `.json` bundles take precedence.
fn supplemental_studio_tr(lang: Language, key: &str) -> Option<&'static str> {
    match lang {
        Language::English => None,
        Language::SimplifiedChinese => match key {
            "Sidebar" => Some("侧边栏"),
            "Grid" => Some("网格"),
            "Light Table" => Some("观片台"),
            "Crop" => Some("裁剪"),
            "Crop & Geometry" => Some("裁剪与几何校正"),
            "Import" => Some("导入"),
            "Export" => Some("导出"),
            "Browser" => Some("胶片条"),
            "Fullscreen" => Some("全屏"),
            "Library" => Some("图库"),
            "Develop" => Some("冲洗"),
            "Edit" => Some("调色"),
            "Combine" => Some("合成"),
            "Half-Frame Pair…" => Some("半格双联组…"),
            "Double Exposure…" => Some("多重曝光…"),
            "Date" => Some("拍摄日期"),
            "Imported" => Some("导入时间"),
            "Name" => Some("文件名"),
            "Rating" => Some("星级"),
            "File Size" => Some("文件大小"),
            "Sort Direction" => Some("排序方向"),
            "Compare Split" => Some("分屏比对"),
            "Right-click toggles full Original vs Process" => Some("右键切换整幅原片 / 冲印对比"),
            "Paste Settings" => Some("粘贴设置"),
            "Undo" => Some("撤销"),
            "Redo" => Some("重做"),
            "More Actions" => Some("更多操作"),
            "Edit History…" => Some("编辑历史…"),
            "Copy Settings & Presets…" => Some("复制设置与预设…"),
            "Reset Active Surface" => Some("重置当前面板"),
            "Canvas Colour Space (GamutProof)" => Some("画布色彩空间（软打样）"),
            "Settings…" => Some("设置…"),
            "No Film Simulation" => Some("未启用胶片模拟"),
            "Developed" => Some("已冲洗"),
            "Developing" => Some("冲洗中"),
            "GPU 16f" => Some("GPU 16位浮点"),
            "Cycle Colour Label" => Some("切换颜色标签"),
            "Fit" => Some("适合窗口"),
            "ORIGINAL" => Some("原片"),
            "BEFORE" => Some("冲印前"),
            "AFTER" => Some("冲印后"),
            "Apply" => Some("应用"),
            "Drop a RAW or raster photograph to begin developing." => Some("拖入 RAW 或位图照片即可开始暗房冲洗。"),
            "Drop RAW / Raster / .spkcatalog / .cube / .lcp to Open" => Some("释放以打开 RAW / 图像 / .spkcatalog / .cube / .lcp"),
            "Histogram" => Some("直方图"),
            "Shadow Clip" => Some("死黑裁切"),
            "Highlight Clip" => Some("高光裁切"),
            "Layers" => Some("图层与蒙版"),
            "Film" => Some("胶片底片"),
            "Subject" => Some("主体"),
            "Background" => Some("背景"),
            "People" => Some("人物"),
            "All People" => Some("全部人物"),
            "Person" => Some("人物"),
            "Brush" => Some("画笔"),
            "Linear Gradient" => Some("线性渐变"),
            "Radial Gradient" => Some("径向渐变"),
            "Eraser" => Some("橡皮擦"),
            "Size" => Some("大小"),
            "Hardness" => Some("硬度"),
            "Flow" => Some("流量"),
            "Delete Layer" => Some("删除图层"),
            "New Repair Layer" => Some("新建除尘修复层"),
            "New Mask Layer" => Some("新建局部蒙版"),
            "Scene" => Some("场景光"),
            "Finished" => Some("成片"),
            "Left Frame" => Some("左半格"),
            "Right Frame" => Some("右半格"),
            "Partner" => Some("配对底片"),
            "Swap Frames" => Some("左右互换"),
            "Top Exposure" => Some("上层曝光"),
            "Bottom Exposure" => Some("下层曝光"),
            "Balance" => Some("曝光平衡"),
            "Top's share" => Some("上层占比"),
            "Pre-Film" => Some("胶片前"),
            "Dust" => Some("灰尘点"),
            "Scratch" => Some("划痕"),
            "Scratches" => Some("划痕"),
            "Watermark" => Some("水印"),
            "Opacity" => Some("不透明度"),
            "Feather" => Some("羽化"),
            "Invert Mask" => Some("反相蒙版"),
            "Duplicate Mask" => Some("复制蒙版"),
            "Clear Mask" => Some("清空蒙版"),
            "Rubylith Overlay" => Some("红膜预览 (M)"),
            "Keep As Is" => Some("保持当前位置"),
            "Lens geometry changed since mask creation." => Some("创建蒙版后镜头几何校正已更改。"),
            "Mask Parts" => Some("蒙版组件"),
            "+ Add" => Some("+ 相加"),
            "− Sub" => Some("− 相减"),
            "∩ Int" => Some("∩ 交集"),
            "Scene Light Adjustments (CAT16 Pre-Film)" => Some("场景光局部调整（胶片前 CAT16）"),
            "Finished Picture Local Adjustments" => Some("成片局部二级调色"),
            "Pre-Film Dust & Scratch Repair" => Some("胶片前灰尘与划痕修复"),
            "Sensitivity" => Some("检测灵敏度"),
            "Show Outlines" => Some("显示修复轮廓"),
            "Find Automatically" => Some("自动检测灰尘划痕"),
            "Watermark Placement" => Some("水印排版与锚点"),
            "Full image" => Some("成片图层"),
            "Base (Before Film)" => Some("底片曝光前"),
            "Text" => Some("文字水印"),
            "Picture" => Some("图片水印"),
            "Choose Image…" => Some("选择图片…"),
            "Anchor" => Some("九宫格锚点"),
            "Highlights" => Some("高光"),
            "Midtones" => Some("中间调"),
            "Shadows" => Some("阴影"),
            "Luminance" => Some("明度"),
            "Master" => Some("全局主轮"),
            "None" => Some("无偏移"),
            "Reset" => Some("重置"),
            "Point" => Some("控制点"),
            "Parametric" => Some("参数区间"),
            "Luma" => Some("明度"),
            "Red" => Some("红"),
            "Green" => Some("绿"),
            "Blue" => Some("蓝"),
            "Splits" => Some("区间分割点"),
            "Lights" => Some("亮调"),
            "Darks" => Some("暗调"),
            "Input" => Some("输入"),
            "Output" => Some("输出"),
            "Studio" => Some("返回工作室"),
            "Landscape" => Some("横向"),
            "Portrait" => Some("纵向"),
            "Drag" => Some("拖拽"),
            "Click" => Some("拾取"),
            "3× Loupe" => Some("3× 放大镜"),
            "1:1 mm" => Some("1:1 真实毫米"),
            "Arrange" => Some("排列"),
            "Tidy Up" => Some("整齐排列"),
            "Random" => Some("随机分布"),
            "Scatter" => Some("自然散落"),
            "Take All Off" => Some("清空台面"),
            "Lamp" => Some("背光灯"),
            "Poster / Contact Sheet…" => Some("导出海报 / 印相样张…"),
            "Rail" => Some("底片栏"),
            "On Table" => Some("台面底片"),
            "Gallery Poster (2400 px JPEG)" => Some("画廊海报 (2400 px JPEG)"),
            "Contact Sheet + Pad (PNG)" => Some("带灯箱接触印相页 (PNG)"),
            "Flat Contact Sheet (JPEG)" => Some("纯底片接触印相页 (JPEG)"),
            "Save Sheet…" => Some("保存印相页…"),
            "Saved to" => Some("已保存至"),
            _ => None,
        },
        Language::TraditionalChinese => match key {
            "Sidebar" => Some("側邊欄"),
            "Grid" => Some("網格"),
            "Light Table" => Some("觀片台"),
            "Crop" => Some("裁切"),
            "Crop & Geometry" => Some("裁切與幾何校正"),
            "Import" => Some("匯入"),
            "Export" => Some("匯出"),
            "Browser" => Some("底片列"),
            "Fullscreen" => Some("全螢幕"),
            "Library" => Some("圖庫"),
            "Develop" => Some("沖洗"),
            "Edit" => Some("調色"),
            "Combine" => Some("合成"),
            "Half-Frame Pair…" => Some("半格雙聯組…"),
            "Double Exposure…" => Some("多重曝光…"),
            "Date" => Some("拍攝日期"),
            "Imported" => Some("匯入時間"),
            "Name" => Some("檔名"),
            "Rating" => Some("星級"),
            "File Size" => Some("檔案大小"),
            "Sort Direction" => Some("排序方向"),
            "Compare Split" => Some("分割比對"),
            "Right-click toggles full Original vs Process" => Some("右鍵切換整幅原片 / 沖印對比"),
            "Paste Settings" => Some("貼上設定"),
            "Undo" => Some("復原"),
            "Redo" => Some("重做"),
            "More Actions" => Some("更多操作"),
            "Edit History…" => Some("編輯紀錄…"),
            "Copy Settings & Presets…" => Some("複製設定與預設…"),
            "Reset Active Surface" => Some("重設目前面板"),
            "Canvas Colour Space (GamutProof)" => Some("畫布色彩空間（軟打樣）"),
            "Settings…" => Some("設定…"),
            "No Film Simulation" => Some("未啟用軟片模擬"),
            "Developed" => Some("已沖洗"),
            "Developing" => Some("沖洗中"),
            "GPU 16f" => Some("GPU 16位浮點"),
            "Cycle Colour Label" => Some("切換顏色標籤"),
            "Fit" => Some("適合視窗"),
            "ORIGINAL" => Some("原片"),
            "BEFORE" => Some("沖印前"),
            "AFTER" => Some("沖印後"),
            "Apply" => Some("套用"),
            "Drop a RAW or raster photograph to begin developing." => Some("拖入 RAW 或點陣圖照片即可開始暗房沖洗。"),
            "Drop RAW / Raster / .spkcatalog / .cube / .lcp to Open" => Some("放開以開啟 RAW / 影像 / .spkcatalog / .cube / .lcp"),
            "Histogram" => Some("直方圖"),
            "Shadow Clip" => Some("死黑裁切"),
            "Highlight Clip" => Some("高光裁切"),
            "Layers" => Some("圖層與遮罩"),
            "Film" => Some("軟片底片"),
            "Subject" => Some("主體"),
            "Background" => Some("背景"),
            "People" => Some("人物"),
            "All People" => Some("全部人物"),
            "Person" => Some("人物"),
            "Brush" => Some("筆刷"),
            "Linear Gradient" => Some("線性漸層"),
            "Radial Gradient" => Some("放射漸層"),
            "Eraser" => Some("橡皮擦"),
            "Size" => Some("大小"),
            "Hardness" => Some("硬度"),
            "Flow" => Some("流量"),
            "Delete Layer" => Some("刪除圖層"),
            "New Repair Layer" => Some("新增除塵修復層"),
            "New Mask Layer" => Some("新增局部遮罩"),
            "Scene" => Some("場景光"),
            "Finished" => Some("成片"),
            "Left Frame" => Some("左半格"),
            "Right Frame" => Some("右半格"),
            "Partner" => Some("配對底片"),
            "Swap Frames" => Some("左右互換"),
            "Top Exposure" => Some("上層曝光"),
            "Bottom Exposure" => Some("下層曝光"),
            "Balance" => Some("曝光平衡"),
            "Top's share" => Some("上層佔比"),
            "Pre-Film" => Some("軟片前"),
            "Dust" => Some("灰塵點"),
            "Scratch" => Some("刮痕"),
            "Scratches" => Some("刮痕"),
            "Watermark" => Some("浮水印"),
            "Opacity" => Some("不透明度"),
            "Feather" => Some("羽化"),
            "Invert Mask" => Some("反轉遮罩"),
            "Duplicate Mask" => Some("複製遮罩"),
            "Clear Mask" => Some("清空遮罩"),
            "Rubylith Overlay" => Some("紅膜預覽 (M)"),
            "Keep As Is" => Some("維持目前位置"),
            "Lens geometry changed since mask creation." => Some("建立遮罩後鏡頭幾何校正已變更。"),
            "Mask Parts" => Some("遮罩組件"),
            "+ Add" => Some("+ 相加"),
            "− Sub" => Some("− 相減"),
            "∩ Int" => Some("∩ 交集"),
            "Scene Light Adjustments (CAT16 Pre-Film)" => Some("場景光局部調整（軟片前 CAT16）"),
            "Finished Picture Local Adjustments" => Some("成片局部二級調色"),
            "Pre-Film Dust & Scratch Repair" => Some("軟片前灰塵與刮痕修復"),
            "Sensitivity" => Some("偵測靈敏度"),
            "Show Outlines" => Some("顯示修復輪廓"),
            "Find Automatically" => Some("自動偵測灰塵刮痕"),
            "Watermark Placement" => Some("浮水印排版與錨點"),
            "Full image" => Some("成片圖層"),
            "Base (Before Film)" => Some("底片曝光前"),
            "Text" => Some("文字浮水印"),
            "Picture" => Some("圖片浮水印"),
            "Choose Image…" => Some("選擇圖片…"),
            "Anchor" => Some("九宮格錨點"),
            "Highlights" => Some("高光"),
            "Midtones" => Some("中間調"),
            "Shadows" => Some("陰影"),
            "Luminance" => Some("明度"),
            "Master" => Some("全域主輪"),
            "None" => Some("無偏移"),
            "Reset" => Some("重設"),
            "Point" => Some("控制點"),
            "Parametric" => Some("參數區間"),
            "Luma" => Some("明度"),
            "Red" => Some("紅"),
            "Green" => Some("綠"),
            "Blue" => Some("藍"),
            "Splits" => Some("區間分割點"),
            "Lights" => Some("亮調"),
            "Darks" => Some("暗調"),
            "Input" => Some("輸入"),
            "Output" => Some("輸出"),
            "Studio" => Some("返回工作室"),
            "Landscape" => Some("橫向"),
            "Portrait" => Some("縱向"),
            "Drag" => Some("拖曳"),
            "Click" => Some("選取"),
            "3× Loupe" => Some("3× 放大鏡"),
            "1:1 mm" => Some("1:1 真實公釐"),
            "Arrange" => Some("排列"),
            "Tidy Up" => Some("整齊排列"),
            "Random" => Some("隨機分佈"),
            "Scatter" => Some("自然散落"),
            "Take All Off" => Some("清空檯面"),
            "Lamp" => Some("背光燈"),
            "Poster / Contact Sheet…" => Some("匯出海報 / 印相樣張…"),
            "Rail" => Some("底片欄"),
            "On Table" => Some("檯面底片"),
            "Gallery Poster (2400 px JPEG)" => Some("藝廊海報 (2400 px JPEG)"),
            "Contact Sheet + Pad (PNG)" => Some("含燈箱接觸印相頁 (PNG)"),
            "Flat Contact Sheet (JPEG)" => Some("純底片接觸印相頁 (JPEG)"),
            "Save Sheet…" => Some("儲存印相頁…"),
            "Saved to" => Some("已儲存至"),
            _ => None,
        },
        Language::Japanese => match key {
            "Sidebar" => Some("サイドバー"),
            "Grid" => Some("グリッド"),
            "Light Table" => Some("ライトテーブル"),
            "Crop" => Some("クロップ"),
            "Import" => Some("読み込み"),
            "Export" => Some("書き出し"),
            "Browser" => Some("フィルムストリップ"),
            "Fullscreen" => Some("フルスクリーン"),
            "Library" => Some("ライブラリ"),
            "Develop" => Some("現像"),
            "Edit" => Some("調整"),
            "Combine" => Some("合成"),
            "Date" => Some("撮影日"),
            "Imported" => Some("読み込み日"),
            "Name" => Some("ファイル名"),
            "Rating" => Some("レーティング"),
            "File Size" => Some("サイズ"),
            "Compare Split" => Some("分割比較"),
            "Paste Settings" => Some("設定をペースト"),
            "Undo" => Some("取り消し"),
            "Redo" => Some("やり直し"),
            "No Film Simulation" => Some("フィルム無効"),
            "Developed" => Some("現像済"),
            "Developing" => Some("現像中"),
            "Fit" => Some("フィット"),
            "ORIGINAL" => Some("オリジナル"),
            "BEFORE" => Some("補正前"),
            "AFTER" => Some("補正後"),
            "Histogram" => Some("ヒストグラム"),
            "Layers" => Some("レイヤー"),
            "Film" => Some("フィルム"),
            "Highlights" => Some("ハイライト"),
            "Midtones" => Some("ミッドトーン"),
            "Shadows" => Some("シャドウ"),
            "Luminance" => Some("輝度"),
            "Reset" => Some("リセット"),
            "Point" => Some("ポイント"),
            "Parametric" => Some("パラメトリック"),
            "Studio" => Some("スタジオへ戻る"),
            "3× Loupe" => Some("3× ルーペ"),
            "Lamp" => Some("バックライト"),
            "Rail" => Some("フィルム一覧"),
            "On Table" => Some("テーブル上"),
            "Save Sheet…" => Some("シートを保存…"),
            _ => None,
        },
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::AssetLocator;

    static ENV_LOCALE_LOCK: Mutex<()> = Mutex::new(());

    fn builtin_i18n_dir() -> PathBuf {
        AssetLocator::discover()
            .expect("discover assets")
            .spektralab_assets_dir()
            .join("i18n")
    }

    #[test]
    fn windows_locale_normalization_covers_cjk_english_and_external_bcp47() {
        assert_eq!(normalize_bcp47_locale("zh-CN"), "zh-Hans");
        assert_eq!(normalize_bcp47_locale("zh_CN.UTF-8"), "zh-Hans");
        assert_eq!(normalize_bcp47_locale("zh-SG"), "zh-Hans");
        assert_eq!(normalize_bcp47_locale("zh-Hans-CN"), "zh-Hans");
        assert_eq!(normalize_bcp47_locale("zh"), "zh-Hans");

        assert_eq!(normalize_bcp47_locale("zh-TW"), "zh-Hant");
        assert_eq!(normalize_bcp47_locale("zh-HK"), "zh-Hant");
        assert_eq!(normalize_bcp47_locale("zh-MO"), "zh-Hant");
        assert_eq!(normalize_bcp47_locale("zh_Hant_HK"), "zh-Hant");

        assert_eq!(normalize_bcp47_locale("ja"), "ja");
        assert_eq!(normalize_bcp47_locale("ja-JP"), "ja");
        assert_eq!(normalize_bcp47_locale("en-US"), "en");
        assert_eq!(normalize_bcp47_locale("en_GB.UTF-8"), "en");
        assert_eq!(normalize_bcp47_locale("POSIX"), "en");
        assert_eq!(normalize_bcp47_locale(""), "en");

        assert_eq!(normalize_bcp47_locale("ko-KR"), "ko-KR");
        assert_eq!(normalize_bcp47_locale("de_de.UTF-8"), "de-DE");
        assert_eq!(normalize_bcp47_locale("fr_ca"), "fr-CA");
        assert_eq!(normalize_bcp47_locale("fr-FR"), "fr-FR");

        let sys = detect_windows_system_locale();
        assert!(!sys.is_empty());
    }

    #[test]
    fn external_fifth_and_sixth_locales_multistage_fallback_and_cycle_guard() {
        let tmp = tempfile::tempdir().expect("tempdir");

        // 1. Flat format (`ko.json`) with optional `__meta__`
        let ko_flat = r#"{
            "__meta__": { "fonts": ["Malgun Gothic"] },
            "Export": "내보내기",
            "Format {the develop tab}": "포맷"
        }"#;
        std::fs::write(tmp.path().join("ko.json"), ko_flat).expect("write ko.json");

        // 2. Rich manifest parent (`fr.json`) + regional child (`fr-CA.json`) -> `fr-CA -> fr -> en`
        let fr_manifest = r#"{
            "_meta": {
                "code": "fr",
                "native_name": "Français",
                "english_name": "French",
                "fallback": ["en"],
                "fonts": ["Segoe UI"],
                "rtl": false
            },
            "strings": {
                "Export": "Exporter",
                "Import": "Importer",
                "Develop": "Développer"
            },
            "plurals": {
                "%d photos": {
                    "one": "%d photo",
                    "other": "%d photos"
                }
            }
        }"#;
        let fr_ca_manifest = r#"{
            "_meta": {
                "code": "fr-CA",
                "native_name": "Français (Canada)",
                "english_name": "French (Canada)",
                "fallback": ["fr", "en"]
            },
            "strings": {
                "Export": "Exporter (Québec)"
            }
        }"#;
        std::fs::write(tmp.path().join("fr.json"), fr_manifest).expect("write fr.json");
        std::fs::write(tmp.path().join("fr-CA.json"), fr_ca_manifest).expect("write fr-CA.json");

        let store = I18nStore::load_with_external_dirs(&builtin_i18n_dir(), &[tmp.path()], "ko-KR")
            .expect("load with external dirs");

        // Prefix resolution `ko-KR` -> `ko`
        assert_eq!(store.active_locale_code(), "ko");
        assert_eq!(store.language(), Language::English);
        let ko_desc = store.active_locale_descriptor();
        assert_eq!(ko_desc.native_name, "한국어");
        assert!(!ko_desc.is_builtin);
        assert_eq!(ko_desc.font_families, vec!["Malgun Gothic".to_owned()]);
        assert_eq!(store.tr("Export"), "내보내기");
        assert_eq!(store.tr("Format {the develop tab}"), "포맷");
        assert_eq!(store.tr("Format"), "포맷");
        assert!(store.has_translation_in_active("Export"));
        assert!(store.has_translation_in_active("Format {the develop tab}"));
        assert!(
            store.has_translation_in_active("Format"),
            "bare stem key must report translated when disambiguated key exists in pack"
        );
        assert!(!store.has_translation_in_active("Histogram"));
        assert_eq!(store.tr("Histogram"), "Histogram");

        // Available locales order: 4 built-ins in fixed order + sorted external codes (`fr`, `fr-CA`, `ko`)
        let codes: Vec<String> = store
            .available_locales()
            .into_iter()
            .map(|d| d.code)
            .collect();
        assert_eq!(
            codes,
            vec!["en", "zh-Hans", "zh-Hant", "ja", "fr", "fr-CA", "ko"]
        );

        // Multi-stage fallback `fr-CA -> fr -> en`
        assert!(store.set_locale_code("fr-CA"));
        assert_eq!(store.active_locale_code(), "fr-CA");
        assert_eq!(store.tr("Export"), "Exporter (Québec)");
        assert_eq!(store.tr("Import"), "Importer"); // from `fr`
        assert_eq!(store.tr("Histogram"), "Histogram"); // from `en`
        assert!(store.has_translation_in_active("Export"));
        assert!(store.has_translation_in_active("Import")); // non-English fallback `fr` counts!
        assert!(!store.has_translation_in_active("Histogram")); // terminal `en` does NOT count!

        // Cycle protection (`cyc-AA <-> cyc-BB`) must terminate cleanly and fall back to `en`
        store
            .register_locale_pack_json(
                "cyc-AA",
                r#"{"_meta":{"code":"cyc-AA","fallback":["cyc-BB"]},"strings":{"OnlyA":"ValA"}}"#,
                None,
            )
            .expect("register cyc-AA");
        store
            .register_locale_pack_json(
                "cyc-BB",
                r#"{"_meta":{"code":"cyc-BB","fallback":["cyc-AA"]},"strings":{"OnlyB":"ValB"}}"#,
                None,
            )
            .expect("register cyc-BB");
        assert!(store.set_locale_code("cyc-AA"));
        assert_eq!(store.tr("OnlyA"), "ValA");
        assert_eq!(store.tr("OnlyB"), "ValB");
        assert_eq!(store.tr("Export"), "Export");

        // Unknown non-system locale returns `false` and preserves current locale
        assert!(!store.set_locale_code("zz-ZZ"));
        assert_eq!(store.active_locale_code(), "cyc-AA");

        // CJK regional aliases & `"system"`
        assert!(store.set_locale_code("zh-CN"));
        assert_eq!(store.active_locale_code(), "zh-Hans");
        assert_eq!(store.language(), Language::SimplifiedChinese);

        assert!(store.set_locale_code("zh-HK"));
        assert_eq!(store.active_locale_code(), "zh-Hant");
        assert_eq!(store.language(), Language::TraditionalChinese);

        assert!(store.set_locale_code("system"));
    }

    #[test]
    fn hot_reload_external_packs_and_env_dir_automount() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let store = I18nStore::load_with_external_dirs(&builtin_i18n_dir(), &[tmp.path()], "en")
            .expect("load empty external dir");
        assert_eq!(store.available_locales().len(), 4);

        // Add `de.json` at runtime and hot-reload
        std::fs::write(
            tmp.path().join("de.json"),
            r#"{"Export": "Exportieren", "Import": "Importieren"}"#,
        )
        .expect("write de.json");
        assert_eq!(store.reload_external_packs().expect("reload 1"), 1);
        assert!(store.set_locale_code("de-DE"));
        assert_eq!(store.active_locale_code(), "de");
        assert_eq!(store.tr("Export"), "Exportieren");

        // Modify `de.json` on disk and hot-reload
        std::fs::write(
            tmp.path().join("de.json"),
            r#"{"Export": "Ausgeben", "Import": "Importieren"}"#,
        )
        .expect("update de.json");
        assert_eq!(store.reload_external_packs().expect("reload updated"), 1);
        assert_eq!(store.tr("Export"), "Ausgeben");

        // Remove `de.json` while active -> gracefully falls back to `en`
        std::fs::remove_file(tmp.path().join("de.json")).expect("remove de.json");
        assert_eq!(store.reload_external_packs().expect("reload empty"), 0);
        assert_eq!(store.active_locale_code(), "en");
        assert_eq!(store.language(), Language::English);

        // Verify `SPEKTRALAB_WINRUST_LOCALE_DIR` auto-mount in `load_from_dir` under mutex guard
        let _guard = ENV_LOCALE_LOCK.lock().expect("env mutex");
        let env_tmp = tempfile::tempdir().expect("env tempdir");
        std::fs::write(env_tmp.path().join("es.json"), r#"{"Export": "Exportar"}"#)
            .expect("write es.json");
        let prev = std::env::var_os("SPEKTRALAB_WINRUST_LOCALE_DIR");
        std::env::set_var("SPEKTRALAB_WINRUST_LOCALE_DIR", env_tmp.path());
        assert_eq!(
            default_user_locales_dir().as_deref(),
            Some(env_tmp.path())
        );
        let auto_store =
            I18nStore::load_from_dir(&builtin_i18n_dir(), Language::English).expect("auto-mount");
        match prev {
            Some(v) => std::env::set_var("SPEKTRALAB_WINRUST_LOCALE_DIR", v),
            None => std::env::remove_var("SPEKTRALAB_WINRUST_LOCALE_DIR"),
        }
        assert!(auto_store.set_locale_code("es-ES"));
        assert_eq!(auto_store.tr("Export"), "Exportar");
    }

    #[test]
    fn positional_named_and_cldr_plural_placeholders_preserve_trailing_tokens() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let store = I18nStore::load_with_external_dirs(&builtin_i18n_dir(), &[tmp.path()], "en")
            .expect("load store");

        // Positional `{0}`..`{9}`, `%1$@`, `%@`, `%d`, including trailing `{0}` (must NOT be stripped as xcstrings!)
        store
            .register_locale_pack_json(
                "ru",
                r#"{
                    "_meta": { "code": "ru", "native_name": "Русский", "english_name": "Russian" },
                    "strings": {
                        "Step {0}": "Шаг {0}",
                        "Pair {1} then {0} {order note}": "Пара {1} затем {0}",
                        "Exported {count} to {dir} {toast note}": "Экспортировано {count} в {dir}"
                    },
                    "plurals": {
                        "%d frames": {
                            "one": "%d кадр",
                            "few": "%d кадра",
                            "many": "%d кадров",
                            "other": "%d кадров"
                        }
                    }
                }"#,
                None,
            )
            .expect("register ru");

        store
            .register_locale_pack_json(
                "ar",
                r#"{
                    "_meta": { "code": "ar", "rtl": true },
                    "plurals": {
                        "%d frames": {
                            "zero": "لا إطارات",
                            "one": "إطار واحد",
                            "two": "إطاران",
                            "few": "%d إطارات",
                            "many": "%d إطارًا",
                            "other": "%d إطار"
                        }
                    }
                }"#,
                None,
            )
            .expect("register ar");

        assert!(store.set_locale_code("ru"));
        assert_eq!(store.tr_fmt("Step {0}", &["7"]), "Шаг 7");
        assert_eq!(
            store.tr_fmt("Pair {1} then {0} {order note}", &["A", "B"]),
            "Пара B затем A"
        );
        // Single-pass safety: `{1}` inside arg 0 is never re-expanded
        assert_eq!(store.tr_fmt("Step {0}", &["{1}", "BOOM"]), "Шаг {1}");
        assert_eq!(
            store.tr_named(
                "Exported {count} to {dir} {toast note}",
                &[("count", "12"), ("dir", "D:\\Exports\\Roll {Final}")]
            ),
            "Экспортировано 12 в D:\\Exports\\Roll {Final}"
        );
        assert_eq!(
            store.tr_named("Preset: {name}", &[("name", "Portra {Warm}")]),
            "Preset: Portra {Warm}"
        );
        store.set_language(Language::SimplifiedChinese);
        assert_eq!(
            store.tr_fmt("Saved to %@", &["D:\\Exports\\Roll {Final}"]),
            "已保存至 D:\\Exports\\Roll {Final}"
        );
        assert_eq!(
            store.tr_plural("%d items in %@", 3, &["3", "Selects {Best}"]),
            "3 items in Selects {Best}"
        );
        assert!(store.set_locale_code("ru"));

        assert_eq!(store.tr_plural("%d frames", 1, &[]), "1 кадр");
        assert_eq!(store.tr_plural("%d frames", 2, &[]), "2 кадра");
        assert_eq!(store.tr_plural("%d frames", 5, &[]), "5 кадров");
        assert_eq!(store.tr_plural("%d frames", 11, &[]), "11 кадров");
        assert_eq!(store.tr_plural("%d frames", 21, &[]), "21 кадр");

        assert!(store.set_locale_code("ar"));
        assert!(store.active_locale_descriptor().rtl);
        assert_eq!(store.tr_plural("%d frames", 0, &[]), "لا إطارات");
        assert_eq!(store.tr_plural("%d frames", 1, &[]), "إطار واحد");
        assert_eq!(store.tr_plural("%d frames", 2, &[]), "إطاران");
        assert_eq!(store.tr_plural("%d frames", 5, &[]), "5 إطارات");
        assert_eq!(store.tr_plural("%d frames", 15, &[]), "15 إطارًا");
        assert_eq!(store.tr_plural("%d frames", 100, &[]), "100 إطار");

        // Built-in English `.xcstrings` stripping & plural fallback
        store.set_language(Language::English);
        assert_eq!(store.tr("Format {the develop tab}"), "Format");
        assert_eq!(store.tr_fmt("%@ watermarks {on a photo}", &["3"]), "3 watermarks");
        assert_eq!(store.tr_plural("%d photos", 1, &[]), "1 photo");
        assert_eq!(store.tr_plural("%d photos", 4, &[]), "4 photos");
    }

    #[test]
    fn builtin_chinese_windows_terminology_template_export_and_sync_from() {
        let store =
            I18nStore::load_with_external_dirs(&builtin_i18n_dir(), &[], "zh-Hans").expect("load");
        assert_eq!(store.tr("Show in Finder"), "在文件资源管理器中显示");
        assert_eq!(store.tr("Trash"), "回收站");
        assert!(store
            .tr("Hold ⌘ and drag along the picture where it should be level, or upright, to straighten it.")
            .contains("Ctrl"));

        store.set_language(Language::TraditionalChinese);
        assert_eq!(store.tr("Show in Finder"), "在檔案總管中顯示");
        assert_eq!(store.tr("Trash"), "資源回收筒");

        let zh_hans_audit = store.audit_locale("zh-Hans");
        let zh_hant_audit = store.audit_locale("zh-Hant");
        assert!((zh_hans_audit.coverage_pct - 100.0).abs() < 1e-4);
        assert!((zh_hant_audit.coverage_pct - 100.0).abs() < 1e-4);

        // Template export & roundtrip audit
        let tpl = store.export_locale_template_json("ko", "", "");
        let registered = store
            .register_locale_pack_json("ko", &tpl, None)
            .expect("register exported template");
        assert_eq!(registered, "ko");
        let empty_audit = store.audit_locale("ko");
        assert_eq!(empty_audit.translated_keys, 0);
        assert_eq!(empty_audit.coverage_pct, 0.0);

        // `sync_from` mirrors external packs and active locale into a secondary `I18nStore`
        let replica =
            I18nStore::load_with_external_dirs(&builtin_i18n_dir(), &[], "en").expect("replica");
        store
            .register_locale_pack_json("ko", r#"{"Export": "내보내기"}"#, None)
            .expect("register ko translation");
        assert!(store.set_locale_code("ko"));
        replica.sync_from(&store);
        assert_eq!(replica.active_locale_code(), "ko");
        assert_eq!(replica.tr("Export"), "내보내기");

        // Verify zero stray ASCII spaces between Han characters across zh-Hans and zh-Hant bundles
        fn has_han_ascii_space_han(s: &str) -> bool {
            let chars: Vec<char> = s.chars().collect();
            for i in 0..chars.len() {
                if ('\u{4E00}'..='\u{9FFF}').contains(&chars[i]) {
                    let mut j = i + 1;
                    while j < chars.len() && chars[j] == ' ' {
                        j += 1;
                    }
                    if j > i + 1 && j < chars.len() && ('\u{4E00}'..='\u{9FFF}').contains(&chars[j])
                    {
                        return true;
                    }
                }
            }
            false
        }

        for lang in [Language::SimplifiedChinese, Language::TraditionalChinese] {
            let table = store.builtin_tables.get(&lang).expect("builtin zh table");
            for (k, v) in table {
                assert!(
                    !has_han_ascii_space_han(v),
                    "stray Han-space-Han found in {} for key {:?}: {:?}",
                    lang.code(),
                    k,
                    v
                );
            }
        }

        store.set_language(Language::SimplifiedChinese);
        assert_eq!(store.tr("Letter {a paper size}"), "美标信纸 (Letter)");
        assert_eq!(store.tr("Legal {a paper size}"), "美标法律纸 (Legal)");
        assert_eq!(store.tr("Tabloid {a paper size}"), "小报对开 (Tabloid)");
        assert_eq!(store.tr("SpektraLab is up to date"), "SpektraLab-WinRust 已是最新版本");
        assert!(store
            .tr("The SpektraLab engine is a C++/Metal implementation derived from spektrafilm by Andrea Volpato (GPL-3.0-or-later).")
            .contains("Direct3D 12"));
    }
}
