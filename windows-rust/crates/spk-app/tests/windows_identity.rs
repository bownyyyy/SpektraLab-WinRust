use spk_contracts::i18n::I18nStore;
use spk_contracts::AssetLocator;
use std::process::Command;

#[test]
fn windows_binary_identifies_the_fork() {
    let exe = option_env!("CARGO_BIN_EXE_SpektraLab-WinRust").expect("Windows binary target");
    for args in [&["--version"][..], &["--help"], &["cli", "tools"]] {
        let result = Command::new(exe).args(args).output().unwrap();
        assert!(result.status.success());
        let text = String::from_utf8(result.stdout).unwrap();
        assert!(text.contains("SpektraLab-WinRust"), "Unexpected {args:?} output");
        assert!(!text.contains("SpektraLab cli "));
    }
}

#[test]
fn translations_distinguish_the_port_from_upstream() {
    let path = AssetLocator::discover().unwrap().spektralab_assets_dir().join("i18n");
    let store = I18nStore::load_with_external_dirs(&path, &[], "en").unwrap();
    for code in ["en", "zh-Hans", "zh-Hant", "ja"] {
        assert!(store.set_locale_code(code));
        assert_eq!(store.tr("SpektraLab"), "SpektraLab-WinRust");
        let credits = store.tr("Built on spektrafilm");
        for name in ["JamesQiu2005", "Andrea Volpato", "CC BY-SA 4.0", "GPL-3.0-or-later"] {
            assert!(credits.contains(name), "Missing {name} in {code}");
        }
    }
}
