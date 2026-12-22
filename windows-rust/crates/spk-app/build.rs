fn main() {
    println!("cargo:rerun-if-changed=../../assets/spektralab/icons/winrust.ico");
    println!("cargo:rerun-if-changed=../../assets/spektralab/icons/spektralab.exe.manifest");

    #[cfg(windows)]
    {
        use std::path::PathBuf;

        let manifest_dir = PathBuf::from(
            std::env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR must be set"),
        );
        let out_dir = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR must be set"));

        // Stage the `.ico` into `OUT_DIR` before invoking `rc.exe`: Windows SDK `rc.exe` is not
        // `longPathAware` and fails with `RC2135` if `CARGO_MANIFEST_DIR + ../../assets/...` > 260 chars.
        let src_ico = manifest_dir.join("../../assets/spektralab/icons/winrust.ico");
        let staged_ico = out_dir.join("winrust.ico");
        std::fs::copy(&src_ico, &staged_ico)
            .unwrap_or_else(|e| panic!("Failed staging icon from {}: {e}", src_ico.display()));

        let mut res = winresource::WindowsResource::new();
        res.set("ProductName", "SpektraLab-WinRust")
            .set("FileDescription", "SpektraLab-WinRust (Unofficial Windows port)")
            .set("InternalName", "SpektraLab-WinRust")
            .set("OriginalFilename", "SpektraLab-WinRust.exe")
            .set("CompanyName", "SpektraLab-WinRust contributors");
        res.set_icon(
            staged_ico
                .to_str()
                .expect("OUT_DIR icon path must be valid UTF-8"),
        );
        res.set_manifest(include_str!(
            "../../assets/spektralab/icons/spektralab.exe.manifest"
        ));
        res.compile()
            .expect("Failed compiling Windows icon & PerMonitorV2/UTF-8 manifest into SpektraLab-WinRust.exe");
    }
}
