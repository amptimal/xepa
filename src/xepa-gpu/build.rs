fn main() {
    #[cfg(target_os = "macos")]
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo:rerun-if-changed=src/metal/device.m");
        cc::Build::new()
            .file("src/metal/device.m")
            .flag("-fobjc-arc")
            .compile("xepa_metal");
        for fw in ["Metal", "Foundation"] {
            println!("cargo:rustc-link-lib=framework={fw}");
        }
    }
}
