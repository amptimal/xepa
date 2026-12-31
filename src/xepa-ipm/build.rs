fn main() {
    #[cfg(target_os = "macos")]
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo:rerun-if-changed=src/accelerate.c");
        cc::Build::new()
            .file("src/accelerate.c")
            .compile("xepa_sparse");
        println!("cargo:rustc-link-lib=framework=Accelerate");
        println!("cargo:rustc-cfg=xepa_accelerate");
    }
    println!("cargo:rustc-check-cfg=cfg(xepa_accelerate)");
}
