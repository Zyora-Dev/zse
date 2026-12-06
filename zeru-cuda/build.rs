fn main() {
    // The CUDA driver library, not the runtime: the driver API lets us load
    // PTX at runtime and manage contexts explicitly, which mirrors how the
    // Metal backend compiles MSL. Linking the runtime would pull in a much
    // larger surface for no benefit.
    println!("cargo:rustc-link-lib=dylib=cuda");
    for p in ["/usr/local/cuda/lib64", "/usr/local/cuda/lib64/stubs",
              "/usr/lib/x86_64-linux-gnu"] {
        println!("cargo:rustc-link-search=native={p}");
    }
}
