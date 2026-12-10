use std::fs;

use build_rs::{input, output};
use slang_shady_build::{SlangCompile, SlangCompileError, WGPU_SPIRV_FLAGS};

const SHADER_DIR: &str = "assets/shaders";
const COMPILED_DIR: &str = "shaders";

/// Compiles each top-level `assets/shaders/*.slang` to `.spv` and `.json` in `OUT_DIR`.
fn main() {
    let manifest_dir = input::cargo_manifest_dir();
    let shader_dir = manifest_dir.join(SHADER_DIR);
    let out_dir = input::out_dir().join(COMPILED_DIR);

    output::rerun_if_changed(&shader_dir);
    output::rerun_if_env_changed("SLANGC");

    // OUT_DIR persists between builds: start clean so removed shaders don't get embedded
    let _ = fs::remove_dir_all(&out_dir);
    fs::create_dir_all(&out_dir).expect("Failed to create the shader output directory");

    let sources = fs::read_dir(&shader_dir)
        .expect("Failed to read the shader directory")
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "slang"));

    let slangc = SlangCompile::new()
        .flags(WGPU_SPIRV_FLAGS)
        .add_include(shader_dir.join("lib"));

    for source in sources {
        let stem = source.file_stem().unwrap().to_string_lossy();
        let spv = out_dir.join(format!("{stem}.spv"));
        let json = out_dir.join(format!("{stem}.json"));

        match slangc.compile(&source, &spv, &json) {
            Ok(()) => {}
            Err(SlangCompileError::SourceError(stderr)) => {
                // output::error panics on newlines, so we need to hack this by emitting one line per call
                output::error(&format!("slangc failed to compile {}:", source.display()));
                for line in stderr.lines() {
                    output::error(line);
                }
            }
            Err(SlangCompileError::LaunchError(err)) => {
                // slangc is not runnable, so there is no point in trying the other shaders
                output::error(&format!(
                    "Failed to find slang in the PATH or launch it from SLANGC: {err}"
                ));
                std::process::exit(1);
            }
        }
    }
}
