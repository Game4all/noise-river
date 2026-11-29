//! Runs slangc to make the SPIR-V and reflection json pair that [`crate::ShaderReflection`] reads.
//! Intended for use by build scripts.

use std::{io, path::Path, process::Command};

/// slangc flags for wgpu's Vulkan passthrough. Order matters: `-profile` applies to the
/// `-target` on its left.
pub const SPIRV_FLAGS: &[&str] = &[
    "-target",
    "spirv",
    // Pinned so a slangc update can't raise it. wgpu emits 1.5 on Vulkan 1.2. 1.4+ is needed for
    // the binding usage scan.
    "-profile",
    "spirv_1_5",
    // no glsl detour: the reflection json describes this emitter's output
    "-emit-spirv-directly",
    // entry points are looked up by name
    "-fvk-use-entrypoint-name",
];

/// Why a shader failed to compile.
#[derive(Debug)]
pub enum CompileError {
    /// slangc could not be launched (not in PATH, or a bad SLANGC)
    Launch(io::Error),
    /// source contains errors, held in the string
    Source(String),
}

/// Compiles the slang shader `source` with [`SPIRV_FLAGS`] into the binary `spv` and its reflection
/// `json`. Runs the slangc that the `SLANGC` env var points to, else `slangc` from the PATH.
pub fn compile_slang_source(
    source: &Path,
    include_dirs: &[&Path],
    spv: &Path,
    json: &Path,
) -> Result<(), CompileError> {
    let slangc = std::env::var_os("SLANGC").unwrap_or_else(|| "slangc".into());
    let mut command = Command::new(slangc);
    command.arg(source).args(SPIRV_FLAGS);
    for dir in include_dirs {
        command.arg("-I").arg(dir);
    }

    let out = command
        .arg("-o")
        .arg(spv)
        .arg("-reflection-json")
        .arg(json)
        .output()
        .map_err(CompileError::Launch)?;

    if out.status.success() {
        Ok(())
    } else {
        Err(CompileError::Source(
            String::from_utf8_lossy(&out.stderr).into_owned(),
        ))
    }
}
