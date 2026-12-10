//! Loading compiled shader modules and their reflection.

#[cfg(test)]
use std::path::PathBuf;

use std::{borrow::Cow, io, sync::Arc};

use slang_shady::ShaderReflection;

use super::{PipelineError, PipelineManager};
use crate::gfx::EmbeddedShaders;

/// Denotes the source of a shader module.
/// Can be either on disk or embedded in the executable.
pub enum ShaderSource {
    /// Embedded into the executable through rust_embed, see [`EmbeddedShaders`].
    Embedded,
    /// Points to a directory containing the compiled SPIR-V modules and reflection JSON files.
    #[cfg(test)]
    Dir(PathBuf),
}

/// A loaded shader module and what reflection says about it.
pub(super) struct ShaderModule {
    pub name: String,
    pub module: wgpu::ShaderModule,
    pub reflection: ShaderReflection,
}

impl PipelineManager {
    /// Reads one compiled shader file from the source.
    fn read_source(&self, file: &str) -> Result<Cow<'static, [u8]>, PipelineError> {
        match &self.source {
            ShaderSource::Embedded => {
                EmbeddedShaders::get(file)
                    .map(|f| f.data)
                    .ok_or_else(|| PipelineError::Io {
                        path: file.into(),
                        source: io::ErrorKind::NotFound.into(),
                    })
            }
            #[cfg(test)]
            ShaderSource::Dir(dir) => {
                use std::fs;

                let path = dir.join(file);
                fs::read(&path)
                    .map(Cow::Owned)
                    .map_err(|source| PipelineError::Io { path, source })
            }
        }
    }

    /// Loads a shader module, or returns the one that was already loaded under that name.
    pub(super) fn load_module(
        &mut self,
        device: &wgpu::Device,
        name: &str,
    ) -> Result<Arc<ShaderModule>, PipelineError> {
        if let Some(module) = self.modules.get(name) {
            return Ok(module.clone());
        }

        let bytes = self.read_source(&format!("{name}.spv"))?;
        let invalid = |source: slang_shady::ReflectionError| PipelineError::Reflection {
            module: name.to_owned(),
            source,
        };
        let words = slang_shady::get_spirv_words(&bytes).map_err(|e| invalid(e.into()))?;

        let json_file = format!("{name}.json");
        let json = self.read_source(&json_file)?;
        let json = std::str::from_utf8(&json).map_err(|e| PipelineError::Io {
            path: json_file.into(),
            source: io::Error::new(io::ErrorKind::InvalidData, e),
        })?;
        let reflection = ShaderReflection::from_sources(json, Some(&words)).map_err(invalid)?;

        let entry_points: Vec<_> = reflection
            .entry_points
            .iter()
            .map(|(name, entry)| wgpu::PassthroughShaderEntryPoint {
                name: Cow::Owned(name.clone()),
                workgroup_size: (
                    entry.workgroup_size[0],
                    entry.workgroup_size[1],
                    entry.workgroup_size[2],
                ),
            })
            .collect();

        // SAFETY: passthrough skips wgpu's validation. The words were scanned as SPIR-V by
        // `ShaderReflection::from_sources`, and every layout comes from that same binary.
        let module = unsafe {
            device.create_shader_module_passthrough(wgpu::ShaderModuleDescriptorPassthrough {
                label: Some(name),
                entry_points: Cow::Owned(entry_points),
                spirv: Some(Cow::Owned(words)),
                ..Default::default()
            })
        };

        let module = Arc::new(ShaderModule {
            name: name.to_owned(),
            module,
            reflection,
        });
        self.modules.insert(name.to_owned(), module.clone());
        Ok(module)
    }
}
