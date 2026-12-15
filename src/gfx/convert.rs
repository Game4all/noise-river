//! Maps `slang-shady` descriptions to wgpu. Plain functions, since both types are foreign. The
//! matches are exhaustive, so a new variant fails the build here.

use slang_shady::{
    convert::{TryToBindingType, WgpuConversionError},
    types::{BindingKind, ShaderStage},
};

/// `Err` holds why the binding has no wgpu equivalent.
pub fn binding_type(kind: BindingKind) -> Result<wgpu::BindingType, String> {
    kind.try_to_binding_type().map_err(|error| match error {
        // we always reflect with the SPIR-V, so the crate's own hint doesn't apply
        WgpuConversionError::UnknownStorageFormat => {
            "its image format is unknown or the compiler removed it from the binary, \
             declare the format with [[vk::image_format(\"...\")]]"
                .into()
        }
        other => other.to_string(),
    })
}

pub const fn shader_stage_name(stage: ShaderStage) -> &'static str {
    match stage {
        ShaderStage::Vertex => "vertex",
        ShaderStage::Fragment => "fragment",
        ShaderStage::Compute => "compute",
    }
}
