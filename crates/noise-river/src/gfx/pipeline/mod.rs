//! Loads precompiled slang SPIR-V modules, and builds render and compute pipelines from them.
//! Layouts come from each module's `<name>.spv` and `<name>.json` pair, embedded from build.rs's
//! output, or read from a directory in tests.

mod bind_groups;
mod convert;
mod error;
mod layout;
mod shader;
#[cfg(test)]
mod tests;

use std::{collections::HashMap, sync::Arc};

use bon::Builder;
use slang_shady::{EntryPoint, ShaderReflection, types::ShaderStage};

pub use self::{
    bind_groups::{BindablePass, PipelineBindGroups},
    error::PipelineError,
    layout::PipelineLayoutInfo,
    shader::ShaderSource,
};
use self::{layout::ReflectedLayout, shader::ShaderModule};

/// An entry point, by module name (file name without extension).
#[derive(Debug, Clone, Copy)]
pub struct ShaderRef<'a> {
    pub module: &'a str,
    pub entry_point: &'a str,
}

impl<'a> ShaderRef<'a> {
    pub const fn new(module: &'a str, entry_point: &'a str) -> Self {
        Self {
            module,
            entry_point,
        }
    }
}

/// A render pipeline. Its vertex buffer is one packed per-vertex buffer of the reflected inputs.
#[derive(Builder)]
pub struct RenderPipelineDesc<'a> {
    pub label: &'a str,
    pub vertex: ShaderRef<'a>,
    pub fragment: Option<ShaderRef<'a>>,
    #[builder(default)]
    pub color_targets: &'a [Option<wgpu::ColorTargetState>],
    #[builder(default)]
    pub primitive: wgpu::PrimitiveState,
}

#[derive(Builder)]
pub struct ComputePipelineDesc<'a> {
    pub label: &'a str,
    pub shader: ShaderRef<'a>,
}

/// A wrapper around a wgpu render pipeline and its layout information.
pub struct RenderPipeline {
    pub pipeline: wgpu::RenderPipeline,
    pub layout: PipelineLayoutInfo,
}

/// A wrapper around a wgpu compute pipeline, its layout information and workgroup size.
pub struct ComputePipeline {
    pub pipeline: wgpu::ComputePipeline,
    pub layout: PipelineLayoutInfo,
    pub workgroup_size: [u32; 3],
}

/// Builds pipelines, and keeps the shader modules they share.
pub struct PipelineManager {
    source: ShaderSource,
    modules: HashMap<String, Arc<ShaderModule>>,
}

impl PipelineManager {
    pub fn new(source: ShaderSource) -> Self {
        Self {
            source,
            modules: HashMap::new(),
        }
    }

    pub fn create_render_pipeline(
        &mut self,
        device: &wgpu::Device,
        desc: &RenderPipelineDesc,
    ) -> Result<RenderPipeline, PipelineError> {
        let vertex_module = self.load_module(device, desc.vertex.module)?;
        let fragment_module = desc
            .fragment
            .map(|fragment| self.load_module(device, fragment.module))
            .transpose()?;

        let vertex =
            resolve_shader_stage(&vertex_module, desc.vertex.entry_point, ShaderStage::Vertex)?;
        let (attributes, stride) = packed_vertex_attributes(vertex.entry);
        let mut stages = vec![vertex];
        if let (Some(module), Some(fragment)) = (&fragment_module, desc.fragment) {
            stages.push(resolve_shader_stage(
                module,
                fragment.entry_point,
                ShaderStage::Fragment,
            )?);
        }

        let layout = ReflectedLayout::merge(&stages)?.create(device, desc.label)?;

        let buffer = wgpu::VertexBufferLayout {
            array_stride: stride,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &attributes,
        };
        let buffers = if attributes.is_empty() {
            &[][..]
        } else {
            &[Some(buffer)][..]
        };

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(desc.label),
            layout: Some(&layout.layout),
            vertex: wgpu::VertexState {
                module: &vertex_module.module,
                entry_point: Some(desc.vertex.entry_point),
                compilation_options: Default::default(),
                buffers,
            },
            primitive: desc.primitive,
            depth_stencil: None,
            multisample: Default::default(),
            fragment: fragment_module
                .as_ref()
                .zip(desc.fragment)
                .map(|(module, fragment)| wgpu::FragmentState {
                    module: &module.module,
                    entry_point: Some(fragment.entry_point),
                    compilation_options: Default::default(),
                    targets: desc.color_targets,
                }),
            multiview_mask: None,
            cache: None,
        });

        Ok(RenderPipeline { pipeline, layout })
    }

    pub fn create_compute_pipeline(
        &mut self,
        device: &wgpu::Device,
        desc: &ComputePipelineDesc,
    ) -> Result<ComputePipeline, PipelineError> {
        let module = self.load_module(device, desc.shader.module)?;
        let stage = resolve_shader_stage(&module, desc.shader.entry_point, ShaderStage::Compute)?;
        let workgroup_size = stage.entry.workgroup_size;
        let layout = ReflectedLayout::merge(&[stage])?.create(device, desc.label)?;

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(desc.label),
            layout: Some(&layout.layout),
            module: &module.module,
            entry_point: Some(desc.shader.entry_point),
            compilation_options: Default::default(),
            cache: None,
        });

        Ok(ComputePipeline {
            pipeline,
            layout,
            workgroup_size,
        })
    }
}

/// An entry point that has been looked up and checked against the stage it is used as.
struct Stage<'a> {
    reflection: &'a ShaderReflection,
    entry: &'a EntryPoint,
    visibility: wgpu::ShaderStages,
}

fn resolve_shader_stage<'m>(
    module: &'m ShaderModule,
    entry: &str,
    stage: ShaderStage,
) -> Result<Stage<'m>, PipelineError> {
    let reflected = module.reflection.entry_points.get(entry).ok_or_else(|| {
        PipelineError::UnknownEntryPoint {
            module: module.name.clone(),
            entry: entry.to_owned(),
        }
    })?;

    if reflected.stage != Some(stage) {
        return Err(PipelineError::WrongStage {
            module: module.name.clone(),
            entry: entry.to_owned(),
            expected: convert::shader_stage_name(stage),
        });
    }

    Ok(Stage {
        reflection: &module.reflection,
        entry: reflected,
        visibility: convert::shader_stage(stage),
    })
}

/// One interleaved buffer. Attributes are already sorted by location.
fn packed_vertex_attributes(entry: &EntryPoint) -> (Vec<wgpu::VertexAttribute>, u64) {
    let mut offset = 0;
    let attributes = entry
        .vertex_inputs
        .iter()
        .map(|input| {
            let format = convert::vertex_format(input.format);
            let attribute = wgpu::VertexAttribute {
                format,
                offset,
                shader_location: input.location,
            };
            offset += format.size();
            attribute
        })
        .collect();
    (attributes, offset)
}
