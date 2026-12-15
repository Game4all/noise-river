//! Holds the wgpu context, and builds render and compute pipelines from precompiled slang SPIR-V
//! modules. Layouts come from each module's `<name>.spv` and `<name>.json` pair, embedded from
//! build.rs's output, or read from a directory in tests.

mod bind_groups;
mod error;
mod layout;
mod shader;
#[cfg(test)]
mod tests;

use std::{collections::HashMap, sync::Arc};

use bon::Builder;
use slang_shady::{
    EntryPoint, ShaderReflection,
    convert::{ToFormat, ToStageFlags},
    types::ShaderStage,
};
use wgpu::InstanceFlags;
use winit::window::Window;

pub use self::{
    bind_groups::{BindablePass, PipelineBindGroups},
    error::PipelineError,
    layout::PipelineLayoutInfo,
    shader::ShaderSource,
};
use self::{layout::ReflectedLayout, shader::ShaderModule};

/// App shaders embedded into the binary.
/// All shaders + reflection data written to $OUT_DIR/shaders end up in here.
#[derive(rust_embed::Embed)]
#[folder = "$OUT_DIR/shaders"]
pub struct EmbeddedShaders;

/// Holds the wgpu resources (Device, Queue, Surface) and manages the swapchain.
#[allow(dead_code)]
pub struct GfxContext {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,

    pub surface_config: wgpu::SurfaceConfiguration,
    pub surface: wgpu::Surface<'static>,
    /// Precompiled slang shaders and the pipelines built from them.
    pub pipelines: PipelineManager,
    /// Reconfiguration due. Applied in `present`, since the surface can't change mid-frame.
    pending_surface_reconfiguration: bool,
}

impl GfxContext {
    pub fn new(window: Arc<Window>) -> Self {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            // Vulkan only: SPIR-V passthrough needs it
            backends: wgpu::Backends::VULKAN,
            backend_options: Default::default(),
            flags: InstanceFlags::from_build_config()
                | wgpu::InstanceFlags::ALLOW_UNDERLYING_NONCOMPLIANT_ADAPTER,
            memory_budget_thresholds: Default::default(),
            display: None,
        });

        let size = window.inner_size();
        let surface = instance
            .create_surface(window)
            .expect("Failed to create surface");

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            compatible_surface: Some(&surface),
            ..Default::default()
        }))
        .expect("Failed to find a GPU adapter");

        // passthrough SPIR-V, and push constants are immediates
        let required_features = wgpu::Features::PASSTHROUGH_SHADERS
            | wgpu::Features::IMMEDIATES
            | wgpu::Features::TEXTURE_BINDING_ARRAY
            | wgpu::Features::BUFFER_BINDING_ARRAY
            | wgpu::Features::STORAGE_RESOURCE_BINDING_ARRAY;

        let adapter_limits = adapter.limits();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features,
            required_limits: wgpu::Limits {
                max_immediate_size: adapter_limits.max_immediate_size.min(128),
                // the 128 MiB default is too small for a big trail history
                max_storage_buffer_binding_size: adapter_limits.max_storage_buffer_binding_size,
                max_buffer_size: adapter_limits.max_buffer_size,
                // the image can be bigger than the window, up to what the GPU makes
                max_texture_dimension_2d: adapter_limits.max_texture_dimension_2d,
                ..wgpu::Limits::default()
            },
            ..Default::default()
        }))
        .expect("Failed to create the GPU device and queue");

        let mut surface_config = surface
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .expect("Surface is not supported by the adapter");

        if let Some(format) = surface
            .get_capabilities(&adapter)
            .formats
            .into_iter()
            .find(wgpu::TextureFormat::is_srgb)
        {
            surface_config.format = format;
        }
        surface.configure(&device, &surface_config);

        Self {
            instance,
            adapter,
            device,
            queue,
            surface_config,
            surface,
            pipelines: PipelineManager::new(ShaderSource::Embedded),
            pending_surface_reconfiguration: false,
        }
    }

    /// Reconfigures the surface. A zero size (minimized) is a no-op.
    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.surface_config.width = width;
        self.surface_config.height = height;
        self.surface.configure(&self.device, &self.surface_config);
        self.pending_surface_reconfiguration = false;
    }

    /// Acquires the next render texture.
    /// Returns `None` if the frame can't be rendered to and should be skipped.
    pub fn begin_frame(&mut self) -> Option<wgpu::SurfaceTexture> {
        match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame) => Some(frame),
            wgpu::CurrentSurfaceTexture::Suboptimal(frame) => {
                // can't reconfigure while the frame is acquired: `present` does it
                self.pending_surface_reconfiguration = true;
                Some(frame)
            }
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(&self.device, &self.surface_config);
                None
            }
            wgpu::CurrentSurfaceTexture::Timeout
            | wgpu::CurrentSurfaceTexture::Occluded
            | wgpu::CurrentSurfaceTexture::Validation => None,
        }
    }

    /// Presents a frame from [`GfxContext::begin_frame`], then applies any pending reconfiguration.
    pub fn present(&mut self, frame: wgpu::SurfaceTexture) {
        self.queue.present(frame);

        if self.pending_surface_reconfiguration {
            self.surface.configure(&self.device, &self.surface_config);
            self.pending_surface_reconfiguration = false;
        }
    }
}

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
            expected: match stage {
                ShaderStage::Vertex => "vertex",
                ShaderStage::Fragment => "fragment",
                ShaderStage::Compute => "compute",
            },
        });
    }

    Ok(Stage {
        reflection: &module.reflection,
        entry: reflected,
        visibility: stage.to_stage_flags(),
    })
}

/// One interleaved buffer. Attributes are already sorted by location.
fn packed_vertex_attributes(entry: &EntryPoint) -> (Vec<wgpu::VertexAttribute>, u64) {
    let mut offset = 0;
    let attributes = entry
        .vertex_inputs
        .iter()
        .map(|input| {
            let format = input.format.to_format();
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

/// A headless device like the one `GfxContext` makes, `None` when there is no Vulkan to run on,
/// which it reports so that the test can just return. For tests.
#[cfg(test)]
pub(crate) fn test_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        flags: wgpu::InstanceFlags::debugging(),
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let request_device = || {
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
                .ok()?;
        let adapter_limits = adapter.limits();
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: wgpu::Features::PASSTHROUGH_SHADERS | wgpu::Features::IMMEDIATES,
            required_limits: wgpu::Limits {
                max_immediate_size: 128,
                max_storage_buffer_binding_size: adapter_limits.max_storage_buffer_binding_size,
                max_buffer_size: adapter_limits.max_buffer_size,
                max_texture_dimension_2d: adapter_limits.max_texture_dimension_2d,
                ..Default::default()
            },
            ..Default::default()
        }))
        .ok()
    };
    request_device().or_else(|| {
        eprintln!("no Vulkan adapter, skipping");
        None
    })
}
