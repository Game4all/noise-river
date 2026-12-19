use std::path::{Path, PathBuf};

use slang_shady::{Attribute, AttributeArg, Slot};

use super::*;

fn device() -> Option<wgpu::Device> {
    crate::gfx::test_device().map(|(device, _queue)| device)
}

/// Gets the path to the directory containing the compiled test fixtures
fn get_shader_fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata")
}

fn manager() -> PipelineManager {
    PipelineManager::new(ShaderSource::Dir(get_shader_fixtures_dir()))
}

const COLOR_TARGETS: &[Option<wgpu::ColorTargetState>] = &[Some(wgpu::ColorTargetState {
    format: wgpu::TextureFormat::Rgba8UnormSrgb,
    blend: None,
    write_mask: wgpu::ColorWrites::ALL,
})];

fn render_desc<'a>(
    vertex: ShaderRef<'a>,
    fragment: Option<ShaderRef<'a>>,
) -> RenderPipelineDesc<'a> {
    RenderPipelineDesc::builder()
        .label("test")
        .vertex(vertex)
        .maybe_fragment(fragment)
        .color_targets(COLOR_TARGETS)
        .build()
}

/// A manager where `module` has every binding named after itself. The fixtures have no
/// `PipelineGlobalResource` attributes, and a pipeline doesn't build without them.
fn manager_with_named_bindings(device: &wgpu::Device, module: &str) -> PipelineManager {
    let mut manager = manager();
    manager.load_module(device, module).unwrap();
    let loaded = Arc::get_mut(manager.modules.get_mut(module).unwrap()).unwrap();
    for binding in &mut loaded.reflection.bindings {
        binding.attributes.push(Attribute {
            name: "PipelineGlobalResource".into(),
            arguments: vec![AttributeArg::String(binding.name.clone())],
        });
    }
    manager
}

/// The `csMain` pipeline of a module, labeled after it.
fn compute_desc(module: &str) -> ComputePipelineDesc<'_> {
    ComputePipelineDesc::builder()
        .label(module)
        .shader(ShaderRef::new(module, "csMain"))
        .build()
}

#[test]
fn layouts_put_bindings_where_reflection_says() {
    let Some(device) = device() else {
        return;
    };
    let resources = |module: &str| {
        manager_with_named_bindings(&device, module)
            .create_compute_pipeline(&device, &compute_desc(module))
            .unwrap()
            .layout
            .resources
    };
    // the bindings are named after themselves
    let has = |resources: &[(Slot, String)], slot, name: &str| {
        resources.contains(&(slot, name.to_owned()))
    };

    let fill = resources("fill");
    assert!(has(&fill, (0, 1), "params.shadow"));
    assert!(has(&fill, (1, 1), "target"));

    let globals = resources("globals");
    assert!(has(&globals, (0, 0), slang_shady::GLOBALS_NAME));
    assert!(has(&globals, (0, 4), "res.b"));
}

const VERTEX: ShaderRef = ShaderRef {
    module: "triangle",
    entry_point: "vsMain",
};
const FRAGMENT: ShaderRef = ShaderRef {
    module: "triangle",
    entry_point: "fsMain",
};

#[test]
fn render_pipeline_takes_immediates_and_vertex_layout_from_reflection() {
    let Some(device) = device() else {
        return;
    };
    let mut manager = manager();
    let pipeline = manager
        .create_render_pipeline(&device, &render_desc(VERTEX, Some(FRAGMENT)))
        .unwrap();

    assert_eq!(pipeline.layout.immediate_size, 4);
    assert!(pipeline.layout.bind_group_layouts.is_empty());
}

#[test]
fn render_pipeline_without_a_vertex_buffer() {
    let Some(device) = device() else {
        return;
    };
    let mut manager = manager();
    let vertex = ShaderRef {
        module: "vertex_id",
        entry_point: "vsMain",
    };
    let fragment = ShaderRef {
        entry_point: "fsMain",
        ..vertex
    };
    // no vertex inputs, so no vertex buffer
    let pipeline = manager
        .create_render_pipeline(&device, &render_desc(vertex, Some(fragment)))
        .unwrap();

    assert_eq!(pipeline.layout.immediate_size, 4);
    assert!(pipeline.layout.bind_group_layouts.is_empty());
}

#[test]
fn compute_pipeline_layout_matches_what_the_driver_accepts() {
    let Some(device) = device() else {
        return;
    };
    let mut manager = manager_with_named_bindings(&device, "fill");
    let pipeline = manager
        .create_compute_pipeline(&device, &compute_desc("fill"))
        .unwrap();

    assert_eq!(pipeline.workgroup_size, [8, 8, 1]);

    // Bind groups only validate if the inferred layouts are right.
    let set0 = pipeline.layout.bind_group_layouts[0].as_ref().unwrap();
    let set1 = pipeline.layout.bind_group_layouts[1].as_ref().unwrap();
    let buffer = |usage, size| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let texture = |format, usage| {
        device
            .create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: 8,
                    height: 8,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
            .create_view(&Default::default())
    };
    let uniforms = buffer(wgpu::BufferUsages::UNIFORM, 64);
    let storage = buffer(wgpu::BufferUsages::STORAGE, 64);
    let depth = texture(
        wgpu::TextureFormat::Depth32Float,
        wgpu::TextureUsages::TEXTURE_BINDING,
    );
    let target = texture(
        wgpu::TextureFormat::Rgba16Float,
        wgpu::TextureUsages::STORAGE_BINDING,
    );
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        compare: Some(wgpu::CompareFunction::Less),
        ..Default::default()
    });

    let _ = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: set0,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniforms.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&depth),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(&sampler),
            },
        ],
    });
    let _ = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: set1,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: storage.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&target),
            },
        ],
    });
}

#[test]
fn bindings_without_a_name_fail_the_pipeline() {
    let Some(device) = device() else {
        return;
    };
    assert!(matches!(
        manager().create_compute_pipeline(&device, &compute_desc("globals")),
        Err(PipelineError::UnnamedBinding { .. })
    ));
}

#[test]
fn mistakes_are_reported_instead_of_panicking() {
    let Some(device) = device() else {
        return;
    };
    let mut manager = manager();

    let unknown = ShaderRef {
        entry_point: "nope",
        ..VERTEX
    };
    assert!(matches!(
        manager.create_render_pipeline(&device, &render_desc(unknown, Some(FRAGMENT))),
        Err(PipelineError::UnknownEntryPoint { .. })
    ));
    // a fragment shader where a vertex shader belongs
    assert!(matches!(
        manager.create_render_pipeline(&device, &render_desc(FRAGMENT, None)),
        Err(PipelineError::WrongStage { .. })
    ));
    let missing = ShaderRef {
        module: "missing",
        ..VERTEX
    };
    assert!(matches!(
        manager.create_render_pipeline(&device, &render_desc(missing, None)),
        Err(PipelineError::Io { .. })
    ));
}
