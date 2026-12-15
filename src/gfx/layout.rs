//! Merges what reflection says about a pipeline's stages into its wgpu layout.

use std::{
    collections::{BTreeMap, btree_map::Entry},
    num::NonZeroU32,
};

use slang_shady::{
    Slot,
    convert::{TryToBindingType, WgpuConversionError},
};

use super::{PipelineError, Stage};

/// What reflection made of a pipeline's resources.
pub struct PipelineLayoutInfo {
    pub layout: wgpu::PipelineLayout,
    /// Indexed by descriptor set, `None` for sets the shaders don't use.
    pub bind_group_layouts: Box<[Option<wgpu::BindGroupLayout>]>,
    /// Bytes of immediate data (push constants) the pipeline takes.
    #[allow(dead_code, reason = "only tests read it so far")]
    pub immediate_size: u32,
    pub(super) resources: Box<[LayoutResource]>,
}

/// A binding of the layout, and the resource name it is looked up by.
pub(super) struct LayoutResource {
    pub slot: Slot,
    /// The shader name, for errors.
    pub name: String,
    /// The `PipelineGlobalResource` name.
    pub resource: Option<String>,
}

/// One binding of a pipeline's layout.
pub(super) struct LayoutBinding {
    pub name: String,
    /// The `PipelineGlobalResource` name.
    pub resource: Option<String>,
    pub ty: wgpu::BindingType,
    pub count: Option<NonZeroU32>,
    /// The stages that really use it. Empty if reflection only lists it as a global.
    pub visibility: wgpu::ShaderStages,
}

/// The layout that a pipeline's stages add up to, before any wgpu object exists.
pub(super) struct ReflectedLayout {
    pub bindings: BTreeMap<Slot, LayoutBinding>,
    immediate_size: u32,
    /// All the stages of the pipeline.
    stages: wgpu::ShaderStages,
}

impl ReflectedLayout {
    pub fn merge(stages: &[Stage]) -> Result<Self, PipelineError> {
        // every binding as each stage sees it
        let mut seen = Vec::new();
        for stage in stages {
            for binding in &stage.reflection.bindings {
                let used = stage.entry.uses(binding.slot()).unwrap_or(false);
                let ty: wgpu::BindingType =
                    binding.kind.try_to_binding_type().map_err(|error| {
                        PipelineError::UnsupportedBinding {
                        name: binding.name.clone(),
                        reason: match error {
                            // we always reflect with the SPIR-V, so the crate's own hint doesn't apply
                            WgpuConversionError::UnknownStorageFormat => {
                                "its image format is unknown or the compiler removed it from the \
                                 binary, declare the format with [[vk::image_format(\"...\")]]"
                                    .into()
                            }
                            other => other.to_string(),
                        },
                    }
                    })?;
                let layout_binding = LayoutBinding {
                    name: binding.name.clone(),
                    resource: binding
                        .string_attribute("PipelineGlobalResource")
                        .map(str::to_owned),
                    ty,
                    count: binding.count,
                    visibility: if used {
                        stage.visibility
                    } else {
                        wgpu::ShaderStages::empty()
                    },
                };
                seen.push((binding.slot(), layout_binding));
            }
        }

        // used bindings first: an unused global must not conflict with a used one
        seen.sort_by_key(|(_, binding)| binding.visibility.is_empty());

        let mut bindings: BTreeMap<Slot, LayoutBinding> = BTreeMap::new();
        for (slot, binding) in seen {
            match bindings.entry(slot) {
                Entry::Vacant(entry) => {
                    entry.insert(binding);
                }
                Entry::Occupied(mut entry) if !binding.visibility.is_empty() => {
                    let existing = entry.get_mut();
                    if existing.ty != binding.ty || existing.count != binding.count {
                        return Err(PipelineError::BindingConflict {
                            set: slot.0,
                            binding: slot.1,
                            first: format!("{:?}", existing.ty),
                            second: format!("{:?}", binding.ty),
                        });
                    }
                    existing.visibility |= binding.visibility;
                }
                Entry::Occupied(_) => {}
            }
        }

        Ok(Self {
            bindings,
            immediate_size: stages
                .iter()
                .filter_map(|s| s.reflection.immediates.as_ref())
                .map(|immediates| immediates.size)
                .max()
                .unwrap_or(0),
            stages: stages
                .iter()
                .fold(wgpu::ShaderStages::empty(), |all, s| all | s.visibility),
        })
    }

    /// Fails if the layout needs more than the device has.
    fn check_device(
        &self,
        device: &wgpu::Device,
        label: &str,
        set_count: u32,
    ) -> Result<(), PipelineError> {
        let features = device.features();
        let limits = device.limits();
        let immediate_size = self.immediate_size;

        if immediate_size > 0 && !features.contains(wgpu::Features::IMMEDIATES) {
            return Err(PipelineError::Limit(format!(
                "`{label}` uses immediate data, but the device doesn't support it"
            )));
        }
        if immediate_size > limits.max_immediate_size {
            return Err(PipelineError::Limit(format!(
                "`{label}` needs {immediate_size} bytes of immediate data, the device allows {}",
                limits.max_immediate_size
            )));
        }

        if set_count > limits.max_bind_groups {
            return Err(PipelineError::Limit(format!(
                "`{label}` uses {set_count} descriptor sets, the device allows {}",
                limits.max_bind_groups
            )));
        }

        for (&(set, binding), layout_binding) in &self.bindings {
            if layout_binding.count.is_some() {
                let required = binding_array_feature(&layout_binding.ty);
                if !features.contains(required) {
                    return Err(PipelineError::Limit(format!(
                        "set {set} binding {binding} of `{label}` is a resource array, \
                         which needs the {required:?} device feature"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Creates the bind group layouts and the pipeline layout.
    pub fn create(
        self,
        device: &wgpu::Device,
        label: &str,
    ) -> Result<PipelineLayoutInfo, PipelineError> {
        // descriptor sets up to the highest one in use
        let set_count = self
            .bindings
            .last_key_value()
            .map_or(0, |(&(set, _), _)| set + 1);
        self.check_device(device, label, set_count)?;

        let mut entries_by_set = vec![Vec::new(); set_count as usize];
        for (&(set, binding), layout_binding) in &self.bindings {
            entries_by_set[set as usize].push(wgpu::BindGroupLayoutEntry {
                binding,
                // unused bindings stay in the layout, visible to all stages
                visibility: if layout_binding.visibility.is_empty() {
                    self.stages
                } else {
                    layout_binding.visibility
                },
                ty: layout_binding.ty,
                count: layout_binding.count,
            });
        }

        let bind_group_layouts: Box<[Option<wgpu::BindGroupLayout>]> = entries_by_set
            .iter()
            .enumerate()
            .map(|(set, entries)| {
                (!entries.is_empty()).then(|| {
                    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                        label: Some(&format!("{label} set {set}")),
                        entries,
                    })
                })
            })
            .collect();

        let layout_refs: Vec<Option<&wgpu::BindGroupLayout>> =
            bind_group_layouts.iter().map(Option::as_ref).collect();
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &layout_refs,
            immediate_size: self.immediate_size,
        });

        Ok(PipelineLayoutInfo {
            layout,
            bind_group_layouts,
            immediate_size: self.immediate_size,
            resources: self
                .bindings
                .into_iter()
                .map(|(slot, binding)| LayoutResource {
                    slot,
                    name: binding.name,
                    resource: binding.resource,
                })
                .collect(),
        })
    }
}

/// The device feature that a resource array of this type needs.
fn binding_array_feature(ty: &wgpu::BindingType) -> wgpu::Features {
    use wgpu::{BindingType, BufferBindingType, Features};
    match ty {
        BindingType::Buffer {
            ty: BufferBindingType::Uniform,
            ..
        } => Features::BUFFER_BINDING_ARRAY,
        BindingType::Buffer { .. } => {
            Features::BUFFER_BINDING_ARRAY | Features::STORAGE_RESOURCE_BINDING_ARRAY
        }
        BindingType::StorageTexture { .. } => Features::STORAGE_RESOURCE_BINDING_ARRAY,
        _ => Features::TEXTURE_BINDING_ARRAY,
    }
}
