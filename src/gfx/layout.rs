//! Merges what reflection says about a pipeline's stages into its wgpu layout.

use std::{
    collections::{BTreeMap, btree_map::Entry},
    num::NonZeroU32,
};

use slang_shady::{
    Binding, Slot,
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
    /// Each binding's slot, and the `PipelineGlobalResource` name its resource is looked up by.
    pub(super) resources: Box<[(Slot, String)]>,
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
        let mut bindings: BTreeMap<Slot, LayoutBinding> = BTreeMap::new();
        for stage in stages {
            for reflected in &stage.reflection.bindings {
                let used = stage.entry.uses(reflected.slot()).unwrap_or(false);
                let binding = LayoutBinding {
                    name: reflected.name.clone(),
                    resource: reflected
                        .string_attribute("PipelineGlobalResource")
                        .map(str::to_owned),
                    ty: binding_type(reflected)?,
                    count: reflected.count,
                    visibility: if used {
                        stage.visibility
                    } else {
                        wgpu::ShaderStages::empty()
                    },
                };

                match bindings.entry(reflected.slot()) {
                    Entry::Vacant(entry) => {
                        entry.insert(binding);
                    }
                    // an unused global must not conflict with a used one, in either order
                    Entry::Occupied(_) if !used => {}
                    Entry::Occupied(mut entry) if entry.get().visibility.is_empty() => {
                        entry.insert(binding);
                    }
                    Entry::Occupied(mut entry) => {
                        let existing = entry.get_mut();
                        if existing.ty != binding.ty || existing.count != binding.count {
                            return Err(PipelineError::BindingConflict {
                                set: reflected.set,
                                binding: reflected.binding,
                                first: format!("{:?}", existing.ty),
                                second: format!("{:?}", binding.ty),
                            });
                        }
                        existing.visibility |= binding.visibility;
                    }
                }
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

    /// Creates the bind group layouts and the pipeline layout.
    pub fn create(
        self,
        device: &wgpu::Device,
        label: &str,
    ) -> Result<PipelineLayoutInfo, PipelineError> {
        let resources = self
            .bindings
            .iter()
            .map(|(&slot, binding)| match &binding.resource {
                Some(resource) => Ok((slot, resource.clone())),
                None => Err(PipelineError::UnnamedBinding {
                    name: binding.name.clone(),
                }),
            })
            .collect::<Result<_, _>>()?;

        // descriptor sets up to the highest one in use
        let set_count = self
            .bindings
            .last_key_value()
            .map_or(0, |(&(set, _), _)| set + 1);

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
            resources,
        })
    }
}

fn binding_type(binding: &Binding) -> Result<wgpu::BindingType, PipelineError> {
    binding
        .kind
        .try_to_binding_type()
        .map_err(|error| PipelineError::UnsupportedBinding {
            name: binding.name.clone(),
            reason: match error {
                // we always reflect with the SPIR-V, so the crate's own hint doesn't apply
                WgpuConversionError::UnknownStorageFormat => {
                    "its image format is unknown or the compiler removed it from the binary, \
                     declare the format with [[vk::image_format(\"...\")]]"
                        .into()
                }
                other => other.to_string(),
            },
        })
}
