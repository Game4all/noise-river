//! Builds a pipeline's wgpu layout from what reflection says about its stages.

use std::collections::{BTreeMap, btree_map::Entry};

use slang_shady::{
    Binding, Slot,
    convert::{WgpuConversionError, layout_entry},
};
use smallvec::{SmallVec, smallvec};

use super::{PipelineError, Stage};

/// What reflection made of a pipeline's resources.
pub struct PipelineLayoutInfo {
    pub layout: wgpu::PipelineLayout,
    /// Indexed by descriptor set, `None` for sets the shaders don't use. Inline up to 4 sets,
    /// wgpu's default `max_bind_groups`.
    pub bind_group_layouts: SmallVec<[Option<wgpu::BindGroupLayout>; 4]>,
    /// Bytes of immediate data (push constants) the pipeline takes.
    #[allow(dead_code, reason = "only tests read it so far")]
    pub immediate_size: u32,
    /// Each binding's slot, and the `PipelineGlobalResource` name its resource is looked up by.
    pub(super) resources: SmallVec<[(Slot, String); 8]>,
}

/// Creates the bind group layouts and the pipeline layout that a pipeline's stages add up to.
pub(super) fn create_layout(
    device: &wgpu::Device,
    label: &str,
    stages: &[Stage],
) -> Result<PipelineLayoutInfo, PipelineError> {
    // every binding as the stages see it. Visibility is the stages that really use it, and empty
    // if reflection only lists it as a global.
    let mut bindings: BTreeMap<Slot, (wgpu::BindGroupLayoutEntry, &Binding)> = BTreeMap::new();
    for stage in stages {
        for binding in &stage.reflection.bindings {
            let used = stage.entry.uses(binding.slot()).unwrap_or(false);
            let visibility = if used {
                stage.visibility
            } else {
                wgpu::ShaderStages::empty()
            };
            let entry = layout_entry(binding, visibility).map_err(|error| {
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

            match bindings.entry(binding.slot()) {
                Entry::Vacant(slot) => {
                    slot.insert((entry, binding));
                }
                // an unused global must not conflict with a used one, in either order
                Entry::Occupied(_) if !used => {}
                Entry::Occupied(mut slot) if slot.get().0.visibility.is_empty() => {
                    slot.insert((entry, binding));
                }
                Entry::Occupied(mut slot) => {
                    let existing = &mut slot.get_mut().0;
                    if existing.ty != entry.ty || existing.count != entry.count {
                        return Err(PipelineError::BindingConflict {
                            set: binding.set,
                            binding: binding.binding,
                            first: format!("{:?}", existing.ty),
                            second: format!("{:?}", entry.ty),
                        });
                    }
                    existing.visibility |= visibility;
                }
            }
        }
    }

    // descriptor sets up to the highest one in use
    let set_count = bindings
        .last_key_value()
        .map_or(0, |(&(set, _), _)| set + 1);
    let all_stages = stages
        .iter()
        .fold(wgpu::ShaderStages::empty(), |all, stage| {
            all | stage.visibility
        });

    let mut entries_by_set: SmallVec<[Vec<_>; 4]> = smallvec![Vec::new(); set_count as usize];
    let mut resources = SmallVec::new();
    for (slot, (mut entry, binding)) in bindings {
        let name = binding
            .string_attribute("PipelineGlobalResource")
            .ok_or_else(|| PipelineError::UnnamedBinding {
                name: binding.name.clone(),
            })?;
        resources.push((slot, name.to_owned()));

        // unused bindings stay in the layout, visible to all stages
        if entry.visibility.is_empty() {
            entry.visibility = all_stages;
        }
        entries_by_set[slot.0 as usize].push(entry);
    }

    let bind_group_layouts: SmallVec<[_; 4]> = entries_by_set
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

    let immediate_size = stages
        .iter()
        .filter_map(|stage| stage.reflection.immediates.as_ref())
        .map(|immediates| immediates.size)
        .max()
        .unwrap_or(0);
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &bind_group_layouts
            .iter()
            .map(Option::as_ref)
            .collect::<SmallVec<[_; 4]>>(),
        immediate_size,
    });

    Ok(PipelineLayoutInfo {
        layout,
        bind_group_layouts,
        immediate_size,
        resources,
    })
}
