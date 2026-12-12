//! Bind groups built from a pipeline's layout, and binding them on a pass.

use std::collections::HashMap;

use wgpu::DynamicOffset;

use super::{PipelineError, PipelineLayoutInfo};

impl PipelineLayoutInfo {
    /// One bind group per set, from resources registered under the names that the shaders give
    /// with `[PipelineGlobalResource("name")]`. Every binding in the layout needs one.
    pub fn create_bind_groups(
        &self,
        device: &wgpu::Device,
        label: &str,
        resources: &HashMap<&str, wgpu::BindingResource>,
    ) -> Result<PipelineBindGroups, PipelineError> {
        let mut entries = vec![Vec::new(); self.bind_group_layouts.len()];
        for binding in &self.resources {
            let resource =
                binding
                    .resource
                    .as_deref()
                    .ok_or_else(|| PipelineError::UnnamedBinding {
                        name: binding.name.clone(),
                    })?;
            let found = resources
                .get(resource)
                .ok_or_else(|| PipelineError::MissingResource {
                    name: resource.to_owned(),
                    pipeline: label.to_owned(),
                })?;
            let (set, index) = binding.slot;
            entries[set as usize].push(wgpu::BindGroupEntry {
                binding: index,
                resource: found.clone(),
            });
        }

        let groups = self
            .bind_group_layouts
            .iter()
            .zip(&entries)
            .enumerate()
            .map(|(set, (layout, entries))| {
                layout.as_ref().map(|layout| {
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some(&format!("{label} set {set}")),
                        layout,
                        entries,
                    })
                })
            })
            .collect();

        Ok(PipelineBindGroups(groups))
    }
}

/// The bind groups of a pipeline, indexed by set.
pub struct PipelineBindGroups(Box<[Option<wgpu::BindGroup>]>);

impl PipelineBindGroups {
    /// Every set that the pipeline uses, to pass to `set_bind_group`.
    fn sets(&self) -> impl Iterator<Item = (u32, &wgpu::BindGroup)> {
        self.0
            .iter()
            .enumerate()
            .filter_map(|(set, group)| Some((set as u32, group.as_ref()?)))
    }
}

/// An extension trait for binding pipeline resources on a WGPU render / compute pass.
pub trait BindablePass {
    /// Binds all the bind groups of a pipeline to the pass.
    /// The pipeline must be set first.
    fn apply_bind_groups(&mut self, bind_groups: &PipelineBindGroups, offsets: &[DynamicOffset]);
}

impl BindablePass for wgpu::RenderPass<'_> {
    fn apply_bind_groups(&mut self, bind_groups: &PipelineBindGroups, offsets: &[DynamicOffset]) {
        for (set, group) in bind_groups.sets() {
            self.set_bind_group(set, group, offsets);
        }
    }
}

impl BindablePass for wgpu::ComputePass<'_> {
    fn apply_bind_groups(&mut self, bind_groups: &PipelineBindGroups, offsets: &[DynamicOffset]) {
        for (set, group) in bind_groups.sets() {
            self.set_bind_group(set, group, offsets);
        }
    }
}
