//! Target-specific synchronization.

use crate::prelude::*;
use crate::shared::plane::CtxPlaneDim;
use cubecl_core::ir::dialect::synchronization::{
    FenceOp, LdsWaitOp, MemoryOrder, ScheduleBarrierOp, SyncAsyncProxyOp, SyncOp,
    SyncPlaneStorageOp, SyncScope,
};

/// Only AMDGPU's scheduler takes a fence in the IR; elsewhere the barrier is nothing.
#[op_interface_impl]
impl LowerOp for ScheduleBarrierOp {
    fn lower(&self, scope: &Scope) -> Vec<Value> {
        match scope.ctx().target() {
            #[cfg(feature = "amdgpu")]
            LlvmTarget::AmdGpu => crate::amdgpu::synchronization::lower_schedule_barrier(scope),
            _ => {}
        }
        vec![]
    }
}

#[op_interface_impl]
impl LowerOp for SyncOp {
    fn lower(&self, scope: &Scope) -> Vec<Value> {
        let ctx = scope.ctx();
        let sync_scope = self.scope(ctx).0;
        let target = ctx.target();
        let op = self.get_operation();

        match sync_scope {
            SyncScope::Unit => {}
            SyncScope::Plane => match target {
                LlvmTarget::Cpu => {}
                #[cfg(feature = "amdgpu")]
                LlvmTarget::AmdGpu => crate::amdgpu::synchronization::lower_sync_plane(scope),
                #[cfg(feature = "nvptx")]
                LlvmTarget::Nvptx => crate::nvptx::synchronization::lower_sync_plane(scope),
            },
            SyncScope::Cube => match target {
                LlvmTarget::Cpu => crate::cpu::synchronization::lower_sync_cube(scope, op),
                #[cfg(feature = "amdgpu")]
                LlvmTarget::AmdGpu => {
                    let func = enclosing_func(ctx, op);
                    let cube_dim = func
                        .get_entrypoint_abi(ctx)
                        .expect("sync_cube must be lowered inside an entry point")
                        .cube_dim;
                    if cube_dim.num_elems() <= ctx.plane_dim() {
                        crate::amdgpu::synchronization::lower_sync_plane(scope)
                    } else {
                        crate::amdgpu::synchronization::lower_sync_cube(scope)
                    }
                }
                #[cfg(feature = "nvptx")]
                LlvmTarget::Nvptx => crate::nvptx::synchronization::lower_sync_cube(scope),
            },
            // The units of the cube meet, as at a cube barrier, and what each wrote to storage is
            // visible to every cube of the device, as what other cubes published is visible to it.
            SyncScope::Device => match target {
                LlvmTarget::Cpu => crate::cpu::synchronization::lower_sync_cube(scope, op),
                #[cfg(feature = "amdgpu")]
                LlvmTarget::AmdGpu => crate::amdgpu::synchronization::lower_sync_storage(scope),
                #[cfg(feature = "nvptx")]
                LlvmTarget::Nvptx => crate::nvptx::synchronization::lower_sync_storage(scope),
            },
            // The same, with the release and acquire reaching the host and peer devices.
            SyncScope::System => match target {
                LlvmTarget::Cpu => crate::cpu::synchronization::lower_sync_cube(scope, op),
                #[cfg(feature = "amdgpu")]
                LlvmTarget::AmdGpu => crate::amdgpu::synchronization::lower_sync_system(scope),
                #[cfg(feature = "nvptx")]
                LlvmTarget::Nvptx => crate::nvptx::synchronization::lower_sync_system(scope),
            },
        }
        vec![]
    }
}

fn enclosing_func(ctx: &Context, op: Ptr<Operation>) -> FuncOp {
    let mut current = op;
    loop {
        current = current
            .deref(ctx)
            .get_parent_op(ctx)
            .expect("sync_cube must be nested in a function");
        if let Some(func) = current.as_op::<FuncOp>(ctx) {
            return func;
        }
    }
}

/// `bar.warp.sync` orders every address space among the plane's units, storage included.
#[op_interface_impl]
impl LowerOp for SyncPlaneStorageOp {
    fn lower(&self, scope: &Scope) -> Vec<Value> {
        match scope.ctx().target() {
            LlvmTarget::Cpu => {}
            #[cfg(feature = "amdgpu")]
            LlvmTarget::AmdGpu => crate::amdgpu::synchronization::lower_sync_plane_storage(scope),
            #[cfg(feature = "nvptx")]
            LlvmTarget::Nvptx => crate::nvptx::synchronization::lower_sync_plane(scope),
        }
        vec![]
    }
}

/// Only NVPTX has an async proxy to fence; elsewhere shared memory has one view and the fence is
/// nothing.
#[op_interface_impl]
impl LowerOp for SyncAsyncProxyOp {
    fn lower(&self, scope: &Scope) -> Vec<Value> {
        match scope.ctx().target() {
            #[cfg(feature = "nvptx")]
            LlvmTarget::Nvptx => crate::nvptx::synchronization::lower_sync_async_proxy(scope),
            _ => {}
        }
        vec![]
    }
}

/// LLVM's `fence` at the target's syncscope for the scope.
#[op_interface_impl]
impl LowerOp for FenceOp {
    fn lower(&self, scope: &Scope) -> Vec<Value> {
        let ctx = scope.ctx();
        let ordering = match self.order(ctx).0 {
            MemoryOrder::Acquire => AtomicOrderingAttr::Acquire,
            MemoryOrder::Release => AtomicOrderingAttr::Release,
            MemoryOrder::AcqRel => AtomicOrderingAttr::AcqRel,
        };
        let sync_scope = ctx.target().sync_scope(self.scope(ctx).0);
        let fence = llvm::FenceOp::new(scope.ctx_mut(), ordering, sync_scope);
        scope.register(&fence);
        vec![]
    }
}

/// The LDS wait is AMDGPU's `s_waitcnt`; every other target erases it. The `lds_count_wait`
/// feature is set only where this lowering is a real wait, so the op is never emitted where it
/// would be erased.
#[op_interface_impl]
impl LowerOp for LdsWaitOp {
    fn lower(&self, scope: &Scope) -> Vec<Value> {
        match scope.ctx().target() {
            #[cfg(feature = "amdgpu")]
            LlvmTarget::AmdGpu => {
                // The attribute borrows must end before the lowering mutates the context.
                let vm_cnt = self.vm_count(scope.ctx()).0 as u32;
                let lgkm_cnt = self.lgkm_count(scope.ctx()).0 as u32;
                crate::amdgpu::synchronization::lower_lds_wait(scope, vm_cnt, lgkm_cnt);
            }
            _ => {}
        }
        vec![]
    }
}
