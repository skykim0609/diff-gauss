#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

from typing import NamedTuple
import torch.nn as nn
import torch
from . import _C

def cpu_deep_copy_tuple(input_tuple):
    copied_tensors = [item.cpu().clone() if isinstance(item, torch.Tensor) else item for item in input_tuple]
    return tuple(copied_tensors)

class GaussianRasterizationSettings(NamedTuple):
    image_height: int
    image_width: int 
    Fx : float
    Fy : float
    Cx : float
    Cy : float
    bg : torch.Tensor
    scale_modifier : float
    viewmatrix : torch.Tensor
    projmatrix : torch.Tensor
    sh_degree : int
    campos : torch.Tensor
    prefiltered : bool
    debug : bool
    stop_grad_from_extras : bool = True
    antialiasing : bool = False

def rasterize_gaussians(
    means3D,
    means2D,
    sh,
    colors_precomp,
    opacities,
    scales,
    rotations,
    cov3Ds_precomp,
    norm3Ds_precomp,
    extra_attrs,
    raster_settings,
):
    color, depth, norm, alpha, radii, extra, max_influence, max_influence_packed = _RasterizeGaussians.apply(
        means3D,
        means2D,
        sh,
        colors_precomp,
        opacities,
        scales,
        rotations,
        cov3Ds_precomp,
        norm3Ds_precomp,
        extra_attrs,
        raster_settings,
    )
    
    norm = torch.nn.functional.normalize(norm, p=2, dim=0)
    # 3, H, W
    return color, depth, norm, alpha, radii, extra, max_influence, max_influence_packed


def unpack_max_influence(packed: torch.Tensor):
    """Decode the kernel's packed per-Gaussian (max influence, argmax pixel) buffer.

    Args:
        packed: ``(N,)`` int64 from the forward pass: high 32 bits are the float bits of the
            max ``alpha * T`` over **all** pixels of the view, low 32 bits the linear pixel id
            (``y * W + x``) where it occurred. ``0`` means the Gaussian never contributed.

    Returns:
        ``(max_influence_full (N,) float32, pixel_id (N,) int32)``; ``pixel_id`` is ``-1``
        where the Gaussian contributed nowhere.
    """
    hi = torch.bitwise_right_shift(packed, 32).to(torch.int32)          # float bits (non-negative)
    lo = torch.bitwise_and(packed, 0xFFFFFFFF).to(torch.int32)
    influence = hi.view(torch.float32)
    pixel_id = torch.where(influence > 0, lo, torch.full_like(lo, -1))
    return influence, pixel_id

class _RasterizeGaussians(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        means3D,
        means2D,
        sh,
        colors_precomp,
        opacities,
        scales,
        rotations,
        cov3Ds_precomp,
        norm3Ds_precomp,
        extra_attrs,
        raster_settings,
    ):
        # restrict the length of extra attr values to avoid dynamically sized shared memory allocation
        if extra_attrs.numel() > 0:
            assert extra_attrs.shape[1] <= 96
        # Restructure arguments the way that the C++ lib expects them
        args = (
            raster_settings.bg, 
            means3D,
            colors_precomp,
            opacities,
            scales,
            rotations,
            raster_settings.scale_modifier,
            cov3Ds_precomp,
            norm3Ds_precomp,
            extra_attrs,
            extra_attrs.shape[1] if extra_attrs.shape[0] != 0 else 0,
            raster_settings.viewmatrix,
            raster_settings.projmatrix,
            raster_settings.Fx,
            raster_settings.Fy,
            raster_settings.Cx,
            raster_settings.Cy,
            raster_settings.image_height,
            raster_settings.image_width,
            sh,
            raster_settings.sh_degree,
            raster_settings.campos,
            raster_settings.prefiltered,
            raster_settings.debug,
            raster_settings.antialiasing
        )

        # Invoke C++/CUDA rasterizer
        if raster_settings.debug:
            cpu_args = cpu_deep_copy_tuple(args) # Copy them before they can be corrupted
            try:
                num_rendered, color, depth, norm, alpha, radii, extra, max_influence, max_influence_packed, geomBuffer, binningBuffer, imgBuffer = _C.rasterize_gaussians(*args)
            except Exception as ex:
                torch.save(cpu_args, "snapshot_fw.dump")
                print("\nAn error occured in forward. Please forward snapshot_fw.dump for debugging.")
                raise ex
        else:
            num_rendered, color, depth, norm, alpha, radii, extra, max_influence, max_influence_packed, geomBuffer, binningBuffer, imgBuffer = _C.rasterize_gaussians(*args)

        # Keep relevant tensors for backward
        ctx.raster_settings = raster_settings
        ctx.num_rendered = num_rendered
        ctx.save_for_backward(colors_precomp, means3D, scales, rotations, cov3Ds_precomp, norm3Ds_precomp, radii, extra_attrs, sh, geomBuffer, binningBuffer, imgBuffer, alpha)
        return color, depth, norm, alpha, radii, extra, max_influence, max_influence_packed

    @staticmethod
    def backward(ctx, grad_out_color, grad_out_depth, grad_out_norm, grad_out_alpha, _, grad_out_extra, _grad_max_influence, _grad_packed):

        # Restore necessary values from context
        num_rendered = ctx.num_rendered
        raster_settings = ctx.raster_settings
        colors_precomp, means3D, scales, rotations, cov3Ds_precomp, norm3Ds_precomp, radii, extra_attrs, sh, geomBuffer, binningBuffer, imgBuffer, alpha = ctx.saved_tensors

        # Restructure args as C++ method expects them
        args = (raster_settings.bg,
                means3D, 
                radii, 
                colors_precomp, 
                scales, 
                rotations, 
                extra_attrs,
                raster_settings.scale_modifier, 
                cov3Ds_precomp, 
                norm3Ds_precomp,
                raster_settings.viewmatrix, 
                raster_settings.projmatrix, 
                raster_settings.Fx,
                raster_settings.Fy,
                raster_settings.Cx,
                raster_settings.Cy,
                grad_out_color, 
                grad_out_depth,
                grad_out_norm,
                grad_out_alpha,
                grad_out_extra,
                sh, 
                raster_settings.sh_degree, 
                raster_settings.campos,
                geomBuffer,
                num_rendered,
                binningBuffer,
                imgBuffer,
                alpha,
                raster_settings.debug,
                raster_settings.stop_grad_from_extras,
                raster_settings.antialiasing)

        # Compute gradients for relevant tensors by invoking backward method
        if raster_settings.debug:
            cpu_args = cpu_deep_copy_tuple(args) # Copy them before they can be corrupted
            try:
                grad_means2D, grad_colors_precomp, grad_opacities, grad_means3D, grad_cov3Ds_precomp, grad_norm3Ds_precomp, grad_sh, grad_scales, grad_rotations, grad_extra_attrs = _C.rasterize_gaussians_backward(*args)
            except Exception as ex:
                torch.save(cpu_args, "snapshot_bw.dump")
                print("\nAn error occured in backward. Writing snapshot_bw.dump for debugging.\n")
                raise ex
        else:
            grad_means2D, grad_colors_precomp, grad_opacities, grad_means3D, grad_cov3Ds_precomp, grad_norm3Ds_precomp, grad_sh, grad_scales, grad_rotations, grad_extra_attrs = _C.rasterize_gaussians_backward(*args)

        grads = (
            grad_means3D,
            grad_means2D,
            grad_sh,
            grad_colors_precomp,
            grad_opacities,
            grad_scales,
            grad_rotations,
            grad_cov3Ds_precomp,
            grad_norm3Ds_precomp,
            grad_extra_attrs,
            None
        )
        return grads


class GaussianRasterizer(nn.Module):
    def __init__(self, raster_settings):
        super().__init__()
        self.raster_settings = raster_settings

    def markVisible(self, positions):
        # Mark visible points (based on frustum culling for camera) with a boolean 
        with torch.no_grad():
            raster_settings = self.raster_settings
            visible = _C.mark_visible(
                positions,
                raster_settings.viewmatrix,
                raster_settings.projmatrix)
            
        return visible

    def forward(self, means3D, means2D, opacities, shs = None, colors_precomp = None, scales = None, rotations = None, cov3Ds_precomp = None, norm3Ds_precomp=None, extra_attrs=None,
                return_max_pixel: bool = False):
        """Rasterize. With ``return_max_pixel=True`` two extra tensors follow the legacy
        7-tuple: ``max_influence_full`` (max alpha*T over all pixels, unguarded) and
        ``max_pixel_id`` (linear pixel id of that max, -1 if none) — see
        :func:`unpack_max_influence`. The legacy ``max_influence`` (5th-from-last) is still
        the value tracked within a 4 px box around the projected centre."""
        
        raster_settings = self.raster_settings

        if (shs is None and colors_precomp is None) or (shs is not None and colors_precomp is not None):
            raise Exception('Please provide excatly one of either SHs or precomputed colors!')
        
        if ((scales is None or rotations is None) and cov3Ds_precomp is None) or ((scales is not None or rotations is not None) and cov3Ds_precomp is not None):
            raise Exception('Please provide exactly one of either scale/rotation pair or precomputed 3D covariance!')
        
        if shs is None:
            shs = torch.Tensor([])
        if colors_precomp is None:
            colors_precomp = torch.Tensor([])

        if scales is None:
            raise ValueError('To support norm and depth prediction, scales == None is not allowed')
            scales = torch.Tensor([])
        if rotations is None:
            raise ValueError('To support norm and depth prediction, rotations == None is not allowed')
            rotations = torch.Tensor([])
        if cov3Ds_precomp is None:
            cov3Ds_precomp = torch.Tensor([])
        if norm3Ds_precomp is None:
            norm3Ds_precomp = torch.Tensor([])
        if extra_attrs is None:
            extra_attrs = torch.Tensor([])
        # Invoke C++/CUDA rasterization routine
        outs = rasterize_gaussians(
            means3D,
            means2D,
            shs,
            colors_precomp,
            opacities,
            scales, 
            rotations,
            cov3Ds_precomp,
            norm3Ds_precomp,
            extra_attrs,
            raster_settings, 
        )
        if return_max_pixel:
            *head, packed = outs
            max_influence_full, max_pixel_id = unpack_max_influence(packed)
            return tuple(head) + (max_influence_full, max_pixel_id)
        # Legacy 7-tuple: (color, depth, norm, alpha, radii, extra, max_influence)
        return outs[:7]


class SparseGaussianAdam(torch.optim.Adam):
    def __init__(self, params, lr, eps):
        super().__init__(params=params, lr=lr, eps=eps)
    
    @torch.no_grad()
    def step(self, visibility, N):
        for group in self.param_groups:
            lr = group["lr"]
            eps = group["eps"]

            assert len(group["params"]) == 1, "more than one tensor in group"
            param = group["params"][0]
            if param.grad is None:
                continue

            # Lazy state initialization
            state = self.state[param]
            if len(state) == 0:
                state['step'] = torch.tensor(0.0, dtype=torch.float32)
                state['exp_avg'] = torch.zeros_like(param, memory_format=torch.preserve_format)
                state['exp_avg_sq'] = torch.zeros_like(param, memory_format=torch.preserve_format)

            stored_state = self.state.get(param, None)
            exp_avg = stored_state["exp_avg"]
            exp_avg_sq = stored_state["exp_avg_sq"]
            M = param.numel() // N
            _C.adamUpdate(param, param.grad, exp_avg, exp_avg_sq, visibility, lr, 0.9, 0.999, eps, N, M)

