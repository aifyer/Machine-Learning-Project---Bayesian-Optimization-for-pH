
import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from botorch.models import SingleTaskGP, MixedSingleTaskGP, ModelListGP
from botorch.models.transforms.outcome import Standardize
from botorch.fit import fit_gpytorch_mll
from botorch.acquisition.logei import qLogExpectedImprovement
from botorch.acquisition.monte_carlo import qExpectedImprovement
from botorch.optim import optimize_acqf
from gpytorch.mlls import SumMarginalLogLikelihood, ExactMarginalLogLikelihood
from botorch.utils.transforms import unnormalize, normalize
from botorch.acquisition.multi_objective    import qExpectedHypervolumeImprovement
from botorch.utils.multi_objective          import is_non_dominated
from botorch.utils.multi_objective.box_decompositions.non_dominated import (
    FastNondominatedPartitioning,
)
from botorch.acquisition.multi_objective import qNoisyExpectedHypervolumeImprovement
from botorch.acquisition import qLogNoisyExpectedImprovement
from matplotlib.colors import TwoSlopeNorm

# ─────────────────────────────────────────────────────────────────────────────
# 1.1 Biuld the models: Single-Objective GP (GP-3: pH × vis)  → used for scalarised optimisation
# ─────────────────────────────────────────────────────────────────────────────
def build_models_2GP(
    X: torch.Tensor,
    Y_pH: torch.Tensor,
    Y_vis: torch.Tensor,
    additive_id: int,
) -> tuple:
    """
    Builds two independent SingleTaskGPs for multi-objective optimisation.

    GP-1 : models pH          (maximise)
    GP-2 : models vis_01      (maximise)
    """
    
    # GP-1 — pH
    gp_pH = SingleTaskGP(
        train_X=X,
        train_Y=Y_pH,
        outcome_transform=Standardize(m=1),
    )

    # GP-2 — visual clarity
    gp_vis = SingleTaskGP(
        train_X=X,
        train_Y=Y_vis,
        outcome_transform=Standardize(m=1),
    )

    
    if additive_id == 31:
        gp_vis.covar_module.base_kernel.lengthscale = torch.tensor([[0.3, 0.15]])
        gp_vis.covar_module.base_kernel.raw_lengthscale.requires_grad_(False)
    model_MOBO = ModelListGP(gp_pH, gp_vis)
    mll_MOBO = SumMarginalLogLikelihood(model_MOBO.likelihood, model_MOBO)
    return model_MOBO, mll_MOBO


# ─────────────────────────────────────────────────────────────────────────────
# 1.2 Biuld the models:  Single-Objective GP (GP-3: pH × vis)  → used for scalarised optimisation
# ─────────────────────────────────────────────────────────────────────────────
def build_models_1GP(
    X: torch.Tensor,
    Y_pHXvis: torch.Tensor,
) -> tuple:
    """
    Builds a single SingleTaskGP for scalarised single-objective optimisation.

    GP-3 : models pH × vis_01  (maximise)
           This directly captures the joint behaviour of both objectives
           as a single scalarised target — avoids double counting.
    
    """
    # GP-3 — pH × visual clarity
    model_scalar = SingleTaskGP(
        train_X=X,
        train_Y=Y_pHXvis,
        outcome_transform=Standardize(m=1),
    )
    mll_scalar = ExactMarginalLogLikelihood(
        model_scalar.likelihood,
        model_scalar,
    )
    return model_scalar, mll_scalar

# ─────────────────────────────────────────────────────────────────────────────
# 1.3 Single-Objective GP (GP-3: add,pH to visual)  → used for scalarised optimisation
# ─────────────────────────────────────────────────────────────────────────────
def build_models_pH2vis(
    X_pH_norm: torch.Tensor,
    Y_vis: torch.Tensor,
) -> tuple:
    """
    Builds a single SingleTaskGP for input additive + pH (instead of KOH conc)
    output: visual-obsevation
    
    """
    # GP-3 — pH × visual clarity
    model_scalar = SingleTaskGP(
        train_X=X_pH_norm,
        train_Y=Y_vis,
        outcome_transform=Standardize(m=1),
    )
    mll_scalar = ExactMarginalLogLikelihood(
        model_scalar.likelihood,
        model_scalar,
    )
    return model_scalar, mll_scalar



# ─────────────────────────────────────────────────────────────────────────────
# 2.1 heatmap for  model_MOBO
# ─────────────────────────────────────────────────────────────────────────────
def plot_MOBO_heatmap(
        model_MOBO:      ModelListGP,
        X_norm:          torch.Tensor,       
        Y_pH:            torch.Tensor,       
        Y_vis:           torch.Tensor, 
        additive_id:     int,  
        additive_dict:   dict, 
        bounds_raw:      torch.Tensor,       
        vis_threshold:   float = 0.6,        
        pH_threshold:    float = 3.5,       
        grid_size:       int   = 100,
        plotName:        str   = "bo_heatmap_MOBO.png",
        pH_vmin              = 0.8,
        pH_vmax              = 13,
        pH_vcenter           = 4.0,   
        vis_vmin             = -0.4,
        vis_vmax             = 1.3,
        vis_vcenter          = 0.5,    
        n_levels             = 50,
):
    """
    Plot GP posterior mean heatmaps for pH and visual score,
    overlaid with observed data points and suggested candidates.
    TwoSlopeNorm is used to skew the colormap center.
    """
    x1 = torch.linspace(0, 1, grid_size)   
    x2 = torch.linspace(0, 1, grid_size)   
    X1, X2 = torch.meshgrid(x1, x2, indexing="ij")
    X_grid_norm = torch.stack([X1.ravel(), X2.ravel()], dim=1)

    model_MOBO.eval()
    with torch.no_grad():
        post_pH  = model_MOBO.models[0].posterior(X_grid_norm)
        pH_mean  = post_pH.mean.squeeze().reshape(grid_size, grid_size).numpy()
        pH_std   = post_pH.variance.sqrt().squeeze().reshape(grid_size, grid_size).numpy()
        post_vis = model_MOBO.models[1].posterior(X_grid_norm)
        vis_mean = post_vis.mean.squeeze().reshape(grid_size, grid_size).numpy()
        vis_std  = post_vis.variance.sqrt().squeeze().reshape(grid_size, grid_size).numpy()

    x1x2_raw = unnormalize(
        torch.stack([x1, x2], dim=1),   
        bounds = bounds_raw             
    )
    x1_raw = x1x2_raw[:, 0].numpy()    
    x2_raw = x1x2_raw[:, 1].numpy()    
    X_raw_np  = unnormalize(X_norm, bounds=bounds_raw).numpy()
    Y_pH_np   = Y_pH.numpy().ravel()
    Y_vis_np  = Y_vis.numpy().ravel()

    pH_norm  = TwoSlopeNorm(vmin=pH_vmin,  vcenter=pH_vcenter,  vmax=pH_vmax)
    vis_norm = TwoSlopeNorm(vmin=vis_vmin, vcenter=vis_vcenter, vmax=vis_vmax)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(
        f"additive_{additive_id}({additive_dict[additive_id]}) Bayesian Optimisation (MOBO) — GP Posterior Mean",
        fontsize=14, fontweight="bold"
    )

    for ax, mean_grid, std_grid, obs_values, title, cmap, threshold, threshold_label, vmin, vmax, norm in zip(
        axes,
        [pH_mean,        vis_mean],
        [pH_std,         vis_std],
        [Y_pH_np,        Y_vis_np],
        ["Predicted pH (mean)",   "Predicted Visual Score (mean)"],
        ["coolwarm",     "BrBG"],
        [pH_threshold,   vis_threshold],
        [f"pH = {pH_threshold}",  f"vis = {vis_threshold}"],
        [pH_vmin,        vis_vmin],    
        [pH_vmax,        vis_vmax],    
        [pH_norm,        vis_norm],    
    ):
        im = ax.contourf(
            x2_raw, x1_raw, mean_grid,
            levels = np.linspace(vmin, vmax, n_levels),  
            cmap   = cmap,
            norm   = norm,             
        )
        cbar = plt.colorbar(im, ax=ax, label="Predicted mean")
        cbar.set_ticks(np.linspace(vmin, vmax, 11))   

        ax.contour(
            x2_raw, x1_raw, std_grid,
            levels     = 5,
            colors     = "white",
            alpha      = 0.4,
            linewidths = 0.8,
            linestyles = "--",
        )
        ax.contour(
            x2_raw, x1_raw, mean_grid,
            levels     = [threshold],
            colors     = "blue",
            linewidths = 1,
            linestyles = "-",
            alpha      = 0.5,
        )
        ax.scatter(
            X_raw_np[:, 1],     
            X_raw_np[:, 0],     
            c          = obs_values,
            cmap       = cmap,
            norm       = norm,         
            edgecolors = "black",
            linewidths = 1,
            s          = 80,
            alpha      = 1,
            zorder     = 5,
        )

        ax.set_xlabel("KOH_final_concentration_M", fontsize=11)
        ax.set_ylabel("add_final_concentration_M", fontsize=11)
        ax.set_title(title, fontsize=12)

    legend_handles = [
        plt.scatter([], [], c="grey",  edgecolors="black", s=100,
                    label="Observed"),
        plt.scatter([], [], marker="*", c="cyan", edgecolors="black", s=250,
                    label="MOBO Candidates (singleModeling - qNEHVI)"),
        mpatches.Patch(color="blue",
                    label=f"Threshold (pH={pH_threshold}, vis={vis_threshold})"),
    ]
    fig.legend(
        handles       = legend_handles,
        loc           = "lower center",
        ncol          = 3,
        fontsize      = 10,
        bbox_to_anchor= (0.5, -0.04),
        frameon       = True,
    )
    plt.tight_layout()
    plt.savefig(plotName, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"✅ Saved: {plotName}")



# ─────────────────────────────────────────────────────────────────────────────
# 2.2 heatmap for  model_scalar
# ─────────────────────────────────────────────────────────────────────────────

def plot_scalar_heatmap(
        model_scalar:        SingleTaskGP,
        X_norm:              torch.Tensor,    
        Y_pHXvis:            torch.Tensor, 
        additive_id:         int,  
        additive_dict:       dict, 
        bounds_raw:          torch.Tensor,    
        grid_size:           int   = 100,
        plotName:            str   ="bo_heatmap_scalar.png",
        n_levels:            int   = 100,
):
    """
    Plot GP posterior mean heatmap for pH × vis (scalar model),
    overlaid with observed data points.
    """
    x1 = torch.linspace(0, 1, grid_size)    
    x2 = torch.linspace(0, 1, grid_size)    
    X1, X2 = torch.meshgrid(x1, x2, indexing="ij")
    X_grid_norm = torch.stack([X1.ravel(), X2.ravel()], dim=1)
    model_scalar.eval()
    with torch.no_grad():
        post_pHXvis  = model_scalar.posterior(X_grid_norm)
        pHXvis_mean  = post_pHXvis.mean.squeeze().reshape(grid_size, grid_size).numpy()
        pHXvis_std   = post_pHXvis.variance.sqrt().squeeze().reshape(grid_size, grid_size).numpy()
    x1x2_raw = unnormalize(
        torch.stack([x1, x2], dim=1),
        bounds = bounds_raw
    )
    x1_raw = x1x2_raw[:, 0].numpy()     
    x2_raw = x1x2_raw[:, 1].numpy()     
    X_raw_np    = unnormalize(X_norm, bounds=bounds_raw).numpy()
    Y_pHXvis_np = Y_pHXvis.numpy().ravel()
    
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    fig.suptitle(
        f"additive_{additive_id}({additive_dict[additive_id]}) Bayesian Optimisation (Scalar) — GP Posterior Mean: pH × vis",
        fontsize=14, fontweight="bold"
    )
    im = ax.contourf(
        x2_raw, x1_raw, pHXvis_mean,
        levels = n_levels,
        cmap   = "RdYlGn",   
    )
    cbar = plt.colorbar(im, ax=ax, label="Predicted pH × vis (mean)")
    ax.contour(
        x2_raw, x1_raw, pHXvis_std,
        levels     = 5,
        colors     = "white",
        alpha      = 0.4,
        linewidths = 0.8,
        linestyles = "--",
    )
    ax.scatter(
        X_raw_np[:, 1],       
        X_raw_np[:, 0],       
        c          = Y_pHXvis_np,
        cmap       = "RdYlGn",
        vmin       = pHXvis_mean.min(),   
        vmax       = pHXvis_mean.max(),   
        edgecolors = "black",
        linewidths = 1,
        s          = 80,
        alpha      = 1,
        zorder     = 5,
    )
    ax.set_xlabel("KOH_final_concentration_M", fontsize=11)
    ax.set_ylabel("add_final_concentration_M", fontsize=11)
    ax.set_title("Predicted pH × vis (mean)", fontsize=12)
    legend_handles = [
        plt.scatter([], [], c="grey", edgecolors="black", s=100,
                    label="Observed"),
    ]
    fig.legend(
        handles        = legend_handles,
        loc            = "lower center",
        ncol           = 2,
        fontsize       = 10,
        bbox_to_anchor = (0.5, -0.04),
        frameon        = True,
    )
    plt.tight_layout()
    plt.savefig(plotName, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"✅ Saved: {plotName}")


# ─────────────────────────────────────────────────────────────────────────────
# 2.3 heatmap for model_pH (visual observation)
# ─────────────────────────────────────────────────────────────────────────────
def plot_pH2Vis_heatmap(
        model_pH:            SingleTaskGP,
        X_pH_norm:           torch.Tensor,
        Y_vis:               torch.Tensor,
        additive_id:         int,  
        additive_dict:       dict,
        bounds_raw:          torch.Tensor,  
        vis_threshold:       float = 0.6,  
        grid_size:           int   = 100,
        plotName:            str   ="bo_heatmap_scalar.png",
        vis_vmin:            float = 0.0,      
        vis_vmax:            float = 10.0,     
        vis_vcenter:         float = 1.8,      
        n_levels:            int   = 100,
):
    """
    Plot GP posterior mean heatmap for visual observation (scalar model),
    overlaid with observed data points and suggested candidates.
    """
    x1 = torch.linspace(0, 1, grid_size)    
    x2 = torch.linspace(0, 1, grid_size)    
    X1, X2 = torch.meshgrid(x1, x2, indexing="ij")
    X_grid_norm = torch.stack([X1.ravel(), X2.ravel()], dim=1)
    model_pH.eval()
    with torch.no_grad():
        post_vis  = model_pH.posterior(X_grid_norm)     
        vis_mean  = post_vis.mean.squeeze().reshape(grid_size, grid_size).numpy()    
        vis_std   = post_vis.variance.sqrt().squeeze().reshape(grid_size, grid_size).numpy()  
    x1x2_raw = unnormalize(
        torch.stack([x1, x2], dim=1),
        bounds = bounds_raw
    )
    x1_raw   = x1x2_raw[:, 0].numpy()     
    x2_raw   = x1x2_raw[:, 1].numpy()     
    X_raw_np = unnormalize(X_pH_norm, bounds=bounds_raw).numpy()
    Y_vis_np = Y_vis.numpy().ravel()
    vis_norm = TwoSlopeNorm(               
        vmin    = vis_vmin,
        vcenter = vis_vcenter,
        vmax    = vis_vmax,
    )
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    fig.suptitle(
        f"additive_{additive_id}({additive_dict[additive_id]}) Bayesian Optimisation (add,pH to Vis) — GP Posterior Mean",
        fontsize=14, fontweight="bold"
    )
    im = ax.contourf(
        x2_raw, x1_raw, vis_mean,          
        levels = np.linspace(vis_vmin, vis_vmax, n_levels),
        cmap   = "BrBG",
        norm   = vis_norm,                 
        extend = "neither",
    )
    cbar = plt.colorbar(im, ax=ax, label="Predicted visual-observation (mean)")
    cbar.set_ticks(np.linspace(vis_vmin, vis_vmax, 11))
    ax.contour(
        x2_raw, x1_raw, vis_std,           
        levels     = 5,
        colors     = "white",
        alpha      = 0.4,
        linewidths = 0.8,
        linestyles = "--",
    )
    ax.contour(
        x2_raw, x1_raw, vis_mean,          
        levels     = [vis_threshold],
        colors     = "blue",
        linewidths = 1,
        linestyles = "-",
        alpha      = 0.4,
    )
    ax.scatter(
        X_raw_np[:, 1],       
        X_raw_np[:, 0],       
        c          = Y_vis_np,
        cmap       = "BrBG",
        norm       = vis_norm,             
        edgecolors = "black",
        linewidths = 1,
        s          = 80,
        alpha      = 1,
        zorder     = 5,
    )
    ax.set_xlabel("pH", fontsize=11)
    ax.set_ylabel("add_final_concentration_M", fontsize=11)
    ax.set_title("Predicted visual-observation (mean)", fontsize=12)
    legend_handles = [
        plt.scatter([], [], c="grey", edgecolors="black", s=100,
                    label="Observed"),
        mpatches.Patch(color="blue",
                    label=f"Threshold (visual = {vis_threshold:.3f})"),
    ]
    fig.legend(
        handles        = legend_handles,
        loc            = "lower center",
        ncol           = 2,
        fontsize       = 10,
        bbox_to_anchor = (0.5, -0.04),
        frameon        = True,
    )
    plt.tight_layout()
    plt.savefig(plotName, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"✅ Saved: {plotName}")
