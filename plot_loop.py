
def plot_MOBO_heatmap_grid(
        models_pH:       list,
        models_vis:      list,
        X_norms:         list,
        Y_pHs:           list,
        Y_viss:          list,
        addId:           list,
        additive_dict:   dict,
        bounds_raws:     list,
        vis_threshold:   float = 0.6,
        pH_threshold:    float = 3.5,
        grid_size:       int   = 100,
        plotName:        str   = "bo_heatmap_MOBO_grid.png",
        pH_vmin              = 0.8,
        pH_vmax              = 13,
        pH_vcenter           = 4.0,
        vis_vmin             = -0.4,
        vis_vmax             = 1.3,
        vis_vcenter          = 0.5,
        n_levels             = 50,
):

    plt.rcParams["font.family"] = "Arial"
    LABEL_FONTSIZE     = 14   
    ROW_TITLE_FONTSIZE = 18   
    COL_TITLE_FONTSIZE = 18   
    CBAR_FONTSIZE      = 12   
    TICK_FONTSIZE      = 11   
    LEGEND_FONTSIZE    = 13   
    n_additives = len(addId)
    pH_norm  = TwoSlopeNorm(vmin=pH_vmin,  vcenter=pH_vcenter,  vmax=pH_vmax)
    vis_norm = TwoSlopeNorm(vmin=vis_vmin, vcenter=vis_vcenter, vmax=vis_vmax)
    row_configs = [
        (models_pH,  Y_pHs,  pH_norm,  "coolwarm", pH_vmin,  pH_vmax,  pH_threshold,  "pH"),
        (models_vis, Y_viss, vis_norm,  "BrBG",     vis_vmin, vis_vmax, vis_threshold, "Visual Clarity Score"),
    ]
    fig, axes = plt.subplots(
        nrows   = 2,
        ncols   = n_additives,
        figsize = (5.5 * n_additives, 10),
    )
    row_texts  = []  
    cbar_axes  = []  

    for row_idx, (model_list, Y_list, norm, cmap,
                  vmin, vmax, threshold, row_title) in enumerate(row_configs):
        row_ims = []
        for col_idx, additive_id in enumerate(addId):
            ax         = axes[row_idx, col_idx]
            model      = model_list[col_idx]
            X_norm     = X_norms[col_idx]
            Y_obs      = Y_list[col_idx].numpy().ravel()
            bounds_raw = bounds_raws[col_idx]
            x1 = torch.linspace(0, 1, grid_size)
            x2 = torch.linspace(0, 1, grid_size)
            X1, X2      = torch.meshgrid(x1, x2, indexing="ij")
            X_grid_norm = torch.stack([X1.ravel(), X2.ravel()], dim=1)
            model.eval()
            with torch.no_grad():
                post      = model.posterior(X_grid_norm)
                mean_grid = post.mean.squeeze().reshape(grid_size, grid_size).numpy()
                std_grid  = post.variance.sqrt().squeeze().reshape(grid_size, grid_size).numpy()
            x1x2_raw = unnormalize(torch.stack([x1, x2], dim=1), bounds=bounds_raw)
            x1_raw   = x1x2_raw[:, 0].numpy()   
            x2_raw   = x1x2_raw[:, 1].numpy()  
            X_raw_np = unnormalize(X_norm, bounds=bounds_raw).numpy()
            im = ax.contourf(
                x2_raw, x1_raw, mean_grid,
                levels = np.linspace(vmin, vmax, n_levels),
                cmap   = cmap,
                norm   = norm,
            )
            row_ims.append(im)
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
                linewidths = 1.2,
                linestyles = "-",
                alpha      = 0.7,
            )
            ax.scatter(
                X_raw_np[:, 1],
                X_raw_np[:, 0],
                c          = Y_obs,
                cmap       = cmap,
                norm       = norm,
                edgecolors = "black",
                linewidths = 0.8,
                s          = 80,
                alpha      = 1.0,
                zorder     = 5,
            )
            if row_idx == 1:
                ax.set_xlabel(
                    "KOH Concentration (M)",
                    fontsize = LABEL_FONTSIZE,
                )
            else:
                ax.set_xticklabels([])
            if col_idx == 0:
                ax.set_ylabel(
                    "Additive Concentration (M)",
                    fontsize = LABEL_FONTSIZE,
                )
            else:
                ax.set_yticklabels([])
            if row_idx == 0:
                add_name = additive_dict.get(additive_id, f"ID {additive_id}")
                ax.set_title(
                    add_name,
                    fontsize   = COL_TITLE_FONTSIZE,
                    pad        = 8,
                )

            ax.tick_params(labelsize=TICK_FONTSIZE)
        txt = fig.text(
            x          = 0,    
            y          = 0.1,     
            s          = row_title,
            fontsize   = ROW_TITLE_FONTSIZE,
            ha         = "center",
            va         = "center",
            rotation   = 90,
        )
        row_texts.append(txt)     
        cbar_ax = fig.add_axes([0.99, 0.5, 0.015, 0.40])   
        cbar = fig.colorbar(row_ims[-1], cax=cbar_ax)
        cbar.set_ticks(np.linspace(vmin, vmax, 11))
        cbar.set_label("")
        cbar.ax.tick_params(labelsize=TICK_FONTSIZE)
        cbar_axes.append(cbar_ax)  
    legend_handles = [
        plt.scatter([], [], c="grey", edgecolors="black", s=80,
                    label="Observed data points"),
        plt.Line2D([0], [0],
                   color     = "blue",
                   linewidth = 1.5,
                   linestyle = "-",
                   alpha     = 1,
                   label     = f"Threshold (pH = {pH_threshold}, Visual Clarity Score = {vis_threshold})"),
        plt.Line2D([0], [0],
                   color     = "grey",
                   linewidth = 1,
                   linestyle = "--",
                   alpha     = 1,
                   label     = "Posterior Uncertainty (σ)"),
    ]

    fig.legend(
        handles        = legend_handles,
        loc            = "lower center",
        ncol           = 3,
        fontsize       = 13,             
        bbox_to_anchor = (0.5, -0.04),
        frameon        = True,
        title          = None, 
    )
    plt.tight_layout()
    for row_idx in range(2):
        bbox_left  = axes[row_idx, 0].get_position()             
        bbox_right = axes[row_idx, n_additives - 1].get_position()  
        y_bottom = bbox_left.y0                    
        y_top    = bbox_left.y1                    
        y_center = (y_bottom + y_top) / 2        
        x_left   = bbox_left.x0                   

        row_texts[row_idx].set_position((
            x_left - 0.04,   
            y_center,       
        ))
        cbar_axes[row_idx].set_position([
            bbox_right.x1 + 0.01,   
            y_bottom,               
            0.015,                  
            y_top - y_bottom,       
        ])
    plt.savefig(plotName, dpi=150, bbox_inches="tight")
    plt.show()

