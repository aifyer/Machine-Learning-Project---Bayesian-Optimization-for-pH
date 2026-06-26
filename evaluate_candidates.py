

def evaluate_candidates(
    candidates_norm: torch.Tensor,     
    model_MOBO,
    model_scalar,
    acq_MOBO,
    acq_scalar,
) -> dict:
    """
    Returns GP predictions and INDEPENDENT acquisition values
    (q=1 per candidate) for both models.

    Independent means: each candidate is scored in isolation,
    not conditioned on the other candidates in the batch.
    """
    N       = candidates_norm.shape[0]
    results = {}

    model_MOBO.eval()
    model_scalar.eval()

    with torch.no_grad():
        post_pH                = model_MOBO.models[0].posterior(candidates_norm)
        results["pH_mean"]     = post_pH.mean.squeeze(-1)               
        results["pH_std"]      = post_pH.variance.sqrt().squeeze(-1)    
        post_vis               = model_MOBO.models[1].posterior(candidates_norm)
        results["vis_mean"]    = post_vis.mean.squeeze(-1)              
        results["vis_std"]     = post_vis.variance.sqrt().squeeze(-1)   
        post_scalar            = model_scalar.posterior(candidates_norm)
        results["pHXvis_mean"] = post_scalar.mean.squeeze(-1)           
        results["pHXvis_std"]  = post_scalar.variance.sqrt().squeeze(-1)

    # ── 2. Independent acq values: loop over candidates with q=1 ─────────────
    acq_NEHVI_vals = torch.zeros(N, dtype=candidates_norm.dtype)
    acq_LogNEI_vals = torch.zeros(N, dtype=candidates_norm.dtype)

    with torch.no_grad():
        for i in range(N):
            x_i = candidates_norm[i]              \
                      .unsqueeze(0)               \
                      .unsqueeze(0)               

            acq_NEHVI_vals[i]  = acq_MOBO(x_i)
            acq_LogNEI_vals[i] = acq_scalar(x_i)

    results["acq_MOBO_independent"]  = acq_NEHVI_vals    
    results["acq_scalar_independent"] = acq_LogNEI_vals   
    return results

