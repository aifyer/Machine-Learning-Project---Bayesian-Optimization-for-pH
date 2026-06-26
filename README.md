# Bayesian Optimization for pH and Visual Clarity

This repo is a project I did for building Gaussian process
models and selecting candidate experimental conditions for pH and visual clarity
optimization.

The workflow uses BoTorch and GPyTorch to model experimental responses as a
function of additive concentration and KOH concentration. It supports both
multi-objective modeling of pH and visual clarity, and scalarized single-objective
modeling using a combined pH-by-visual-score response.

## Main Features

- Builds independent Gaussian process models for pH and visual clarity.
- Builds a scalarized Gaussian process model for the combined pH and visual
  clarity objective.
- Uses BoTorch acquisition functions for candidate selection.
- Plots posterior mean and uncertainty heatmaps over concentration grids.
- Evaluates proposed candidates using posterior means, posterior uncertainty,
  and acquisition scores.


## Typical Workflow

1. Prepare experimental data with additive concentration, KOH concentration, pH,
   and visual clarity score columns.
2. Normalize the input concentration values before model fitting.
3. Fit pH and visual clarity Gaussian process models.
4. Build acquisition functions for multi-objective or scalarized optimization.
5. Generate candidate points and evaluate them.
6. Plot posterior heatmaps and selected candidates.



