# Copyright 2026 The swirl_dynamics Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Diagnostic TensorBoard plotting callback for NiLES."""

from collections.abc import Mapping
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from swirl_dynamics.templates import callbacks
from swirl_dynamics.templates import utils


def _safe_abs_max(arr: np.ndarray) -> float:
  """Returns finite positive max(|arr|), defaulting to 1.0 if empty/zero/NaN."""
  finite = np.abs(arr[np.isfinite(arr)])
  if finite.size == 0:
    return 1.0
  vmax = float(np.max(finite))
  return vmax if vmax > 0.0 else 1.0


@utils.primary_process_only
class NiLESPlotFigures(callbacks.MatplotlibFigureAsImage):
  """Plots radial TKE spectra, rollout MSE curves, and vorticity fields."""

  def on_eval_batches_end(
      self,
      trainer: callbacks.Trainer,
      eval_metrics: Mapping[str, Any],
  ) -> None:
    if "eval_plot_data" not in eval_metrics:
      return
    plot_data = eval_metrics["eval_plot_data"]
    figs: dict[str, plt.Figure] = {}
    try:
      if "mse_curve" in plot_data:
        mse_arr = np.asarray(plot_data["mse_curve"])
        if mse_arr.size > 0:
          mse_curve = (
              np.mean(mse_arr, axis=tuple(range(mse_arr.ndim - 1)))
              if mse_arr.ndim > 1
              else mse_arr
          )
          fig_mse, ax_mse = plt.subplots(
              figsize=(5, 3.5), constrained_layout=True
          )
          figs["rollout_mse"] = fig_mse
          steps = np.arange(1, len(mse_curve) + 1)
          ax_mse.semilogy(steps, np.maximum(mse_curve, 1e-16), linewidth=2.0)
          ax_mse.set_xlabel("Rollout step")
          ax_mse.set_ylabel("Velocity MSE")
          ax_mse.set_title("NiLES Evaluation Rollout MSE")
          ax_mse.grid(True, alpha=0.3)

      if (
          "wavenumbers" in plot_data
          and "pred_spectrum" in plot_data
          and "target_spectrum" in plot_data
      ):
        wavenumbers_arr = np.asarray(plot_data["wavenumbers"])
        pred_arr = np.asarray(plot_data["pred_spectrum"])
        target_arr = np.asarray(plot_data["target_spectrum"])
        if (
            wavenumbers_arr.size > 0
            and pred_arr.size > 0
            and target_arr.size > 0
        ):
          k = (
              wavenumbers_arr.reshape(-1, wavenumbers_arr.shape[-1])[0]
              if wavenumbers_arr.ndim > 1
              else wavenumbers_arr
          )
          pred_spec = (
              np.mean(pred_arr, axis=tuple(range(pred_arr.ndim - 1)))
              if pred_arr.ndim > 1
              else pred_arr
          )
          target_spec = (
              np.mean(target_arr, axis=tuple(range(target_arr.ndim - 1)))
              if target_arr.ndim > 1
              else target_arr
          )

          fig_spec, ax_spec = plt.subplots(
              figsize=(5, 3.5), constrained_layout=True
          )
          figs["tke_spectrum"] = fig_spec
          ax_spec.loglog(
              k,
              np.maximum(target_spec, 1e-16),
              label="Filtered DNS",
              linewidth=2.0,
          )
          ax_spec.loglog(
              k,
              np.maximum(pred_spec, 1e-16),
              "--",
              label="NiLES",
              linewidth=2.0,
          )
          ax_spec.set_xlabel("Wavenumber k")
          ax_spec.set_ylabel("Radial TKE E(k)")
          ax_spec.set_title("Dealiased Radial TKE Spectrum")
          ax_spec.legend()
          ax_spec.grid(True, which="both", alpha=0.3)

      if (
          "pred_vorticity_grid" in plot_data
          and "target_vorticity_grid" in plot_data
      ):
        pred_vort_all = np.asarray(plot_data["pred_vorticity_grid"])
        target_vort_all = np.asarray(plot_data["target_vorticity_grid"])
        if pred_vort_all.size > 0 and target_vort_all.size > 0:
          pred_vort = (
              pred_vort_all.reshape(-1, *pred_vort_all.shape[-2:])[0]
              if pred_vort_all.ndim > 2
              else pred_vort_all
          )
          target_vort = (
              target_vort_all.reshape(-1, *target_vort_all.shape[-2:])[0]
              if target_vort_all.ndim > 2
              else target_vort_all
          )
          err_vort = pred_vort - target_vort
          vmax = _safe_abs_max(
              np.concatenate([target_vort.ravel(), pred_vort.ravel()])
          )

          fig_vort, axes = plt.subplots(
              1, 3, figsize=(11, 3.5), constrained_layout=True
          )
          figs["final_vorticity"] = fig_vort
          im0 = axes[0].imshow(
              target_vort.T,
              origin="lower",
              cmap="RdBu_r",
              vmin=-vmax,
              vmax=vmax,
          )
          axes[0].set_title("Target Vorticity")
          fig_vort.colorbar(im0, ax=axes[0], shrink=0.8)

          im1 = axes[1].imshow(
              pred_vort.T, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax
          )
          axes[1].set_title("NiLES Vorticity")
          fig_vort.colorbar(im1, ax=axes[1], shrink=0.8)

          err_max = _safe_abs_max(err_vort)
          im2 = axes[2].imshow(
              err_vort.T,
              origin="lower",
              cmap="RdBu_r",
              vmin=-err_max,
              vmax=err_max,
          )
          axes[2].set_title("Vorticity Error")
          fig_vort.colorbar(im2, ax=axes[2], shrink=0.8)

          for ax in axes:
            ax.set_xticks([])
            ax.set_yticks([])

      if figs:
        self.write_images(trainer.train_state.int_step, figs)
    finally:
      for fig in figs.values():
        plt.close(fig)
