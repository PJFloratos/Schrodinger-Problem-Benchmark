from src.dynamics import BaseDynamics
from src.metrics.distances import (
    get_mmd,
    get_path_consistency_mse,
    get_drift_mse,
    get_generative_quality_metrics,
)
from src.metrics.plot import (
    generate_and_plot,
    visualize_energy_landscape,
    visualize_enot_landscape,
)
from src.utils.seed import derive_seed
from src.utils import text_logger

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

import os
import time
from tqdm import tqdm
from typing import Dict, Optional, Tuple, Callable, Any


class Evaluator:
    logger = text_logger(__name__)

    def __init__(
        self,
        test_ds: Dataset,
        device: torch.device = torch.device("cpu"),
        sde_steps: int = 100,
        n_gen_samples: Optional[int] = None,  # None -> as many as the test set
        ground_truth_v: Optional[Callable] = None,
        seed: int = 0,
    ) -> None:
        self.device = device
        self.sde_steps = sde_steps
        self.n_gen_samples = n_gen_samples
        self.ground_truth_v = ground_truth_v
        self.seed = seed
        self._x_test = None

        self.dl = DataLoader(
            test_ds,
            batch_size=256,
            shuffle=False,
            generator=torch.Generator().manual_seed(derive_seed(seed, "eval_loader")),
        )

        # Private noise stream for the validation loss, re-seeded on every call.
        self._noise_gen = torch.Generator(device=self.device)
        self._val_seed = derive_seed(seed, "eval_val_noise")

        self._forward_sim_gen = torch.Generator(device=self.device)
        self._forward_sim_seed = derive_seed(seed, "eval_forward_sim")

        self._prior_gen = torch.Generator(device=self.device)
        self._prior_seed = derive_seed(seed, "eval_prior_noise")

        # Global RNGs that evaluate() snapshots and restores (see _rng_shield).
        if self.device.type == "cuda":
            idx = (
                self.device.index
                if self.device.index is not None
                else torch.cuda.current_device()
            )
            self._rng_devices = [idx]
        else:
            self._rng_devices = []

        # Sniff dataset shape to decide which metrics to run. Looking at one item
        item = test_ds[0]
        self.is_image_data = item.ndim == 3  # (C, H, W) per item -> 4D batches

        # Capture the raw shape of a single data item for the solver
        self.data_shape = tuple(item.shape)

        # The quality metrics compare N generated
        # samples against the first N entries of this ordering, so (a) real and generated
        # counts are always equal, (b) every evaluation uses the same real subset, and
        # (c) the subset for a smaller N is contained in the one for a larger N.
        self._ref_perm = torch.randperm(
            len(test_ds),
            generator=torch.Generator().manual_seed(derive_seed(seed, "eval_ref_perm")),
        )

        # Same rule as Trainer: channels_last for images on CUDA. The model handed to
        # evaluate() (the EMA copy) inherits the Trainer's channels_last weights, so
        # feed it inputs in that layout instead of relying on implicit conversions.
        self.memory_format = (
            torch.channels_last
            if (self.device.type == "cuda" and self.is_image_data)
            else torch.contiguous_format
        )

    def evaluate(
        self,
        model: nn.Module,
        dynamics: Optional[BaseDynamics] = None,
        num_samples: int = None,  # To overwrite the global one
        log: bool = False,
        use_amp: bool = True,
        direction: str = "b",
        epoch: Optional[int] = None,
        cfg: Optional[Any] = None,
        plot_kwargs: Optional[Dict[str, Any]] = None,
        verbose: bool = True,
    ) -> Dict[str, float]:

        with torch.random.fork_rng(devices=self._rng_devices):
            return self._evaluate(
                model=model,
                dynamics=dynamics,
                num_samples=num_samples,
                log=log,
                use_amp=use_amp,
                direction=direction,
                epoch=epoch,
                cfg=cfg,
                plot_kwargs=plot_kwargs,
                verbose=verbose,
            )

    def _evaluate(
        self,
        model: nn.Module,
        dynamics: Optional[BaseDynamics],
        num_samples: Optional[int],
        log: bool,
        use_amp: bool,
        direction: str,
        epoch: Optional[int] = None,
        cfg: Optional[Any] = None,
        plot_kwargs: Optional[Dict[str, Any]] = None,
        verbose: bool = True,
    ) -> Dict[str, float]:
        model.eval()
        # 1. Fetch & prep data setup
        # Delegate dataset fetching to _get_test_data unconditionally to ensure
        # it is cached in self._x_test and reused efficiently across evaluations.
        x_true = self._get_test_data()
        n_eval = self._determine_eval_samples(len(x_true), num_samples)

        # 2. Validation Loss (if applicable)
        loss = None
        if direction == "b":
            loss = self._compute_validation_loss(model, dynamics, direction, use_amp)

        # 3. Generate Samples
        x_gen, x_ref, gen_time = self._generate_samples(
            model=model,
            dynamics=dynamics,
            x_true=x_true,
            n_eval=n_eval,
            direction=direction,
            use_amp=use_amp,
        )

        # 4. Compute Metrics
        if getattr(dynamics, "exact_sample", False):
            nfe = 1
        elif getattr(dynamics, "infer_steps", None) is not None:
            nfe = int(dynamics.infer_steps)
        elif getattr(dynamics, "name", None) == "fbsde":
            n_trans = (
                self.sde_steps
                if getattr(dynamics, "include_endpoint", False)
                else max(1, self.sde_steps - 1)
            )
            nfe = n_trans + (
                1 if (direction == "f" and getattr(dynamics, "t0", 0.0) > 0.0) else 0
            )
        elif getattr(dynamics, "name", None) == "sf2m":
            nfe = 2 * int(self.sde_steps)
        else:
            nfe = int(self.sde_steps)

        results = {
            "eval_samples": n_eval,
            "eval_NFEs": nfe,
            "eval_generation_time": gen_time,
        }
        if loss is not None:
            results["eval_loss"] = float(loss)

        metrics = self._compute_metrics(model, x_gen, x_ref, direction)
        results.update(metrics)

        # 5. Logging and Visualization
        if log:
            self._log_results(results)

        if epoch and cfg:
            self._visualize(
                model,
                dynamics,
                results,
                x_true,
                x_gen,
                epoch,
                cfg,
                plot_kwargs,
                verbose,
            )

        return results

    # -------------------------------------------------------------------------
    # Modular Helper Methods
    # -------------------------------------------------------------------------

    def _get_test_data(self) -> torch.Tensor:
        if self._x_test is None:
            self._x_test = torch.cat([z.cpu() for z in self.dl], dim=0)
        return self._x_test

    def _determine_eval_samples(
        self, total_avail: int, requested: Optional[int]
    ) -> int:
        """Determines the number of samples to evaluate based on availability."""
        n_wanted = requested if requested else total_avail
        n_eval = min(n_wanted, total_avail)
        if n_eval < n_wanted:
            Evaluator.logger.warning(
                f"Requested {n_wanted} samples but the test set only has "
                f"{total_avail}; evaluating with {n_eval}."
            )
        return n_eval

    def _compute_validation_loss(
        self,
        model: nn.Module,
        dynamics: Optional[BaseDynamics],
        direction: str,
        use_amp: bool,
    ) -> Optional[float]:
        """Calculates validation health via `dynamics.validation_loss` when supported."""
        amp_dtype = torch.float16 if self.device.type == "cuda" else torch.bfloat16

        if dynamics is None:
            return None

        # Skip iterating over DataLoader if the solver does not define a validation loss
        if type(dynamics).validation_loss is BaseDynamics.validation_loss:
            return None

        gen = self._noise_gen
        gen.manual_seed(self._val_seed)

        total_loss = 0.0
        n_batches = 0
        with torch.inference_mode():
            for z_batch in tqdm(
                self.dl,
                ascii=True,
                desc="    Calculating Loss",
                leave=False,
                position=0,
            ):
                z_batch = z_batch.to(
                    self.device, non_blocking=True, memory_format=self.memory_format
                )
                if hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                    torch.compiler.cudagraph_mark_step_begin()

                with torch.autocast(
                    device_type=self.device.type,
                    dtype=amp_dtype,
                    enabled=use_amp,
                ):
                    batch_loss = dynamics.validation_loss(
                        model=model,
                        z_batch=z_batch,
                        gen=gen,
                        direction=direction,
                        memory_format=self.memory_format,
                    )

                if batch_loss is None:
                    return None

                total_loss += float(batch_loss.item())
                n_batches += 1

        return total_loss / max(1, n_batches)

    def _generate_samples(
        self,
        model: nn.Module,
        dynamics: Optional[BaseDynamics],
        x_true: torch.Tensor,
        n_eval: int,
        direction: str,
        use_amp: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, float]:
        """Handles the forward or backward generation chains."""
        if dynamics is None:
            raise ValueError(
                "Evaluator._generate_samples requires a `dynamics` instance."
            )

        gen_start = time.time()

        if direction == "b":
            # Backward Chain: Prior R_0 -> Data
            x_gen = dynamics.generate(
                model=model,
                shape=self.data_shape,
                n_samples=n_eval,
                device=self.device,
                is_forward=False,
                init_seed=derive_seed(self.seed, "eval_solver_init"),
                step_seed=derive_seed(self.seed, "eval_solver_step"),
                use_amp=use_amp,
                steps=self.sde_steps,
            )
            x_ref = x_true[self._ref_perm[:n_eval]]
        else:
            # Forward Chain: Data -> Prior R_0
            x_init = x_true[self._ref_perm[:n_eval]].to(
                self.device, memory_format=self.memory_format
            )
            x_gen = dynamics.generate(
                model=model,
                x_init=x_init,
                batch_size=256,
                is_forward=True,
                step_seed=self._forward_sim_seed,
                use_amp=use_amp,
                steps=self.sde_steps,
            )
            self._prior_gen.manual_seed(self._prior_seed)
            x_ref = dynamics.sample_prior(
                batch_size=x_gen.shape[0],
                shape=self.data_shape,
                device=self.device,
                gen=self._prior_gen,
                memory_format=self.memory_format,
            ).to(dtype=x_gen.dtype)

        gen_time = time.time() - gen_start

        return x_gen, x_ref, gen_time

    def _compute_metrics(
        self, model: nn.Module, x_gen: torch.Tensor, x_ref: torch.Tensor, direction: str
    ) -> Dict[str, float]:
        """Maps data back to real space and computes distances/qualities."""
        results = {}
        ds = self.dl.dataset
        while hasattr(ds, "dataset"):
            ds = ds.dataset

        if hasattr(ds, "inverse_transform"):
            x_gen = ds.inverse_transform(x_gen)
            x_ref = ds.inverse_transform(x_ref)

        has_image_decoder = hasattr(ds, "to_images")
        if has_image_decoder and direction == "b":
            x_gen = ds.to_images(x_gen).to(x_gen.device)
            x_ref = ds.to_images(x_ref).to(x_ref.device)

        # if self.is_image_data and direction == "b":
        if (self.is_image_data or has_image_decoder) and direction == "b":
            results.update(get_generative_quality_metrics(x_ref, x_gen))
        else:
            results["eval_MMD"] = float(get_mmd(x_ref, x_gen, device=self.device))

            if (
                self.ground_truth_v
                and direction == "b"
                and model.model_type not in ["ebm", "iam", "scone", "sf2m"]
            ):
                results["drift_MSE"] = get_drift_mse(model, self.ground_truth_v, x_gen)

        return results

    def _log_results(self, results: Dict[str, float]) -> None:
        """Helper to pretty-print evaluation metrics."""
        self.logger.info("Evaluation Metrics:")
        for k, v in results.items():
            if isinstance(v, float):
                self.logger.info(f"{k:>20}: {v:.6f}")
            else:
                self.logger.info(f"{k:>20}: {v}")

    def _visualize(
        self,
        model: nn.Module,  # The wrapper
        dynamics: Optional[BaseDynamics],
        results: Dict[str, float],
        x_true: torch.Tensor,
        x_gen: torch.Tensor,
        epoch: int,
        cfg: Any,
        plot_kwargs: Optional[Dict[str, Any]],
        verbose: bool = True,
    ) -> None:
        """Handles metric plotting and landscape visualization for EBM/ENOT."""
        plot_kwargs = plot_kwargs or {}
        if dynamics is not None:
            generate_and_plot(
                generative_model=model,
                dynamics=dynamics,
                eval_res=results,
                cfg=cfg,
                dataset=self.dl.dataset,
                epoch=epoch,
                x_gen=x_gen,
                verbose=verbose,
            )

        if cfg.model.type not in ["ebm", "enot", "scone"] or (
            x_true.ndim != 2 or x_true.shape[1] != 2
        ):
            return

        num_points = min(2000, len(x_true))
        real_idx = torch.randperm(len(x_true))[:num_points]
        real_data = x_true[real_idx].to(self.device)

        # -------------------------------------------------------------
        # EBM Visualization
        # -------------------------------------------------------------
        if cfg.model.type == "ebm":
            buffer_y = plot_kwargs.get("buffer_y")
            if buffer_y is not None:
                # Ensure we don't request more points than the buffer holds
                fake_idx = torch.randperm(buffer_y.size(0))[:num_points]
                buffer_data = buffer_y[fake_idx]

                save_path = os.path.join(
                    cfg.plots_path, f"energy_landscape_epoch_{epoch}.png"
                )
                visualize_energy_landscape(
                    model, real_data, buffer_data, self.device, save_path
                )

        # -------------------------------------------------------------
        # SCONE Visualization
        # -------------------------------------------------------------
        elif cfg.model.type == "scone":
            buffer_y = plot_kwargs.get("buffer_y")

            if buffer_y is not None:
                fake_idx = torch.randperm(buffer_y.size(0))[:num_points]
                buffer_y_data = buffer_y[fake_idx]

                save_path_psi = os.path.join(
                    cfg.plots_path, f"scone_psi_landscape_epoch_{epoch}.png"
                )
                visualize_energy_landscape(
                    model.psi, real_data, buffer_y_data, self.device, save_path_psi
                )

        # -------------------------------------------------------------
        # ENOT Visualization
        # -------------------------------------------------------------
        # elif cfg.model.type == "enot":
        #     with torch.no_grad():
        #         x0 = torch.randn_like(real_data) * cfg.sigma
        #         epsilon = plot_kwargs.get("target_epsilon", cfg.sigma**2)
        #
        #         # Instantiate a clean, local solver specifically for the ENOT plot rollout
        #         sampler = EulerSampler(
        #             model_type="enot", steps=self.sde_steps, use_amp=True
        #         )
        #         xN, _ = sampler.rollout_enot_training(
        #             model=model,
        #             x0=x0,
        #             epsilon=epsilon,
        #         )
        #
        #         save_path = os.path.join(
        #             cfg.plots_path, f"enot_landscape_epoch_{epoch}.png"
        #         )
        #         visualize_enot_landscape(
        #             model.potential,
        #             model.drift,
        #             real_data,
        #             xN,
        #             self.device,
        #             save_path,
        #         )
        elif cfg.model.type == "enot":
            with torch.no_grad():
                save_path = os.path.join(
                    cfg.plots_path, f"enot_landscape_epoch_{epoch}.png"
                )
                if dynamics is not None:
                    x0 = dynamics.sample_prior(
                        batch_size=real_data.shape[0],
                        shape=tuple(real_data.shape[1:]),
                        device=self.device,
                    ).to(dtype=real_data.dtype)
                    xN, _ = dynamics.rollout(
                        model=model,
                        x0=x0,
                        steps=self.sde_steps,
                    )

                    visualize_enot_landscape(
                        model.potential,
                        model.drift,
                        real_data,
                        xN,
                        self.device,
                        save_path,
                    )
