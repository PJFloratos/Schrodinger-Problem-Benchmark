from src.models import VelocityMLP, EnergyMLP, SimpleUNet, EnergyUNet
from src.models.components import LightSBM
from src.dynamics.references import (
    ReferenceProcess,
    BrownianReference,
    OUReference,
    MatchedOUReference,
)
from src.dynamics import (
    BaseDynamics,
    CGMDynamics,
    EBMDynamics,
    SCONEDynamics,
    LightSBMDynamics,
    IPFDynamics,
    IMFDynamics,
    FBSDEDynamics,
    SF2MDynamics,
)
from src.training import (
    Trainer,
    IPFTrainer,
    IMFTrainer,
    SF2MTrainer,
    EBMTrainer,
    SCONETrainer,
    ENOTTrainer,
    FBSDETrainer,
    IAMTrainer,
)
from src.metrics import Evaluator
from src.metrics.plot import generate_and_plot
from src.utils import text_logger
from src.utils.seed import derive_seed

import torch
from torch import optim

import os
from omegaconf import DictConfig
from typing import Any, Dict, Tuple, Optional, Union


class Pipeline:
    """Orchestrates the instantiation and training of generative methodologies"""

    logger = text_logger(__name__)

    def __init__(
        self,
        cfg: DictConfig,
        train_dataset: torch.utils.data.Dataset,
        test_dataset: torch.utils.data.Dataset,
        metric_logger: Any,
    ):
        self.cfg = cfg
        self.train_dataset = train_dataset
        self.test_dataset = test_dataset
        self.metric_logger = metric_logger

        # Convert string device to torch.device
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() and cfg.device == "cuda" else "cpu"
        )

        # Safely extract variables that might be overridden by the dataset config
        self.batch_size = self.cfg.dataset.get("batch_size", self.cfg.batch_size)
        self.learning_rate = self.cfg.dataset.get(
            "learning_rate", self.cfg.learning_rate
        )
        self.use_compile = self.cfg.model.get("use_compile", self.cfg.use_compile)
        self.use_amp = self.cfg.model.get("use_amp", self.cfg.use_amp)
        self.use_ema = self.cfg.model.get("use_ema", self.cfg.use_ema)
        self.weight_decay = self.cfg.model.get("weight_decay", self.cfg.weight_decay)

        self.use_scheduler = self.cfg.get("use_scheduler", True)
        self.warmup_steps = int(self.cfg.get("warmup_steps", 500))
        self.min_lr_ratio = float(self.cfg.get("min_lr_ratio", 0.01))

        # Dataset coordinate map: x_norm = (x_raw - dataset_mean) / dataset_scale
        self.dataset_normalize = bool(getattr(self.train_dataset, "normalize", False))
        self.dataset_scale = float(getattr(self.train_dataset, "scale", 1.0))
        self.dataset_mean = torch.as_tensor(
            getattr(self.train_dataset, "mean", 0.0), dtype=torch.float32
        )

        # Mapped Sigma: \tilde{\sigma} = \sigma_{raw} / s
        self.normalized_sigma = self.cfg.sigma / self.dataset_scale

        # Raw-space reference process parameters
        self.sigma = self.cfg.sigma
        self.gamma = self.cfg.gamma

        self.reference = self._build_reference()
        self.dynamics: Optional[BaseDynamics] = None

        self.plot_kwargs = {}

        # Initialize the evaluator internally
        self.evaluator = Evaluator(
            test_ds=self.test_dataset,
            device=self.device,
            sde_steps=self.cfg.eval_sim_steps,
            seed=self.cfg.eval_seed,
        )

    def _build_reference(self) -> ReferenceProcess:
        def __build_brownian() -> BrownianReference:
            raw_sigma_0 = self.cfg.get("sigma_0", None)
            if not self.dataset_normalize:
                sigma = self.sigma
                mean_0 = torch.zeros_like(self.dataset_mean)
                sigma_0 = float(raw_sigma_0) if raw_sigma_0 is not None else None
            else:
                sigma = self.sigma / self.dataset_scale
                mean_0 = -self.dataset_mean / self.dataset_scale
                sigma_0 = (
                    float(raw_sigma_0) / self.dataset_scale
                    if raw_sigma_0 is not None
                    else None
                )
            return BrownianReference(
                sigma=sigma,
                mean_0=mean_0,
                sigma_0=sigma_0,
            )

        def __build_ou() -> Union[OUReference, MatchedOUReference]:
            if not self.dataset_normalize:
                return OUReference(gamma=self.gamma)

            # Raw-space N(0, I_d) -> normalized N(-mean / scale, (1 / scale)^2 I_d)
            return MatchedOUReference(
                gamma=self.gamma,
                mean=-self.dataset_mean / self.dataset_scale,
                std=1.0 / self.dataset_scale,
            )

        def __build_matched_ou() -> Union[OUReference, MatchedOUReference]:
            if not self.dataset_normalize:
                return MatchedOUReference.from_dataset(
                    dataset=self.train_dataset,
                    gamma=self.gamma,
                )
            return OUReference(gamma=self.gamma)

        ref_name = self.cfg.get("reference", "brownian").lower()
        if ref_name == "brownian":
            return __build_brownian()
        elif ref_name == "ou":
            return __build_ou()
        elif ref_name == "matched_ou":
            return __build_matched_ou()

        raise ValueError(f"Unknown reference process: {ref_name!r}")

    def execute(
        self, visualize: bool = True
    ) -> Tuple[torch.nn.Module, Dict[str, float]]:
        """Runs the full training and evaluation lifecycle."""
        # 1. Build and Train
        generative_model, train_metrics = self._build_and_train()

        # 2. Log final selection criteria
        model_type_str = "EMA Weights" if self.cfg.use_ema else "Base Weights (No EMA)"
        amp_str = "Enabled" if self.cfg.use_amp else "Disabled"
        self.logger.info(
            f"Model selected for generation: {model_type_str} | AMP: {amp_str}"
        )

        # 3. Final Evaluation
        eval_res = self.evaluator.evaluate(
            generative_model,
            dynamics=self.dynamics,
            log=True,
            use_amp=self.cfg.use_amp,
            num_samples=self.cfg.eval_gen_samples,
            plot_kwargs=self.plot_kwargs,
        )

        # 4. Visualize final generation samples
        if visualize:
            generate_and_plot(
                generative_model=generative_model,
                dynamics=self.dynamics,
                eval_res=eval_res,
                cfg=self.cfg,
                dataset=self.test_dataset,
                epoch=None,
            )

        return generative_model, eval_res

    def _build_and_train(self) -> Tuple[torch.nn.Module, Dict[str, float]]:
        """Routes to the correct training methodology and returns all evaluation artifacts."""
        self.logger.info(
            f"Initializing training pipeline for model type: {self.cfg.model.type.upper()}"
        )

        if self.cfg.model.type == "ipf":
            return self._run_ipf()
        elif self.cfg.model.type == "imf":
            return self._run_imf()
        elif self.cfg.model.type == "sf2m":
            return self._run_sf2m()
        elif self.cfg.model.type == "ebm":
            return self._run_ebm()
        elif self.cfg.model.type == "scone":
            return self._run_scone()
        elif self.cfg.model.type == "enot":
            return self._run_enot()
        elif self.cfg.model.type == "fbsde":
            return self._run_fbsde()
        elif self.cfg.model.type == "iam":
            return self._run_iam()
        elif self.cfg.model.type == "lightsbm":
            return self._run_lightsbm()
        elif self.cfg.model.type == "cgm":
            return self._run_cgm(coupling="independent")
        elif self.cfg.model.type == "cgm_ot":
            return self._run_cgm(coupling="minibatch")

    def _eval_callback(
        self,
        model: torch.nn.Module,
        direction: str,
        epoch: Optional[int] = None,
        verbose: bool = True,
    ) -> Dict[str, float]:
        """Internal callback passed to the trainers for mid-training evaluation."""

        eval_res = self.evaluator.evaluate(
            model,
            dynamics=self.dynamics,
            num_samples=self.cfg.eval_gen_samples,
            use_amp=self.cfg.use_amp,
            direction=direction,
            epoch=epoch,
            cfg=self.cfg,
            plot_kwargs=self.plot_kwargs,
            verbose=verbose,
        )

        return eval_res

    def _get_model_class_and_kwargs(self, model_type: str):
        """Resolves the base architecture based on the dataset config."""
        dataset_type = str(self.cfg.dataset.type).lower()
        is_image = dataset_type in ("mnist", "cifar10")
        is_energy = model_type in ("ebm", "scone", "enot_potential")

        if is_image:
            channels = int(self.cfg.dataset.input_channels)
            image_size = int(self.cfg.dataset.image_size)
            flat_dim = channels * (image_size**2)
        else:
            flat_dim = int(self.cfg.dataset.input_dim)

        if model_type == "lightsbm":
            return LightSBM, {
                "dim": flat_dim,
                "reference": self.reference,
                "n_potentials": int(self.cfg.model.get("n_potentials", 1000)),
                "S_diagonal_init": float(self.cfg.model.get("S_diagonal_init", 0.1)),
                "max_S_scale": self.cfg.model.get("max_S_scale", None),
                "eps_t": float(self.cfg.model.get("eps_t", 1e-5)),
            }

        if is_image:
            model_cls = EnergyUNet if is_energy else SimpleUNet
            return model_cls, {
                "channels": channels,
                "image_size": image_size,
            }

        mlp_kwargs = {
            "d": flat_dim,
            "hidden": int(self.cfg.get("hidden_dim", 128)),
            "time_dim": int(self.cfg.get("time_dim", 64)),
            "num_blocks": int(self.cfg.get("num_blocks", 4)),
            "dropout": 0.0 if is_energy else float(self.cfg.get("dropout", 0.0)),
            "fourier_scale": float(self.cfg.get("fourier_scale", 0.5)),
            "use_fourier": bool(self.cfg.get("use_fourier", False)),
        }

        if is_energy:
            return EnergyMLP, mlp_kwargs

        return VelocityMLP, mlp_kwargs

    def _build_model(self, model_type: str, context: str, name: str) -> torch.nn.Module:
        """
        Builds a network whose initial weights depend ONLY on (cfg.seed + offset)
        and the architecture, not on how many random numbers were drawn before.

        fork_rng snapshots the global CPU/CUDA RNG state and restores it on exit,
        so the seeding done here does not disturb the rest of the run.
        """
        model_class, kwargs = self._get_model_class_and_kwargs(model_type)

        with torch.random.fork_rng():
            torch.manual_seed(derive_seed(self.cfg.seed, context))
            model = model_class(**kwargs, model_type=model_type)  # built on CPU

        # Same value across solvers => same init.
        checksum = sum(p.detach().double().sum().item() for p in model.parameters())
        self.logger.info(f"[{name}] init checksum: {checksum:.10f}")

        return model.to(self.device)

    def _run_cgm(
        self, coupling: str = "independent"
    ) -> Tuple[torch.nn.Module, Dict[str, float]]:
        model = self._build_model(
            "sde",
            f"{self.cfg.model.type}_model_init",
            name=f"{self.cfg.model.type}-model",
        )
        self.logger.info(
            f"CGM ({coupling}) Model deployed on: {self.device} | Reference: {self.reference}"
        )

        self.dynamics = CGMDynamics(
            reference=self.reference,
            coupling=self.cfg.model.get("coupling", coupling),
            ot_method=self.cfg.model.get("ot_method", "exact"),
            time_weighting=self.cfg.model.get("time_weighting", "bridge_score"),
            steps=self.cfg.eval_sim_steps,
            t_eps=self.cfg.model.get("t_eps", 0.005),
        )

        opt = optim.AdamW(
            model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.cfg.weight_decay,
            fused=True if self.device.type == "cuda" else False,
        )

        self.trainer = Trainer(
            model=model,
            dynamics=self.dynamics,
            dataset=self.train_dataset,
            batch_size=self.batch_size,
            opt=opt,
            metric_logger=self.metric_logger,
            seed=self.cfg.seed,
            device=self.device,
            grad_clip=self.cfg.grad_clip,
            use_amp=self.use_amp,
            use_ema=self.use_ema,
            ema_mu=float(self.cfg.get("ema_mu", 0.999)),
            use_compile=self.use_compile,
            use_scheduler=self.use_scheduler,
            warmup_steps=self.warmup_steps,
            min_lr_ratio=self.min_lr_ratio,
        )

        gen_model, metrics = self.trainer.fit(
            epochs=self.cfg.epochs,
            save_per=self.cfg.model.get("save_interval", 500),
            save_path=self.cfg.models_path,
            eval_callback=self._eval_callback,
            eval_per=self.cfg.eval_per,
            plot_epoch=self.cfg.plot_epoch,
        )

        return gen_model, metrics

    def _run_lightsbm(self) -> Tuple[torch.nn.Module, Dict[str, float]]:
        model = self._build_model(
            "lightsbm",
            "lightsbm_model_init",
            name="lightsbm_model",
        )

        # Initialize mixture centers r_k from training samples before Trainer snapshots EMA
        init_from_dataset = bool(self.cfg.model.get("init_from_dataset", True))
        if init_from_dataset:
            init_gen = torch.Generator().manual_seed(
                derive_seed(self.cfg.seed, "lightsbm_init")
            )
            model.init_from_dataset(self.train_dataset, gen=init_gen)

        self.logger.info(
            f"LightSBM Model deployed on: {self.device} | Reference: {self.reference}"
        )

        coupling = self.cfg.model.get("coupling", None)
        if coupling is not None:
            use_ot = str(coupling).lower() != "independent"
        else:
            use_ot = bool(self.cfg.model.get("use_ot", True))

        self.dynamics = LightSBMDynamics(
            reference=self.reference,
            steps=int(self.cfg.model.get("sim_steps", self.cfg.eval_sim_steps)),
            t_end=1.0,
            use_ot=use_ot,
            ot_method=str(self.cfg.model.get("ot_method", "exact")),
            eps_t=float(self.cfg.model.get("eps_t", 1e-4)),
            exact_sample=bool(self.cfg.model.get("exact_sample", False)),
        )

        lightsbm_lr = float(self.cfg.model.get("learning_rate", self.learning_rate))
        r_lr_ratio = float(
            self.cfg.model.get("r_lr_ratio", 0.0 if init_from_dataset else 1.0)
        )
        if r_lr_ratio <= 0.0:
            model.r.requires_grad_(False)
            param_groups = [
                {
                    "params": [model.log_alpha, model.S_log_diagonal_matrix],
                    "lr": lightsbm_lr,
                }
            ]
        else:
            param_groups = [
                {
                    "params": [model.log_alpha, model.S_log_diagonal_matrix],
                    "lr": lightsbm_lr,
                },
                {"params": [model.r], "lr": r_lr_ratio * lightsbm_lr},
            ]

        opt = optim.AdamW(
            param_groups,
            lr=lightsbm_lr,
            weight_decay=self.weight_decay,
            fused=True if self.device.type == "cuda" else False,
        )

        self.trainer = Trainer(
            model=model,
            dynamics=self.dynamics,
            dataset=self.train_dataset,
            batch_size=self.batch_size,
            opt=opt,
            metric_logger=self.metric_logger,
            seed=self.cfg.seed,
            device=self.device,
            grad_clip=self.cfg.grad_clip,
            use_amp=self.use_amp,
            use_ema=self.use_ema,
            ema_mu=float(self.cfg.get("ema_mu", 0.999)),
            use_compile=self.use_compile,
            use_scheduler=self.use_scheduler,
            warmup_steps=self.warmup_steps,
            min_lr_ratio=self.min_lr_ratio,
        )

        gen_model, metrics = self.trainer.fit(
            epochs=self.cfg.epochs,
            save_per=self.cfg.model.get("save_interval", 500),
            save_path=self.cfg.models_path,
            eval_callback=self._eval_callback,
            eval_per=self.cfg.eval_per,
            plot_epoch=self.cfg.plot_epoch,
        )

        return gen_model, metrics

    def _run_ipf(self) -> torch.nn.Module:
        f_model = self._build_model("sde", "ipf_f_model_init", name="f_model")
        b_model = self._build_model("sde", "ipf_b_model_init", name="b_model")

        self.logger.info(
            f"IPF Models deployed on: {self.device} | Reference: {self.reference}"
        )

        self.dynamics = IPFDynamics(
            reference=self.reference,
            steps=int(self.cfg.model.get("sim_steps", 200)),
            t_end=1.0,
            schedule=str(self.cfg.model.get("schedule", "uniform")),
        )

        f_opt = optim.AdamW(
            f_model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.cfg.weight_decay,
            fused=self.device.type == "cuda",
        )
        b_opt = optim.AdamW(
            b_model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.cfg.weight_decay,
            fused=self.device.type == "cuda",
        )

        self.trainer = IPFTrainer(
            forward_model=f_model,
            backward_model=b_model,
            dynamics=self.dynamics,
            dataset=self.train_dataset,
            forward_opt=f_opt,
            backward_opt=b_opt,
            device=self.device,
            metric_logger=self.metric_logger,
            seed=self.cfg.seed,
            batch_size=self.batch_size,
            num_cache_batches=self.cfg.model.get("num_cache_batches", 10),
            refresh_every=self.cfg.model.get("refresh_every", 500),
            lr_decay=bool(self.cfg.model.get("lr_decay", True)),
            lr_final_ratio=float(self.cfg.model.get("lr_final_ratio", 0.05)),
            grad_clip=self.cfg.grad_clip,
            ema_mu=float(self.cfg.get("ema_mu", 0.999)),
            use_amp=self.use_amp,
            use_ema=self.use_ema,
            use_compile=self.use_compile,
        )

        gen_model, metrics = self.trainer.fit(
            ipf_iterations=self.cfg.epochs,
            inner_iterations=self.cfg.model.get("num_iter", 5000),
            save_per=self.cfg.model.get("save_interval", 500),
            save_path=self.cfg.models_path,
            eval_callback=self._eval_callback,
            eval_per=self.cfg.eval_per,
            use_wrapper=bool(self.cfg.model.get("use_wrapper", False)),
            eval_forward=bool(self.cfg.model.get("eval_forward", False)),
        )

        return gen_model, metrics

    def _run_imf(self) -> torch.nn.Module:
        f_model = self._build_model("sde", "imf_f_model_init", name="f_model")
        b_model = self._build_model("sde", "imf_b_model_init", name="b_model")

        self.logger.info(
            f"IMF Models deployed on: {self.device} | Reference: {self.reference}"
        )

        self.dynamics = IMFDynamics(
            reference=self.reference,
            steps=int(self.cfg.model.get("sim_steps", 200)),
            t_end=1.0,
            eps=float(self.cfg.model.get("eps", self.cfg.model.get("t_eps", 1e-4))),
            schedule=str(self.cfg.model.get("schedule", "uniform")),
        )

        f_opt = optim.AdamW(
            f_model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.cfg.weight_decay,
            fused=self.device.type == "cuda",
        )
        b_opt = optim.AdamW(
            b_model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.cfg.weight_decay,
            fused=self.device.type == "cuda",
        )

        self.trainer = IMFTrainer(
            forward_model=f_model,
            backward_model=b_model,
            dataset=self.train_dataset,
            forward_opt=f_opt,
            backward_opt=b_opt,
            dynamics=self.dynamics,
            device=self.device,
            metric_logger=self.metric_logger,
            seed=self.cfg.seed,
            batch_size=self.batch_size,
            num_cache_batches=self.cfg.model.get("num_cache_batches", 10),
            refresh_every=self.cfg.model.get("refresh_every", 500),
            first_coupling=str(self.cfg.model.get("first_coupling", "ref")),
            symmetric_init=bool(self.cfg.model.get("symmetric_init", False)),
            grad_clip=self.cfg.grad_clip,
            ema_mu=float(self.cfg.get("ema_mu", 0.999)),
            lr_decay=bool(self.cfg.model.get("lr_decay", True)),
            lr_final_ratio=float(self.cfg.model.get("lr_final_ratio", 0.05)),
            use_amp=self.use_amp,
            use_ema=self.use_ema,
            use_compile=self.use_compile,
        )

        gen_model, metrics = self.trainer.fit(
            imf_iterations=self.cfg.epochs,
            inner_iterations=self.cfg.model.get("num_iter", 5000),
            save_per=self.cfg.model.get("save_interval", 500),
            save_path=self.cfg.models_path,
            eval_callback=self._eval_callback,
            eval_per=self.cfg.eval_per,
            use_wrapper=bool(self.cfg.model.get("use_wrapper", False)),
            eval_forward=bool(self.cfg.model.get("eval_forward", False)),
        )

        return gen_model, metrics

    def _run_sf2m(self) -> torch.nn.Module:
        u_model = self._build_model("sde", "sf2m_u_model_init", name="u_model")
        s_model = self._build_model("sde", "sf2m_s_model_init", name="s_model")

        self.logger.info(
            f"SF2M Models deployed on: {self.device} | Reference: {self.reference}"
        )

        self.dynamics = SF2MDynamics(
            reference=self.reference,
            steps=int(self.cfg.model.get("sim_steps", 100)),
            t_end=1.0,
            ot_method=str(self.cfg.model.get("ot_method", "minibatch")),
            sinkhorn_iters=int(self.cfg.model.get("sinkhorn_iters", 200)),
            eps=float(self.cfg.model.get("eps", 1e-4)),
        )

        u_opt = optim.AdamW(
            u_model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.cfg.weight_decay,
            fused=self.device.type == "cuda",
        )
        s_opt = optim.AdamW(
            s_model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.cfg.weight_decay,
            fused=self.device.type == "cuda",
        )

        self.trainer = SF2MTrainer(
            u_model=u_model,
            s_model=s_model,
            dataset=self.train_dataset,
            u_opt=u_opt,
            s_opt=s_opt,
            dynamics=self.dynamics,
            device=self.device,
            metric_logger=self.metric_logger,
            seed=self.cfg.seed,
            batch_size=self.batch_size,
            num_cache_batches=self.cfg.model.get("num_cache_batches", 10),
            refresh_every=self.cfg.model.get("refresh_every", 500),
            grad_clip=self.cfg.grad_clip,
            ema_mu=float(self.cfg.get("ema_mu", 0.999)),
            use_scheduler=self.use_scheduler,
            warmup_steps=self.warmup_steps,
            min_lr_ratio=self.min_lr_ratio,
            use_amp=self.use_amp,
            use_ema=self.use_ema,
            use_compile=self.use_compile,
        )

        gen_model, metrics = self.trainer.fit(
            outer_iterations=self.cfg.epochs,
            inner_iterations=self.cfg.model.get("num_iter", 5000),
            save_per=self.cfg.model.get("save_interval", 500),
            save_path=self.cfg.models_path,
            eval_callback=self._eval_callback,
            eval_per=self.cfg.eval_per,
            eval_inner_per=self.cfg.model.get("eval_inner_per", None),
        )

        return gen_model, metrics

    def _run_ebm(self) -> torch.nn.Module:
        model = self._build_model("ebm", "ebm_model_init", name="ebm_model")
        self.logger.info(
            f"EBM Model deployed on: {self.device} | Reference: {self.reference}"
        )

        self.dynamics = EBMDynamics(
            reference=self.reference,
            ula_steps=self.cfg.model.get("ula_steps", 30),
            ula_step_size=self.cfg.model.get("ula_step_size", 5e-3),
            eta_min=self.cfg.model.get("eta_min", 1e-4),
            infer_steps=self.cfg.model.get("ebm_steps", 1000),
            eta_max_infer=self.cfg.model.get(
                "eta_max_infer", self.cfg.model.get("ula_step_size", 1e-3)
            ),
            eta_min_infer=self.cfg.model.get("eta_min_infer", 1e-4),
            spatial_clip=self.cfg.model.get("spatial_clip", 50.0),
            l2_reg=self.cfg.model.get("l2_reg", 1e-4),
            gp_weight=self.cfg.model.get("gp_weight", 0.0),
        )

        opt = optim.AdamW(
            model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.cfg.weight_decay,
            fused=self.device.type == "cuda",
        )

        self.trainer = EBMTrainer(
            model=model,
            dynamics=self.dynamics,
            dataset=self.train_dataset,
            batch_size=self.batch_size,
            opt=opt,
            metric_logger=self.metric_logger,
            seed=self.cfg.seed,
            device=self.device,
            buffer_size=self.cfg.model.get("buffer_size", 10000),
            cold_start=self.cfg.model.get("cold_start", 0.02),
            grad_clip=self.cfg.grad_clip,
            use_amp=self.use_amp,
            use_ema=self.use_ema,
            ema_mu=float(self.cfg.get("ema_mu", 0.999)),
            use_compile=False,
            use_scheduler=self.use_scheduler,
            warmup_steps=self.warmup_steps,
            min_lr_ratio=self.min_lr_ratio,
        )

        # Safe: replay_buffer_y is eagerly allocated in EBMTrainer.__init__ and mutated in-place
        self.plot_kwargs = {"buffer_y": self.trainer.replay_buffer_y}

        gen_model, metrics = self.trainer.fit(
            epochs=self.cfg.epochs,
            save_per=self.cfg.model.get("save_interval", 500),
            save_path=self.cfg.models_path,
            eval_callback=self._eval_callback,
            eval_per=self.cfg.eval_per,
            plot_epoch=self.cfg.plot_epoch,
        )

        return gen_model, metrics

    def _run_scone(self) -> torch.nn.Module:
        phi_model = self._build_model("ebm", "scone_phi_model_init", name="phi_model")
        psi_model = self._build_model("ebm", "scone_psi_model_init", name="psi_model")
        self.logger.info(
            f"SCONE Dual Models deployed on: {self.device} | Reference: {self.reference}"
        )

        self.dynamics = SCONEDynamics(
            reference=self.reference,
            ula_steps=self.cfg.model.get("ula_steps", 30),
            ula_step_size=float(self.cfg.model.get("ula_step_size", 5e-3)),
            eta_min=float(self.cfg.model.get("eta_min", 1e-4)),
            infer_steps=self.cfg.model.get("scone_steps", 1000),
            eta_max_infer=self.cfg.model.get("eta_max_infer", 5e-3),
            eta_min_infer=self.cfg.model.get("eta_min_infer", 1e-4),
            spatial_clip=self.cfg.model.get("spatial_clip", 10.0),
            l2_reg=self.cfg.model.get("l2_reg", 1e-4),
            gp_weight=self.cfg.model.get("gp_weight", 0.0),
        )

        phi_opt = optim.AdamW(
            phi_model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.cfg.weight_decay,
            fused=self.device.type == "cuda",
        )
        psi_opt = optim.AdamW(
            psi_model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.cfg.weight_decay,
            fused=self.device.type == "cuda",
        )

        self.trainer = SCONETrainer(
            phi_model=phi_model,
            psi_model=psi_model,
            dynamics=self.dynamics,
            dataset=self.train_dataset,
            batch_size=self.batch_size,
            phi_opt=phi_opt,
            psi_opt=psi_opt,
            metric_logger=self.metric_logger,
            seed=self.cfg.seed,
            device=self.device,
            buffer_size=self.cfg.model.get("buffer_size", 10000),
            cold_start=self.cfg.model.get("cold_start", 0.02),
            grad_clip=self.cfg.grad_clip,
            use_amp=self.use_amp,
            use_ema=self.use_ema,
            ema_mu=float(self.cfg.get("ema_mu", 0.999)),
            use_compile=False,
            use_scheduler=self.use_scheduler,
            warmup_steps=self.warmup_steps,
            min_lr_ratio=self.min_lr_ratio,
        )

        # Both buffers are eagerly allocated in SCONETrainer.__init__ and updated in-place
        self.plot_kwargs = {
            "buffer_x": self.trainer.replay_buffer_x,
            "buffer_y": self.trainer.replay_buffer_y,
        }

        gen_model, metrics = self.trainer.fit(
            epochs=self.cfg.epochs,
            save_per=self.cfg.model.get("save_interval", 500),
            eval_callback=self._eval_callback,
            eval_per=self.cfg.eval_per,
            plot_epoch=self.cfg.plot_epoch,
        )

        return gen_model, metrics

    def _run_enot(self) -> torch.nn.Module:
        drift_model = self._build_model(
            "enot_drift", "enot_drift_init", name="drift_model"
        )
        potential_model = self._build_model(
            "ebm", "enot_potential_init", name="potential_model"
        )
        self.logger.info(f"ENOT Dual Models deployed on: {self.device}")

        # Extract specific learning rates for TTUR (Two Time-Scale Update Rule)
        g_lr = self.cfg.model.get("drift_lr", self.learning_rate)
        d_lr = self.cfg.model.get("potential_lr", self.learning_rate / 10.0)

        drift_opt = optim.AdamW(
            drift_model.parameters(),
            lr=g_lr,
            weight_decay=self.weight_decay,
        )
        potential_opt = optim.AdamW(
            potential_model.parameters(),
            lr=d_lr,
            weight_decay=self.weight_decay,
        )

        weight_cfg = self.cfg.model.get("energy_weight", "auto")
        if weight_cfg == "auto":
            # Exact mathematical Schrödinger Bridge formulation: 1 / (2 * epsilon)
            energy_weight = 1.0 / (2.0 * (self.normalized_sigma**2))
        else:
            # If you hardcoded a float in the yaml like `energy_weight: 0.5`
            energy_weight = float(weight_cfg)

        self.trainer = ENOTTrainer(
            drift_model=drift_model,
            potential_model=potential_model,
            dataset=self.train_dataset,
            batch_size=self.batch_size,
            drift_opt=drift_opt,
            potential_opt=potential_opt,
            metric_logger=self.metric_logger,
            seed=self.cfg.seed,
            device=self.device,
            sigma=self.normalized_sigma,
            inner_iters=self.cfg.model.get("inner_iters", 5),
            integration_steps=self.cfg.model.get("integration_steps", 50),
            energy_weight=energy_weight,
            potential_reg=self.cfg.model.get("potential_reg", 1e-3),
            gp_weight=self.cfg.model.get("gp_weight", 0.0),
            grad_clip=self.cfg.grad_clip,
            use_amp=self.use_amp,
            use_ema=self.use_ema,
            use_compile=self.use_compile,  # ENOT uses standard backprop through time, so compilation is safe
        )

        # Configure plotting artifacts for ENOT
        self.plot_kwargs = {"target_epsilon": self.trainer.target_epsilon}

        gen_model, metrics = self.trainer.fit(
            epochs=self.cfg.epochs,
            save_per=self.cfg.model.get("save_interval", 500),
            save_path=self.cfg.models_path,
            eval_callback=self._eval_callback,
            eval_per=self.cfg.eval_per,
        )

        return gen_model, metrics

    def _run_fbsde(self) -> torch.nn.Module:
        f_model = self._build_model("sde", "sbfbsde_f_model_init", name="f_model")
        b_model = self._build_model("sde", "sbfbsde_b_model_init", name="b_model")

        self.logger.info(
            f"SB-FBSDE Models deployed on: {self.device} | Reference: {self.reference}"
        )

        self.dynamics = FBSDEDynamics(
            reference=self.reference,
            steps=int(self.cfg.model.get("sim_steps", 200)),
            t_end=1.0,
            t0=float(self.cfg.model.get("t0", 1e-4)),
            schedule=str(self.cfg.model.get("schedule", "quadratic")),
            include_endpoint=bool(self.cfg.model.get("include_endpoint", False)),
            exact_divergence=bool(self.cfg.model.get("exact_divergence", False)),
        )

        f_opt = optim.AdamW(
            f_model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.cfg.weight_decay,
            fused=self.device.type == "cuda",
        )
        b_opt = optim.AdamW(
            b_model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.cfg.weight_decay,
            fused=self.device.type == "cuda",
        )

        self.trainer = FBSDETrainer(
            forward_model=f_model,
            backward_model=b_model,
            dynamics=self.dynamics,
            dataset=self.train_dataset,
            forward_opt=f_opt,
            backward_opt=b_opt,
            device=self.device,
            metric_logger=self.metric_logger,
            seed=self.cfg.seed,
            batch_size=self.batch_size,
            num_cache_batches=self.cfg.model.get("num_cache_batches", 10),
            refresh_every=self.cfg.model.get("refresh_every", 500),
            grad_clip=self.cfg.grad_clip,
            ema_mu=float(self.cfg.get("ema_mu", 0.999)),
            lr_decay=bool(self.cfg.model.get("lr_decay", True)),
            lr_final_ratio=float(self.cfg.model.get("lr_final_ratio", 0.05)),
            use_amp=self.use_amp,
            use_ema=self.use_ema,
            use_compile=False,  # Disable torch.compile due to double-autograd
            use_dsm_warmup=bool(self.cfg.model.get("use_dsm_warmup", True)),
            stage1_b_iters=self.cfg.model.get("stage1_b_iters", None),
        )

        gen_model, metrics = self.trainer.fit(
            ipf_iterations=self.cfg.epochs,
            inner_iterations=self.cfg.model.get("num_iter", 5000),
            save_per=self.cfg.model.get("save_interval", 500),
            save_path=self.cfg.models_path,
            eval_callback=self._eval_callback,
            eval_per=self.cfg.eval_per,
            use_wrapper=bool(self.cfg.model.get("use_wrapper", False)),
            eval_forward=bool(self.cfg.model.get("eval_forward", False)),
        )

        return gen_model, metrics

    def _run_iam(self) -> Tuple[torch.nn.Module, Dict[str, float]]:
        f_model = self._build_model("iam", "iam_f_model_init", name="f_model")
        b_model = self._build_model("iam", "iam_b_model_init", name="b_model")
        self.logger.info(f"IAM Models deployed on: {self.device}")

        f_opt = optim.AdamW(
            f_model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.cfg.weight_decay,
        )
        b_opt = optim.AdamW(
            b_model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.cfg.weight_decay,
        )

        self.trainer = IAMTrainer(
            forward_model=f_model,
            backward_model=b_model,
            dataset=self.train_dataset,
            forward_opt=f_opt,
            backward_opt=b_opt,
            device=self.device,
            metric_logger=self.metric_logger,
            seed=self.cfg.seed,
            batch_size=self.batch_size,
            sde_steps=self.cfg.model.get("sim_steps", 200),
            num_cache_batches=self.cfg.model.get("num_cache_batches", 10),
            refresh_every=self.cfg.model.get("refresh_every", 500),
            sigma=self.normalized_sigma,
            gamma=self.gamma,
            reference=self.cfg.get("reference", "brownian"),
            first_coupling=self.cfg.model.get("first_coupling", "ind"),
            exact_laplacian=self.cfg.model.get("exact_laplacian", None),
            grad_clip=self.cfg.grad_clip,
            use_amp=False,
            use_ema=self.cfg.use_ema,
            use_compile=False,
        )

        gen_model, metrics = self.trainer.fit(
            imf_iterations=self.cfg.epochs,
            inner_iterations=self.cfg.model.get("num_iter", 5000),
            save_per=self.cfg.model.get("save_interval", 500),
            save_path=self.cfg.models_path,
            eval_callback=self._eval_callback,
            eval_per=self.cfg.eval_per,
            use_wrapper=True,
            eval_forward=False,
        )

        return gen_model, metrics
