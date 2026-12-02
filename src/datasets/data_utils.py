from src.datasets import (
    Toy2DDataset,
    MNISTDataset,
    CIFAR10Dataset,
    MNISTPCADataset,
    SBBenchmarkDataset,
)
from src.dynamics.references import ReferenceProcess, MatchedOUReference

from torch.utils.data import Dataset

from omegaconf import DictConfig
from typing import Dict, Optional, Tuple, Type


TOY2D_TYPES = frozenset(
    {"moons", "swiss_roll", "checkerboard", "gaussian", "8gaussians"}
)

IMAGE_DATASETS: Dict[str, Type[Dataset]] = {
    "mnist": MNISTDataset,
    "cifar10": CIFAR10Dataset,
}


def _build_toy2d(
    cfg: DictConfig,
    dataset_type: str,
    ref: Optional[ReferenceProcess],
) -> Tuple[Toy2DDataset, Toy2DDataset]:
    """Builds train/test 2D synthetic datasets sharing train coordinate statistics."""
    normalize = bool(cfg.dataset.get("normalize", False))
    target_mean = cfg.dataset.get("target_mean", None)
    target_std = cfg.dataset.get("target_std", None)

    train = Toy2DDataset(
        n_samples=cfg.dataset.train_samples,
        dataset_type=dataset_type,
        seed=cfg.seed,
        normalize=normalize,
        target_mean=target_mean,
        target_std=target_std,
    )
    test = Toy2DDataset(
        n_samples=cfg.dataset.test_samples,
        dataset_type=dataset_type,
        seed=cfg.eval_seed,
        stats=train.stats,
        normalize=normalize,
    )
    if isinstance(ref, MatchedOUReference):
        ref.fit(train, per_channel=False)

    return train, test


def _build_image(
    dataset_type: str,
    ref: Optional[ReferenceProcess],
) -> Tuple[Dataset, Dataset]:
    """Builds standard image train/test splits and fits per-channel OU stats if needed."""
    dataset_cls = IMAGE_DATASETS[dataset_type]
    train, test = dataset_cls(train=True), dataset_cls(train=False)
    if isinstance(ref, MatchedOUReference):
        ref.fit(train, per_channel=True)

    return train, test


def _build_mnist_pca(
    cfg: DictConfig,
    ref: Optional[ReferenceProcess],
) -> Tuple[MNISTPCADataset, MNISTPCADataset]:
    """Builds PCA-projected MNIST train/test splits sharing the train PCA basis."""
    # image_size = int(cfg.dataset.get("image_size", 12))
    # n_components = image_size * image_size
    if "input_dim" in cfg.dataset:
        n_components = int(cfg.dataset.input_dim)
    else:
        image_size = int(cfg.dataset.get("image_size", 12))
        n_components = image_size * image_size

    data_dir = str(cfg.dataset.get("data_dir", "./data"))

    train = MNISTPCADataset(
        data_dir=data_dir, image_size=image_size, n_components=n_components, train=True
    )
    test = MNISTPCADataset(
        data_dir=data_dir, image_size=image_size, n_components=n_components, train=False
    )

    if isinstance(ref, MatchedOUReference):
        ref.fit(train, per_channel=False, flatten_mean=True)

    return train, test


def _build_sb_benchmark(
    cfg: DictConfig,
    ref: Optional[ReferenceProcess],
) -> Tuple[SBBenchmarkDataset, SBBenchmarkDataset]:
    """Builds synthetic or empirical closed-form Schrodinger Bridge train/test splits."""
    if ref is None:
        raise ValueError("`ref` must be provided when dataset.type == 'sb_benchmark'.")

    sb_cfg = cfg.dataset.sb
    mode = str(sb_cfg.mode).lower()
    shared_kwargs = dict(
        ref=ref,
        n_components=int(sb_cfg.get("n_components", 5)),
        cov_type=str(sb_cfg.get("cov_type", "isotropic")),
        var=float(sb_cfg.get("var", 0.25)),
        prior_std=sb_cfg.get("prior_std", None),
        n_samples=int(cfg.dataset.train_samples),
        seed=int(cfg.seed),
        bridge_seed=int(sb_cfg.get("bridge_seed", 42)),
        paired=bool(cfg.dataset.get("paired", False)),
        device=cfg.get("device", "cpu"),
    )

    if mode == "synthetic":
        if isinstance(ref, MatchedOUReference) and not ref.is_fitted:
            raise ValueError(
                "Unfitted MatchedOUReference cannot be used with sb.mode='synthetic'."
            )
        train = SBBenchmarkDataset.from_synthetic(
            d=int(cfg.dataset.input_dim),
            geometry=str(sb_cfg.get("geometry", "sphere")),
            radius=float(sb_cfg.get("radius", 5.0)),
            **shared_kwargs,
        )
    elif mode == "empirical":
        base_cfg = DictConfig(
            {
                "dataset": sb_cfg.base_dataset,
                "seed": cfg.seed,
                "eval_seed": cfg.eval_seed,
            }
        )
        base_train, _ = get_dataset(base_cfg)
        if isinstance(ref, MatchedOUReference):
            ref.fit(base_train, per_channel=False, flatten_mean=True)

        max_fit = sb_cfg.base_dataset.get("train_samples", None)
        train = SBBenchmarkDataset.from_empirical(
            target_data=base_train,
            max_fit_samples=int(max_fit) if max_fit is not None else None,
            centroid_mode=str(sb_cfg.get("centroid_mode", "kmeans")),
            attenuation_correction=sb_cfg.get("attenuation_correction", True),
            **shared_kwargs,
        )
    else:
        raise ValueError(f"Unknown SB benchmark mode: {mode!r}")

    test = SBBenchmarkDataset(
        bridge=train.bridge,
        n_samples=int(cfg.dataset.test_samples),
        seed=int(cfg.eval_seed),
        paired=bool(cfg.dataset.get("test_paired", True)),
    )

    return train, test


def get_dataset(
    cfg: DictConfig, ref: Optional[ReferenceProcess] = None
) -> Tuple[Dataset, Dataset]:
    """Constructs (train, test) datasets and fits MatchedOUReference moments if provided."""
    dataset_type = str(cfg.dataset.type).lower()

    if dataset_type in TOY2D_TYPES:
        return _build_toy2d(cfg, dataset_type, ref)

    if dataset_type in IMAGE_DATASETS:
        return _build_image(dataset_type, ref)

    if dataset_type == "mnist_pca":
        return _build_mnist_pca(cfg, ref)

    if dataset_type == "sb_benchmark":
        return _build_sb_benchmark(cfg, ref)

    raise ValueError(f"Unknown dataset type: {dataset_type!r}")
