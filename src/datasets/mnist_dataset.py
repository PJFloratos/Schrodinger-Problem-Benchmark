import torch
from torchvision import datasets, transforms
from torch.utils.data import Dataset

from sklearn.decomposition import PCA


class MNISTDataset(Dataset):
    def __init__(self, data_dir: str = "./data", train: bool = True) -> None:
        super().__init__()
        # Keep MNIST in [0, 1] so background pixels have zero norm
        transform = transforms.ToTensor()

        self.dataset = datasets.MNIST(
            root=data_dir, train=train, download=True, transform=transform
        )

    def __getitem__(self, index: int) -> torch.Tensor:
        # Return only the image tensor, discarding the label
        img, _ = self.dataset[index]
        return img

    def __len__(self) -> int:
        return len(self.dataset)


class MNISTPCADataset(Dataset):
    """Projects MNIST [0, 1]^784 onto top-d principal components (fitted on train)."""

    _pca_cache: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]] = {}

    def __init__(
        self, data_dir: str = "./data", n_components: int = 10, train: bool = True
    ) -> None:
        super().__init__()
        self.n_components = n_components
        base = datasets.MNIST(
            root=data_dir, train=train, download=True, transform=transforms.ToTensor()
        )
        X = base.data.float().view(len(base), -1) / 255.0  # (N, 784) in [0, 1]

        cache_key = (data_dir, n_components)
        if cache_key not in self._pca_cache:
            train_base = datasets.MNIST(
                root=data_dir,
                train=True,
                download=True,
                transform=transforms.ToTensor(),
            )
            X_train = train_base.data.float().view(len(train_base), -1).numpy() / 255.0
            pca = PCA(n_components=n_components, random_state=42).fit(X_train)
            mean = torch.from_numpy(pca.mean_).float()  # (784,)
            components = torch.from_numpy(pca.components_).float()  # (d, 784)
            self._pca_cache[cache_key] = (mean, components)

        self.mean, self.components = self._pca_cache[cache_key]
        self.data = (X - self.mean) @ self.components.T  # (N, d)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Maps latent vectors (B, d) back to clamped (B, 1, 28, 28) images for visualization."""
        imgs = (z.to(self.components.device) @ self.components + self.mean).clamp(
            0.0, 1.0
        )
        return imgs.view(-1, 1, 28, 28)

    def __getitem__(self, index: int) -> torch.Tensor:
        return self.data[index]

    def __len__(self) -> int:
        return len(self.data)
