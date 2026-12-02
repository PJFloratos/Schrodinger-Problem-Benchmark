import torch
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import Dataset

from sklearn.decomposition import PCA

from typing import Optional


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
    """Projects MNIST [0, 1]^784 onto top-d principal components formatted as (1, H, H)."""

    _pca_cache: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]] = {}

    def __init__(
        self,
        data_dir: str = "./data",
        image_size: int = 12,
        n_components: Optional[int] = None,
        train: bool = True,
        whiten: bool = True,
    ) -> None:
        super().__init__()
        assert image_size % 4 == 0, "image_size must be divisible by 4 for U-Nets"
        self.image_size = image_size
        self.n_components = (
            n_components if n_components is not None else image_size * image_size
        )

        self.whiten = whiten

        assert (
            self.n_components <= image_size * image_size
        ), f"n_components ({self.n_components}) cannot exceed image_size^2 ({image_size ** 2})"

        base = datasets.MNIST(
            root=data_dir, train=train, download=True, transform=transforms.ToTensor()
        )
        X = base.data.float().view(len(base), -1) / 255.0  # (N, 784) in [0, 1]

        # cache_key = (data_dir, self.n_components)
        # if cache_key not in self._pca_cache:
        #     train_base = datasets.MNIST(
        #         root=data_dir,
        #         train=True,
        #         download=True,
        #         transform=transforms.ToTensor(),
        #     )
        #     X_train = train_base.data.float().view(len(train_base), -1).numpy() / 255.0
        #     pca = PCA(n_components=self.n_components, random_state=42).fit(X_train)
        #     mean = torch.from_numpy(pca.mean_).float()  # (784,)
        #     components = torch.from_numpy(pca.components_).float()  # (d, 784)
        #     self._pca_cache[cache_key] = (mean, components)
        #
        # self.mean, self.components = self._pca_cache[cache_key]
        # z = (X - self.mean) @ self.components.T  # (N, d)

        # target_dim = image_size * image_size
        # if self.n_components < target_dim:
        #     z = F.pad(z, (0, target_dim - self.n_components))
        #
        # self.data = z.view(-1, 1, image_size, image_size)

        cache_key = (data_dir, self.n_components)
        if cache_key not in self._pca_cache:
            train_base = datasets.MNIST(
                root=data_dir,
                train=True,
                download=True,
                transform=transforms.ToTensor(),
            )
            X_train = train_base.data.float().view(len(train_base), -1).numpy() / 255.0
            pca = PCA(n_components=self.n_components, random_state=42).fit(X_train)
            mean = torch.from_numpy(pca.mean_).float()
            components = torch.from_numpy(pca.components_).float()
            std = (
                torch.from_numpy(pca.explained_variance_).float().clamp_min(1e-8).sqrt()
            )
            self._pca_cache[cache_key] = (mean, components, std)

        self.mean, self.components, self.std = self._pca_cache[cache_key]
        z = (X - self.mean) @ self.components.T
        if self.whiten:
            z = z / self.std

        self.data = z  # (N, d) vector for VelocityMLP

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Maps latent (B, 1, H, H) or (B, d) tensors back to (B, 1, 28, 28) images in [0, 1]."""
        # z_flat = z.reshape(z.shape[0], -1)[:, : self.n_components].to(
        #     self.components.device
        # )
        # imgs = (z_flat @ self.components + self.mean).clamp(0.0, 1.0)
        # return imgs.view(-1, 1, 28, 28)
        z_flat = z.reshape(z.shape[0], -1)[:, : self.n_components].to(
            self.components.device
        )
        if self.whiten:
            z_flat = z_flat * self.std
        imgs = (z_flat @ self.components + self.mean).clamp(0.0, 1.0)
        return imgs.view(-1, 1, 28, 28)

    def to_images(self, z: torch.Tensor) -> torch.Tensor:
        """Hook for plotting utilities to render decoded 28x28 MNIST digits."""
        return self.decode(z)

    def __getitem__(self, index: int) -> torch.Tensor:
        return self.data[index]

    def __len__(self) -> int:
        return len(self.data)
