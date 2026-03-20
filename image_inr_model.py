import torch
import torch.nn as nn

from models import input_mapping, positional_encoding


class ImageINR(nn.Module):
    """
    Implicit Neural Representation for images.

    Maps normalized spatial coordinates to pixel/voxel values.
    - 2D images: input (x, y) in [-1, 1]^2  ->  output (channels,)
    - 3D volumes: input (x, y, z) in [-1, 1]^3  ->  output (channels,)

    Uses Gaussian Fourier feature encoding (default) or sinusoidal positional
    encoding to lift low-dimensional coordinates into a high-frequency space
    before passing through an MLP.
    """

    def __init__(
        self,
        in_dim: int = 2,
        out_channels: int = 1,
        lpos: int = 256,
        hidden_dim: int = 256,
        n_layers: int = 4,
        sigma: float = 10.0,
        gaussian: bool = True,
    ) -> None:
        super().__init__()

        self.in_dim = in_dim
        self.gaussian = gaussian
        self.Lpos = lpos
        self.sigma = sigma

        if gaussian:
            input_size = lpos * 2
            self.B = nn.Parameter(torch.randn([lpos, in_dim]) * sigma)
        else:
            # sinusoidal: lpos frequencies × in_dim × (sin+cos) + raw coords
            input_size = lpos * in_dim * 2 + in_dim
            self.B = None

        layers = [nn.Linear(input_size, hidden_dim), nn.ReLU()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
        layers += [nn.Linear(hidden_dim, out_channels), nn.Sigmoid()]

        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.gaussian:
            x_emb = input_mapping(x, self.B.to(x.device))
        else:
            x_emb = positional_encoding(x, self.Lpos)
        return self.mlp(x_emb)
