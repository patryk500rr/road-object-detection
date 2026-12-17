"""Model mini-YOLO v1: prosty backbone konwolucyjny i głowa 1x1."""
import torch
from torch import nn

CHANNELS = (3, 16, 32, 64, 128, 256)


def conv_block(c_in, c_out):
    """Warstwy jednego bloku: Conv (stride 2, zmniejsza mapę 2x) + BatchNorm + LeakyReLU."""
    return [
        nn.Conv2d(c_in, c_out, kernel_size=3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.LeakyReLU(),
    ]


class MiniYOLO(nn.Module):
    """Mini-YOLO v1: obraz `(B, 3, H, W)` -> siatka `(B, S, S, 6)`.

    Backbone ma 5 bloków ze stride 2, więc mapa cech jest 32x mniejsza od
    obrazu i `S = H // 32` (dla 256 px siatka 8x8). Głowa to konwolucja 1x1 z
    6 kanałami `[obj, x, y, w, h, klasa]`, wszystkie po sigmoidzie (0-1).
    """

    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(*[
            layer
            for c_in, c_out in zip(CHANNELS, CHANNELS[1:])
            for layer in conv_block(c_in, c_out)
        ])
        self.head = nn.Sequential(
            nn.Conv2d(CHANNELS[-1], 6, kernel_size=1)
        )

    def forward(self, x):
        x = self.backbone(x)
        x = self.head(x)
        x = torch.sigmoid(x)
        return torch.permute(x, (0, 2, 3, 1))
