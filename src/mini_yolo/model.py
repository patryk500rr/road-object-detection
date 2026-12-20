"""Model mini-YOLO: prosty backbone konwolucyjny i głowa 1x1 (jedna klasa albo wiele)."""
import torch
from torch import nn
from torchvision import models

CHANNELS = (3, 16, 32, 64, 128, 256)


def conv_block(c_in, c_out):
    """Warstwy jednego bloku: Conv (stride 2, zmniejsza mapę 2x) + BatchNorm + LeakyReLU."""
    return [
        nn.Conv2d(c_in, c_out, kernel_size=3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.LeakyReLU(),
    ]


class MiniYOLO(nn.Module):
    """Mini-YOLO: obraz `(B, 3, H, W)` -> siatka `(B, S, S, 5 + num_classes)`.

    Backbone ma 5 bloków ze stride 2, więc mapa cech jest 32x mniejsza od
    obrazu i `S = H // 32` (dla 256 px siatka 8x8). Głowa to konwolucja 1x1 z
    `5 + num_classes` kanałami `[obj, x, y, w, h, p_klasa_0, ..., p_klasa_C-1]`,
    wszystkie po sigmoidzie (0-1). Kanały klas to niezależne
    prawdopodobieństwa (jak w YOLOv5/v8, osobny sigmoid na klasę, nie softmax).

    Args:
        num_classes: liczba klas. Dla `1` głowa ma 6 kanałów i kanał klasy nie
            jest trenowany (jak w v1, `state_dict` jak w starszych runach).
        dropout: prawdopodobieństwo wyzerowania całego kanału cech przed głową
            (`Dropout2d`, tylko w trybie `train()`); `0` wyłącza dropout.
            Dropout nie ma wag, więc `state_dict` nie zależy od tego parametru.
    """

    def __init__(self, num_classes=1, dropout=0.0):
        super().__init__()
        self.num_classes = num_classes
        self.backbone = nn.Sequential(*[
            layer
            for c_in, c_out in zip(CHANNELS, CHANNELS[1:])
            for layer in conv_block(c_in, c_out)
        ])
        self.dropout = nn.Dropout2d(dropout)
        self.head = nn.Sequential(
            nn.Conv2d(CHANNELS[-1], 5 + num_classes, kernel_size=1)
        )

    def forward(self, x):
        x = self.backbone(x)
        x = self.dropout(x)
        x = self.head(x)
        x = torch.sigmoid(x)
        return torch.permute(x, (0, 2, 3, 1))


def make_branch(c_in, c_out, c_mid=128):
    return nn.Sequential(
        nn.Conv2d(c_in, c_mid, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_mid),
        nn.LeakyReLU(inplace=True),
        nn.Conv2d(c_mid, c_mid, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_mid),
        nn.LeakyReLU(inplace=True),
        nn.Conv2d(c_mid, c_out, kernel_size=1)
    )


class MiniYOLOResNet18_S16(nn.Module):
    """Mini-YOLO z pretrenowanym backbone ResNet18: `(B, 3, H, W)` -> `(B, S, S, 5 + num_classes)`.

    Backbone to ResNet18 z wagami ImageNet (`ResNet18_Weights.DEFAULT`) bez
    `avgpool` i `fc`, czyli `conv1 .. layer4`. Zmniejsza obraz 32x i daje mapę
    `(B, 512, H/32, W/32)` (dla 256 px: 8x8). Głowa najpierw skaluje tę mapę
    do `(S, S)` (`nn.Upsample`, tryb `nearest`), a potem konwolucja 1x1 zamienia
    512 kanałów na `5 + num_classes` kanałów `[obj, x, y, w, h, p_klasa_0, ...]`.
    Na końcu sigmoid (0-1) i permutacja kanałów na koniec, jak w `MiniYOLO`.

    Gdy `S == H // 32`, `Upsample` nic nie zmienia (kopiuje mapę). Gdy `S` jest
    większe (np. 16 dla 256 px), mapa jest tylko powiększana interpolacją, bez
    nowych szczegółów: siatka jest gęstsza, ale cechy zostają z poziomu stride 32.

    Wejście powinno być znormalizowane tak jak w ImageNet (średnia
    `[0.485, 0.456, 0.406]`, odchylenie `[0.229, 0.224, 0.225]`), bo takie dane
    widział pretrenowany backbone.

    Args:
        num_classes: liczba klas (kanały klas: niezależny sigmoid na klasę).
        dropout: prawdopodobieństwo wyzerowania całego kanału cech
            (`Dropout2d` po backbone, przed głową, tylko w trybie `train()`);
            `0` wyłącza dropout.
        S: docelowy rozmiar siatki (`S x S`) na wyjściu.
    """
    def __init__(self, num_classes=1, dropout=0.0, head_decoupled=False):
        nn.Module.__init__(self)
        self.num_classes = num_classes
        self.dropout = nn.Dropout2d(dropout)
        self.head_decoupled = head_decoupled
        r = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.backbone_c3 = nn.Sequential(*list(r.children())[:-3])
        self.backbone_c4 = nn.Sequential(*list(r.children())[-3])
        self.up = nn.Upsample(scale_factor=2, mode='nearest')
        self.reduce = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(inplace=True)
        )
        if not head_decoupled:
            self.head = nn.Sequential(
                nn.Conv2d(512, 5 + num_classes, kernel_size=1)
            )
        else:
            self.obj = make_branch(512, 1)
            self.box = make_branch(512, 4)
            self.cls = make_branch(512, num_classes)

    def forward(self, x):
        x_c3 = self.backbone_c3(x)
        x_c4 = self.backbone_c4(x_c3)
        x = torch.cat([x_c3, self.up(self.reduce(x_c4))], dim=1)
        x = self.dropout(x)
        if not self.head_decoupled:
            x = self.head(x)
        else:
            obj = torch.sigmoid(self.obj(x))
            box = self.box(x)
            cls = torch.sigmoid(self.cls(x))
            x = torch.cat([obj, box, cls], dim=1)
        return torch.permute(torch.sigmoid(x), (0, 2, 3, 1))



