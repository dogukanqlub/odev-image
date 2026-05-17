from torch import nn

from deepscn_cifar.models.layers import BinaryConv2d


class BinarySmallCNN(nn.Module):
    def __init__(self, num_classes: int = 10, hybrid: bool = False) -> None:
        super().__init__()
        if hybrid:
            feats = nn.Sequential(
                nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                BinaryConv2d(64, 128, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                BinaryConv2d(128, 256, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )
        else:
            feats = nn.Sequential(
                BinaryConv2d(3, 64, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                BinaryConv2d(64, 128, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                BinaryConv2d(128, 256, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )
        self.features = feats
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.head(x)


def build_model(name: str) -> nn.Module:
    from deepscn_cifar.models.baseline import SmallCNN

    if name == "baseline":
        return SmallCNN()
    if name == "bnn":
        return BinarySmallCNN(hybrid=False)
    if name == "hybrid":
        return BinarySmallCNN(hybrid=True)
    raise ValueError(f"unknown model {name}")
