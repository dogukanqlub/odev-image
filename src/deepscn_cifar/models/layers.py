import torch
import torch.nn.functional as F


def binary_ste(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x).detach() - x.detach() + x


class BinaryConv2d(torch.nn.Conv2d):
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        bw = binary_ste(self.weight)
        return F.conv2d(
            input,
            bw,
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )
