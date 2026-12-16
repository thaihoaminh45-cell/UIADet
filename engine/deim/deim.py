"""
Copyright (c) 2024 The DEIM Authors. All Rights Reserved.
"""

import torch.nn as nn
from ..core import register
from ..backbone.underwater_backbone import UnderwaterBackboneWrapper


__all__ = ['DEIM', ]


@register()
class DEIM(nn.Module):
    __inject__ = ['backbone', 'encoder', 'decoder', ]

    def __init__(self, \
        backbone: nn.Module,
        encoder: nn.Module,
        decoder: nn.Module,
        use_underwater_backbone: bool = False,
        backbone_in_channels: list = None,
        use_cbam: bool = True,
        use_dsc: bool = False,
        use_msff: bool = True,
        use_wqam: bool = False,
    ):
        super().__init__()
        
        # Wrap backbone with underwater enhancement if enabled
        if use_underwater_backbone:
            if backbone_in_channels is None:
                backbone_in_channels = [512, 1024, 2048]
            self.backbone = UnderwaterBackboneWrapper(
                backbone,
                in_channels_list=backbone_in_channels,
                use_cbam=use_cbam,
                use_dsc=use_dsc,
                use_msff=use_msff,
                use_wqam=use_wqam
            )
        else:
            self.backbone = backbone
            
        self.decoder = decoder
        self.encoder = encoder

    def forward(self, x, targets=None):
        x = self.backbone(x)
        x = self.encoder(x)
        x = self.decoder(x, targets)

        return x

    def deploy(self, ):
        self.eval()
        for m in self.modules():
            if hasattr(m, 'convert_to_deploy'):
                m.convert_to_deploy()
        return self
