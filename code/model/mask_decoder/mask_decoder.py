from typing import Dict, Tuple, Optional, Callable, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
from detectron2.config import configurable
from detectron2.layers import ShapeSpec, Conv2d, get_norm
from detectron2.modeling.meta_arch.build import META_ARCH_REGISTRY

@META_ARCH_REGISTRY.register()
class MaskDecoder(nn.Module):
    @configurable
    def __init__(self, cfg):
        super().__init__()
        self.conv_dim = cfg.MODEL.MASK_DECODER.CONV_DIM
        self.mask_dim = cfg.MODEL.MASK_DECODER.MASK_DIM
        norm = cfg.MODEL.MASK_DECODER.NORM
        
    @configurable
    def from_config(cls, cfg):
        return {
            "conv_dim": cfg.MODEL.MASK_DECODER.CONV_DIM,
            "mask_dim": cfg.MODEL.MASK_DECODER.MASK_DIM,
            "norm": cfg.MODEL.MASK_DECODER.NORM,
        }
        
    def forward(self, features: Dict[str, torch.Tensor], prototype: torch.Tensor) -> torch.Tensor:
        """
        Forward method for MaskDecoder.
        Args:
            features: dict of feature tensors from the backbone
            prototype: prototype tensor for mask generation. Shape (K, H,W) where K is number of classes
            

        Returns:
            mask_logits: tensor of shape (N, K, H, W) representing the predicted masks
        """
        