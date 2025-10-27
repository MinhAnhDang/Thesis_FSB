import logging

import numpy as np
import torch


from typing import Callable, Dict, List, Optional, Tuple, Union

from torch import nn
import torch.nn.functional as F
from torch.nn.init import xavier_uniform_, constant_, uniform_, normal_
from torch.cuda.amp import autocast
import fvcore.nn.weight_init as weight_init
from detectron2.config import configurable
from detectron2.layers import Conv2d, DeformConv, ShapeSpec, get_norm
from detectron2.modeling import SEM_SEG_HEADS_REGISTRY

# This is a modified FPN decoder.
@SEM_SEG_HEADS_REGISTRY.register()
class BasePixelDecoder(nn.Module):
    @configurable
    def __init__(self,
                 input_shape: Dict[str, ShapeSpec],
                 *,
                 conv_dim:int,
                 mask_dim:int,
                 num_classes:int,
                 norm: Optional[Union[str, Callable]] = None,
                 ):
        """
        Args:
            input_shape: shapes (channels and stride) of the input features
            conv_dims: number of output channels for the intermediate conv layers.
            mask_dim: number of output channels for the final conv layer.
            norm (str or callable): normalization for all conv layers
        """
        super().__init__()
        
        input_shape = sorted(input_shape.items(), key=lambda x: x[1].stride)
        self.in_features = [k for k,v in input_shape] #starting from 'res2' to 'res5'
        feature_channels = [v.channels for k,v in input_shape]
        
        lateral_convs = []
        output_convs = []
        
        use_bias = norm == ""
        for idx, in_channels in enumerate(feature_channels):
            if idx == len(self.in_features) - 1:
                output_norm = get_norm(norm, conv_dim)
                output_conv = Conv2d(
                    in_channels,
                    conv_dim,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    bias=use_bias,
                    norm=output_norm,
                    activation=F.relu,
                )
                weight_init.c2_xavier_fill(output_conv)
                self.add_module(f"layer_{idx+1}", output_conv)
                
                lateral_convs.append(None)
                output_convs.append(output_conv)
            else:
                lateral_norm = get_norm(norm, conv_dim)
                output_norm = get_norm(norm, conv_dim)
                
                lateral_conv = Conv2d(
                    in_channels,
                    conv_dim,
                    kernel_size=1,
                    bias=use_bias,
                    norm=lateral_norm
                )
                output_conv = Conv2d(
                    conv_dim,
                    conv_dim,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    bias=use_bias,
                    norm=output_norm,
                    activation=F.relu,
                )
                weight_init.c2_xavier_fill(lateral_conv)
                weight_init.c2_xavier_fill(output_conv)
                self.add_module(f"adapter){idx+1}", lateral_conv)
                self.add_module(f"layer_{idx+1}", output_conv)
                
                lateral_convs.append(lateral_conv)
                output_convs.append(output_conv)
                
        
        #Place convs into top-down order in forward clearer to make the top-down computation in forward clearer
        self.lateral_convs = lateral_convs[::-1]
        self.output_convs = output_convs[::-1]
        
        self.mask_dim = mask_dim
        self.mask_features = Conv2d(
            conv_dim,
            mask_dim,
            kernel_size=3,
            stride=1,
            padding=1,
        )
        weight_init.c2_xavier_fill(self.mask_features)
        self.num_feature_levels = 3 #always use 3 layers
        
        self.predictor = Conv2d(
            mask_dim,
            num_classes,
            kernel_size=1,
            stride=1,
            padding=0,
            
        )
        weight_init.c2_xavier_fill(self.predictor)
        
    @classmethod
    def from_config(cls, cfg, input_shape:Dict[str, ShapeSpec]):
        ret = {}
        ret["input_shape"] = {
            k:v for k,v in input_shape.items() if k in cfg.MODEL.SEM_SEG_HEAD.IN_FEATURES
        }
        
        ret["conv_dim"] = cfg.MODEL.SEM_SEG_HEAD.CONVS_DIM
        ret["mask_dim"] = cfg.MODEL.SEM_SEG_HEAD.MASK_DIM
        ret["norm"] = cfg.MODEL.SEM_SEG_HEAD.NORM
        ret["num_classes"] = cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES
        # ret["common_stride"] = cfg.MODEL.SEM_SEG_HEAD.COMMON_STRIDE,
        return ret
    
    def forward_features(self, features):
        multi_scale_features = []
        num_cur_levels = 0
        # print(self.in_features)
        
        #Reverse feature maps into top-down order (from low to high resolution)
        for idx, f in enumerate(self.in_features[::-1]):
            x = features[f]
            lateral_conv = self.lateral_convs[idx]
            output_conv = self.output_convs[idx]
            if lateral_conv is None:
                y = output_conv(x)
            else:
                cur_fpn = lateral_conv(x)
                #Following FPN implementation, we use nearest upsampling here
                y = cur_fpn + F.interpolate(y, size=cur_fpn.shape[-2:], mode='nearest')
                y = output_conv(y)
            if num_cur_levels < self.num_feature_levels:
                multi_scale_features.append(y)
                num_cur_levels += 1
        return self.mask_features(y), None, multi_scale_features
    
    
    def forward(self, features, targets=None):
        logger = logging.getLogger(__name__)
        # logger.warning("Calling forward() may cause unpredicted behavior of PixelDecoder module.")
        mask_features, _, multi_scale_features = self.forward_features(features)
        x = self.predictor(mask_features)
        if self.training:
            return None, self.losses(x, targets)
        else:
            x = F.interpolate(
                x,
                size=targets.shape[-2:],
                mode="bilinear",
                align_corners=False,     
            )
            return x, {}
        # return self.forward_features(features)
        
    def losses(self, predictions, targets):
        """
        Args:
            predictions: the output of forward()
            targets: the semantic segmentation ground truth.
        Returns:
            dict of losses
        """
        predictions = predictions.float()
        predictions = F.interpolate(
            predictions,
            size=targets.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        sem_seg_gt = targets
        
        loss = F.cross_entropy(
            predictions,
            sem_seg_gt,
            ignore_index=99,
            reduction="mean",
        )
        
        return {"loss_sem_seg": loss}   
    
    

