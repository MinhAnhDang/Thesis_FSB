from typing import Dict, Optional, Tuple, Union, Callable
import torch
import torch.nn as nn
import torch.nn.functional as F
from detectron2.config import configurable
from detectron2.layers import ShapeSpec, Conv2d, get_norm
from detectron2.modeling.meta_arch.build import META_ARCH_REGISTRY

def pseudo_trimap_correction(predicted_mask: torch.Tensor, gt_mask: torch.Tensor, ignore_label:int, threshold) -> torch.Tensor:
    """
    Apply pseudo-trimap correction to the gt_mask.
    
    """
    # Create masks for foreground, background, and unknown regions
    #Convert predicted_mask to binary
    pred_fg_mask = (predicted_mask > 0.0) 
    #Convert gt_mask to binary
    gt_fg_mask = (gt_mask > 0.0)
    

    # UNKNOWN Region (Regions of disagreement/uncertainty)
    # This is the area the model got wrong, but the GT says is foreground.
    unknown_region = gt_fg_mask & (~pred_fg_mask)
    
    #Check for the percent of unknown region and gt_fg_mask
    num_unknown = unknown_region.sum().item()
    num_gt_fg = gt_fg_mask.sum().item()
    if (num_unknown / (num_gt_fg + 1)) > threshold:
        #If unknown region more than threshold, skip correction
        return gt_mask
    # Start with a copy of the GT mask to preserve device/dtype
    corrected_mask = gt_mask.clone()
    #Set the Unknown region to the ignore_label
    corrected_mask = torch.where(
        unknown_region, 
        torch.tensor(ignore_label, dtype=corrected_mask.dtype, device=corrected_mask.device), 
        corrected_mask
    )
    
    return corrected_mask


@META_ARCH_REGISTRY.register()
class PseudoMapCorrector(nn.Module):
    pass 