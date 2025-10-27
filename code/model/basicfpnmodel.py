from typing import Dict, Tuple, Optional, Callable, Union
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from detectron2.config import configurable
from detectron2.layers import ShapeSpec, Conv2d, get_norm
from detectron2.structures import ImageList
from detectron2.utils.registry import Registry
from detectron2.modeling import META_ARCH_REGISTRY, build_backbone, build_sem_seg_head
from detectron2.modeling.backbone import Backbone
from detectron2.modeling.backbone import build_backbone
from detectron2.modeling.postprocessing import sem_seg_postprocess
from model.pixel_decoder.basicfpnhead import BasePixelDecoder

@META_ARCH_REGISTRY.register()
class SimpleSegmentationModel(nn.Module):
    @configurable
    def __init__(self, 
                 backbone: Backbone,
                 sem_seg_head: nn.Module,
                 pixel_mean: Tuple[float],
                 pixel_std: Tuple[float],
    ):
        super().__init__()
        self.backbone = backbone
        self.sem_seg_head = sem_seg_head
        self.register_buffer("pixel_mean", torch.tensor(pixel_mean).view(-1, 1, 1), False)
        self.register_buffer("pixel_std", torch.tensor(pixel_std).view(-1, 1, 1), False)
        
    @classmethod
    def from_config(cls, cfg):
        backbone = build_backbone(cfg)
        sem_seg_head = build_sem_seg_head(cfg, backbone.output_shape())

        return {
            "backbone": backbone,
            "sem_seg_head": sem_seg_head,
            "pixel_mean": cfg.MODEL.PIXEL_MEAN,
            "pixel_std": cfg.MODEL.PIXEL_STD,
        }
        
    @property
    def device(self):
        return self.pixel_mean.device
    
    def forward(self, batched_inputs):
        """
        Args:
            batched_inputs: a list, batched outputs of :class:`DatasetMapper`.
                Each item in the list contains the inputs for one image.
                For now, each item in the list is a dict that contains:
                * image: Tensor, image in (C, H, W) format.
                * sem_seg: Tensor, semantic segmentation ground truth
        Returns:
            list[dict]:
                Each dict is the output for one image.
                The dict contains:
                * sem_seg: Tensor that represents the per-pixel predicted by the head.
                The prediction has shape (K, H, W), where K is the number of classes.
                """
        # print("bathc_inputs", batched_inputs)
        images = [x["image"].to(self.device) for x in batched_inputs]
        images = [(x-self.pixel_mean)/self.pixel_std for x in images]
        images = ImageList.from_tensors(
            images,
            self.backbone.size_divisibility,
            padding_constraints=self.backbone.padding_constraints,
        )
        
        features = self.backbone(images.tensor)

        if "sem_seg" in batched_inputs[0]:
            targets = [x["sem_seg"].to(self.device) for x in batched_inputs]
            targets = ImageList.from_tensors(
                targets,
                self.backbone.size_divisibility,
                padding_constraints=self.backbone.padding_constraints,
            ).tensor
        else:
            targets = None
        
        results, losses = self.sem_seg_head(features, targets)
        # print("losses", losses)
        
        if self.training:
            return losses
        
        processed_results = []
        for result, input_per_image, image_size in zip(results, batched_inputs, images.image_sizes):
            height = input_per_image.get("height", image_size[0])
            width = input_per_image.get("width", image_size[1])
            result = sem_seg_postprocess(result, image_size, height, width)
            processed_results.append({"sem_seg": result})
        return processed_results
    

           
    