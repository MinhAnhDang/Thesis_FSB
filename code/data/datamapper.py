import copy
import logging

import numpy as np
import torch
from torch.nn import functional as F
import cv2

from detectron2.data import MetadataCatalog
from detectron2.config import configurable
from detectron2.data import detection_utils as utils
from detectron2.data import transforms as T
from detectron2.projects.point_rend import ColorAugSSDTransform
from detectron2.structures import BitMasks, Instances

# __all__ = ["NuCLSSemSegDatasetMapper"]

class NuCLSSemSegDatasetMapper:
    
    @configurable
    def __init__(
        self,
        is_train: bool = True,
        *,
        augmentations,
        image_format,
        ignore_label,   
        size_divisibility,
        remove_bkg,
    ):
        # fmt: off
        self.is_train = is_train
        self.tfm_gens = augmentations
        self.image_format = image_format
        self.ignore_label = ignore_label
        self.size_divisibility = size_divisibility
        self.remove_bkg = remove_bkg
        
        # fmt: on
        logger = logging.getLogger(__name__)
        mode = "training" if is_train else "inference"
        logger.info(f"[DatasetMapper] Augmentations used in {mode}: {augmentations}")
        
        
    @classmethod
    def from_config(cls, cfg, is_train: bool = True):
        if is_train:
            # Build augmentations for training
            augs = [
                T.ResizeShortestEdge(
                    cfg.INPUT.MIN_SIZE_TRAIN,
                    cfg.INPUT.MAX_SIZE_TRAIN,
                    cfg.INPUT.MIN_SIZE_TRAIN_SAMPLING,
                )
            ]
            if cfg.INPUT.CROP.ENABLED:
                augs.append(
                    T.RandomCrop_CategoryAreaConstraint(
                        cfg.INPUT.CROP.TYPE,
                        cfg.INPUT.CROP.SIZE,
                        cfg.INPUT.CROP.SINGLE_CATEGORY_MAX_AREA,
                        cfg.MODEL.SEM_SEG_HEAD.IGNORE_VALUE,
                    )
                )
            if cfg.INPUT.COLOR_AUG_SSD:
                augs.append(ColorAugSSDTransform(img_format=cfg.INPUT.FORMAT))
                
        else:
            augs = utils.build_augmentation(cfg, is_train)
            
        dataset_names = cfg.DATASETS.TRAIN
        meta = MetadataCatalog.get(dataset_names[0])
        ignore_label = meta.ignore_label
        # remove_bkg = not cfg.MODEL.MASK_FORMER.TEST.MASKS_BG
        remove_bkg = True
        
        ret = {
            'is_train': is_train,
            'augmentations': augs,
            'image_format': cfg.INPUT.FORMAT,
            'ignore_label': ignore_label,
            'size_divisibility': 512,#cfg.MODEL.SIZE_DIVISIBILITY,
            'remove_bkg': remove_bkg,
        }
        
        return ret
    
    def __call__(self, dataset_dict):
        dataset_dict = copy.deepcopy(dataset_dict)  # it will be modified by code below
        image = utils.read_image(dataset_dict["file_name"], format=self.image_format)
        utils.check_image_size(dataset_dict, image)
        
        if "sem_seg_file_name" in dataset_dict:
            sem_seg_gt = utils.read_image(
                dataset_dict.pop("sem_seg_file_name")
            ).astype("double")
            # print("Number of distinct classes in raw_sem_seg:", np.unique(sem_seg_gt))
            # Check if sem_seg_gt size matches image size
            # if sem_seg_gt.shape[:2] != image.shape[:2]:
            #     sem_seg_gt = self.process_mask_to_match_image_size(sem_seg_gt, image.shape)
            #     # print(f"Padded sem_seg_gt to match image size: {sem_seg_gt.shape}")
            #     # print("Image size:", image.shape) 
        else:
            sem_seg_gt = None
        # Define the augmentation input 
        aug_input = T.AugInput(image, sem_seg=sem_seg_gt)
        # Apply the augmentation:
        aug_input, transforms = T.apply_transform_gens(self.tfm_gens, aug_input)
        image, sem_seg_gt = aug_input.image, aug_input.sem_seg
        
        image = torch.as_tensor(np.ascontiguousarray(image.transpose(2, 0, 1)))
        if sem_seg_gt is not None:
            sem_seg_gt = torch.as_tensor(sem_seg_gt.astype("long"))
            
        # Pad image and segmentation label here
        if self.is_train and self.size_divisibility > 0:
            image_size = (image.shape[-2], image.shape[-1])
            padding_size = [
                0,
                self.size_divisibility - image_size[1],
                0,
                self.size_divisibility - image_size[0],
            ]
            image = F.pad(image, padding_size, value=128).contiguous()
            if sem_seg_gt is not None:
                sem_seg_gt = F.pad(sem_seg_gt, padding_size, value=self.ignore_label).contiguous()
        
        image_shape = (image.shape[-2], image.shape[-1]) #h,w
        dataset_dict["image"] = image
        if sem_seg_gt is not None:
            dataset_dict["sem_seg"] = sem_seg_gt.long()
            
        if "annotations" in dataset_dict:
            raise ValueError("Semantic Segmentation dataset should not have instance annotations")
        
        #Prepare per-category binary masks
        if sem_seg_gt is not None:
            sem_seg_gt = sem_seg_gt.numpy()
            instances = Instances(image_shape)
            classes = np.unique(sem_seg_gt)
            if self.remove_bkg:
                classes = classes[classes != 0]
            instances.gt_classes = torch.tensor(classes, dtype=torch.int64)
            
            masks = []
            for c in classes:
                masks.append(sem_seg_gt == c)
                
            if len(masks) == 0:
                # If no foreground class exists in this image, create a dummy mask
                masks = torch.zeros((0, sem_seg_gt.shape[-2], sem_seg_gt.shape[-1]))
            else:
                masks = BitMasks(
                    torch.stack([torch.from_numpy(np.ascontiguousarray(x.copy())) for x in masks])
                )
                instances.gt_masks = masks.tensor
            dataset_dict["instances"] = instances
        return dataset_dict
    
    def process_mask_to_match_image_size(self, mask, image_shape):
        """Process mask to match the transformed image size."""
        # print("Original mask shape:", mask.shape)
        if image_shape[1] > mask.shape[1]:
            pad = ((0,0),(0, image_shape[1] - mask.shape[1]))
            mask = np.pad(mask, pad, mode='constant', constant_values=self.ignore_label)
        elif image_shape[1] < mask.shape[1]:
            mask = mask[:, :image_shape[1]]
        if image_shape[0] > mask.shape[0]:
            pad = ((0, image_shape[0] - mask.shape[0]),(0, 0))
            mask = np.pad(mask, pad, mode='constant', constant_values=self.ignore_label)
        elif image_shape[0] < mask.shape[0]:
            mask = mask[:image_shape[0], :]
        return mask