from data.dataset import register_nucls_sem_seg
from data.datamapper import NuCLSSemSegDatasetMapper
import os
import numpy as np
from detectron2.data import MetadataCatalog, build_detection_train_loader
from detectron2.config import get_cfg
from detectron2.utils.visualizer import Visualizer
import matplotlib.pyplot as plt
from detectron2.modeling import build_backbone
from detectron2.structures import ImageList
from detectron2.projects.deeplab import add_deeplab_config
from config import add_maskformer2_config
from detectron2.modeling import build_model, build_sem_seg_head, build_backbone
from code.model.basicfpnmodel import SimpleSegmentationModel
import torch.nn.functional as F
import torch

cfg = get_cfg()
add_deeplab_config(cfg)
add_maskformer2_config(cfg)
cfg.merge_from_file("./configs/NuCLS-SemanticSegmentation.yaml")
backbone = build_backbone(cfg).to('cuda')
sem_seg_head = build_sem_seg_head(cfg, backbone.output_shape()).to('cuda')


mapper = NuCLSSemSegDatasetMapper(cfg, True)
dataloader = build_detection_train_loader(cfg, mapper=mapper)
# print('DataLoader built successfully with NuCLS semantic segmentation dataset mapper.')
# print ("Min size train:", cfg.INPUT.MIN_SIZE_TRAIN)
# print ("Max size train:", cfg.INPUT.MAX_SIZE_TRAIN)
# print("Crop size:", cfg.INPUT.CROP.SIZE)
vis = iter(dataloader)
first_batch = next(vis)
# print('First batch keys:', first_batch[0].keys())
# image = first_batch[0]['image']
# image_array = image.permute(1, 2, 0).cpu().numpy()
# image_array = image_array.astype(np.uint8)
# # print("Image array shape:", image_array.shape)

# sem_seg = first_batch[0]['sem_seg'].cpu().numpy()
# sem_seg_array = sem_seg.astype(np.uint8)
# print("Sem seg array shape:", sem_seg_array.shape)

# sem_seg_array[sem_seg_array == 0] = 99  # Set background to ignore_label for disregard visualization
# metadata = MetadataCatalog.get(cfg.DATASETS.TRAIN[0])
# print("Number of distinct classes:", np.unique(sem_seg_array))

# visualizer = Visualizer(image_array, metadata, scale=1.0)
# vis = visualizer.draw_dataset_dict(first_batch[0])

#Display the images
# plt.figure(figsize=(12, 8))
# plt.subplot(1, 3, 1)
# plt.imshow(image_array)
# plt.subplot(1, 3, 2)
# plt.imshow(sem_seg_array)
# plt.subplot(1, 3, 3)
# plt.imshow(vis.get_image()[:,:,::-1])
# plt.show()

#Visualize output of Resnet
# resnet50_backbone =  build_backbone(cfg).to('cuda')
# images = [x['image'].to('cuda') for x in first_batch]
# images = ImageList.from_tensors(
#     images,
#     512,
#     True,
# )
# output_features = resnet50_backbone(images.tensor.float())

# print(output_features['res4'])
# print(cfg)

#Extract feature
images = [x["image"].to('cuda') for x in first_batch]
images = ImageList.from_tensors(
            images,
            backbone.size_divisibility,
            padding_constraints=backbone.padding_constraints,
        )
targets = [x['sem_seg'].to('cuda') for x in first_batch]       
targets = ImageList.from_tensors(
    targets, 
    backbone.size_divisibility,
    padding_constraints=backbone.padding_constraints
)
features = backbone(images.tensor.float())
# mask_features, _, multi_scale_features = sem_seg_head(features,targets)
# print("targets shape:", targets.tensor.shape)
# print("mask_features shape:", mask_features.shape)
# print("Number of multi-scale features:", len(multi_scale_features))
# print("Multi-scale feature shapes:")
# for i, feat in enumerate(multi_scale_features):
#     print(f"  Feature {i} shape: {feat.shape}")


# mask_features, _, multi_scale_features  = sem_seg_head.forward_features(features)
# results = sem_seg_head.predictor(mask_features)
# #check number of distinct values in targets
# unique_targets = torch.unique(targets.tensor)
# print("Unique target values:", unique_targets)
# print("mask_features shape:", mask_features.shape)
# print("Predictions shape:", results.shape)
# predict, loss = sem_seg_head(features, targets.tensor)
# print("sem_seg_output_shape:", loss)
