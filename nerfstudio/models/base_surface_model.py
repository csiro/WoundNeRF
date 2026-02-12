# ------------------------------------------------------------------------
# Modifications:
# Copyright (c) 2026 Commonwealth Scientific and Industrial Research
# Organisation (CSIRO) ABN 41 687 119 230. All rights reserved.
# - Added semantics training losses
# - Added semantics metrics
# ------------------------------------------------------------------------
# Copyright 2022 The Nerfstudio Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Implementation of Base surface model.
"""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Type, Optional

import torch
import torch.nn.functional as F
from torch.nn import Parameter
from torchmetrics.image import PeakSignalNoiseRatio
from torchmetrics.functional import structural_similarity_index_measure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from torchtyping import TensorType
from typing_extensions import Literal
from nerfstudio.cameras.rays import RayBundle, RaySamples
from nerfstudio.field_components.encodings import NeRFEncoding
from nerfstudio.field_components.field_heads import FieldHeadNames
from nerfstudio.field_components.spatial_distortions import SceneContraction
from nerfstudio.fields.nerfacto_field import TCNNNerfactoField
from nerfstudio.fields.sdf_field import SDFFieldConfig
from nerfstudio.fields.vanilla_nerf_field import NeRFField
from nerfstudio.model_components.losses import (
    L1Loss,
    MSELoss,
    MultiViewLoss,
    ScaleAndShiftInvariantLoss,
    SensorDepthLoss,
    compute_scale_and_shift,
    monosdf_normal_loss,
    S3IM,
)
from nerfstudio.model_components.patch_warping import PatchWarping
from nerfstudio.model_components.ray_samplers import LinearDisparitySampler
from nerfstudio.model_components.renderers import (
    AccumulationRenderer,
    DepthRenderer,
    RGBRenderer,
    SemanticRenderer,
    NormalsRenderer,
)
from nerfstudio.model_components.scene_colliders import (
    AABBBoxCollider,
    NearFarCollider,
    SphereCollider,
)
from nerfstudio.models.base_model import Model, ModelConfig
from nerfstudio.utils import colormaps
from nerfstudio.utils.colors import get_color

import numpy as np
from sklearn.metrics import confusion_matrix
import cv2
import SimpleITK as sitk
import surface_distance as sd

sitk.ProcessObject.SetGlobalWarningDisplay(False)


@dataclass
class SurfaceModelConfig(ModelConfig):
    """Nerfacto Model Config"""

    _target: Type = field(default_factory=lambda: SurfaceModel)
    near_plane: float = 0.05
    """How far along the ray to start sampling."""
    far_plane: float = 4.0
    """How far along the ray to stop sampling."""
    far_plane_bg: float = 1000.0
    """How far along the ray to stop sampling of the background model."""
    background_color: Literal["random", "last_sample", "white", "black"] = "black"
    """Whether to randomize the background color."""
    use_average_appearance_embedding: bool = False
    """Whether to use average appearance embedding or zeros for inference."""
    eikonal_loss_mult: float = 0.1
    """Eikonal loss multiplier."""
    fg_mask_loss_mult: float = 0.01
    """Foreground mask loss multiplier."""
    mono_normal_loss_mult: float = 0.0
    """Monocular normal consistency loss multiplier."""
    mono_depth_loss_mult: float = 0.0
    """Monocular depth consistency loss multiplier."""
    patch_warp_loss_mult: float = 0.0
    """Multi-view consistency warping loss multiplier."""
    patch_size: int = 11
    """Multi-view consistency warping loss patch size."""
    patch_warp_angle_thres: float = 0.3
    """Threshold for valid homograph of multi-view consistency warping loss"""
    min_patch_variance: float = 0.01
    """Threshold for minimal patch variance"""
    topk: int = 4
    """Number of minimal patch consistency selected for training"""
    sensor_depth_truncation: float = 0.015
    """Sensor depth trunction, default value is 0.015 which means 5cm with a rough scale value 0.3 (0.015 = 0.05 * 0.3)"""
    sensor_depth_l1_loss_mult: float = 0.0
    """Sensor depth L1 loss multiplier."""
    sensor_depth_freespace_loss_mult: float = 0.0
    """Sensor depth free space loss multiplier."""
    sensor_depth_sdf_loss_mult: float = 0.0
    """Sensor depth sdf loss multiplier."""
    sparse_points_sdf_loss_mult: float = 0.0
    """rgb loss multiplier for staged training"""
    rgb_loss_mult: float = 1.0
    """sparse point sdf loss multiplier"""
    semantics_loss_mult: float = 0.0
    """semantics labels sdf loss multiplier"""
    only_semantics_walls: bool = False
    """during step 1 geometry warmup correct the walls with semantics"""
    classes_weight: Optional[torch.Tensor] = None
    """for when data has class imbalance"""
    semantic_classes: Optional[torch.Tensor] = None
    """to know which semantic classes are present in the dataset"""
    s3im_loss_mult: float = 0.0
    """S3IM loss multiplier."""
    s3im_kernel_size: int = 4
    """S3IM kernel size."""
    s3im_stride: int = 4
    """S3IM stride."""
    s3im_repeat_time: int = 10
    """S3IM repeat time."""
    s3im_patch_height: int = 32
    """S3IM virtual patch height."""
    sdf_field: SDFFieldConfig = SDFFieldConfig()
    """Config for SDF Field"""
    background_model: Literal["grid", "mlp", "none"] = "mlp"
    """background models"""
    num_samples_outside: int = 32
    """Number of samples outside the bounding sphere for backgound"""
    periodic_tvl_mult: float = 0.0
    """Total variational loss mutliplier"""
    overwrite_near_far_plane: bool = False
    """whether to use near and far collider from command line"""
    scene_contraction_norm: Literal["inf", "l2"] = "inf"
    """Which norm to use for the scene contraction."""


class SurfaceModel(Model):
    """Base surface model

    Args:
        config: Base surface model configuration to instantiate model
    """

    config: SurfaceModelConfig

    def populate_modules(self):
        """Set the fields and modules."""
        super().populate_modules()

        if self.config.scene_contraction_norm == "inf":
            order = float("inf")
        elif self.config.scene_contraction_norm == "l2":
            order = None
        else:
            raise ValueError("Invalid scene contraction norm")

        self.scene_contraction = SceneContraction(order=order)
        # Can we also use contraction for sdf?
        # Fields
        self.field = self.config.sdf_field.setup(
            aabb=self.scene_box.aabb,
            spatial_distortion=self.scene_contraction,
            num_images=self.num_train_data,
            use_average_appearance_embedding=self.config.use_average_appearance_embedding,
        )

        # Collider
        if self.scene_box.collider_type == "near_far":
            self.collider = NearFarCollider(near_plane=self.scene_box.near, far_plane=self.scene_box.far)
        elif self.scene_box.collider_type == "box":
            self.collider = AABBBoxCollider(self.scene_box, near_plane=self.scene_box.near)
        elif self.scene_box.collider_type == "sphere":
            # TODO do we also use near if the ray don't intersect with the sphere
            self.collider = SphereCollider(radius=self.scene_box.radius, soft_intersection=True)
        else:
            raise NotImplementedError

        # command line near and far has highest priority
        if self.config.overwrite_near_far_plane:
            self.collider = NearFarCollider(near_plane=self.config.near_plane, far_plane=self.config.far_plane)

        # background model
        if self.config.background_model == "grid":
            self.field_background = TCNNNerfactoField(
                self.scene_box.aabb,
                spatial_distortion=self.scene_contraction,
                num_images=self.num_train_data,
                use_average_appearance_embedding=self.config.use_average_appearance_embedding,
            )
        elif self.config.background_model == "mlp":
            position_encoding = NeRFEncoding(
                in_dim=3, num_frequencies=10, min_freq_exp=0.0, max_freq_exp=9.0, include_input=True
            )
            direction_encoding = NeRFEncoding(
                in_dim=3, num_frequencies=4, min_freq_exp=0.0, max_freq_exp=3.0, include_input=True
            )

            self.field_background = NeRFField(
                position_encoding=position_encoding,
                direction_encoding=direction_encoding,
                spatial_distortion=self.scene_contraction,
            )
        else:
            # dummy background model
            self.field_background = Parameter(torch.ones(1), requires_grad=False)

        self.sampler_bg = LinearDisparitySampler(num_samples=self.config.num_samples_outside)

        # renderers
        background_color = (
            get_color(self.config.background_color)
            if self.config.background_color in set(["white", "black"])
            else self.config.background_color
        )
        self.renderer_rgb = RGBRenderer(background_color=background_color)
        self.renderer_accumulation = AccumulationRenderer()
        self.renderer_depth = DepthRenderer(method="expected")
        self.renderer_normal = NormalsRenderer()
        self.renderer_semantic = SemanticRenderer()
        self.renderer_roughness = NormalsRenderer()
        # patch warping
        self.patch_warping = PatchWarping(
            patch_size=self.config.patch_size, valid_angle_thres=self.config.patch_warp_angle_thres
        )

        # losses
        self.rgb_loss = L1Loss()
        self.s3im_loss = S3IM(s3im_kernel_size=self.config.s3im_kernel_size, s3im_stride=self.config.s3im_stride, s3im_repeat_time=self.config.s3im_repeat_time, s3im_patch_height=self.config.s3im_patch_height)

        self.eikonal_loss = MSELoss()
        self.depth_loss = ScaleAndShiftInvariantLoss(alpha=0.5, scales=1)
        self.patch_loss = MultiViewLoss(
            patch_size=self.config.patch_size, topk=self.config.topk, min_patch_variance=self.config.min_patch_variance
        )
        self.sensor_depth_loss = SensorDepthLoss(truncation=self.config.sensor_depth_truncation)

        self.crossentropy_loss = torch.nn.CrossEntropyLoss(weight=self.config.classes_weight, ignore_index=-1)

        # metrics
        self.psnr = PeakSignalNoiseRatio(data_range=1.0)
        self.ssim = structural_similarity_index_measure
        self.lpips = LearnedPerceptualImagePatchSimilarity()

    def get_param_groups(self) -> Dict[str, List[Parameter]]:
        param_groups = {}
        param_groups["fields"] = list(self.field.parameters())
        if self.config.background_model != "none":
            param_groups["field_background"] = list(self.field_background.parameters())
        else:
            param_groups["field_background"] = list(self.field_background)
        return param_groups

    @abstractmethod
    def sample_and_forward_field(self, ray_bundle: RayBundle, step: int) -> Dict:
        """_summary_

        Args:
            ray_bundle (RayBundle): _description_
            return_samples (bool, optional): _description_. Defaults to False.
        """

    def get_foreground_mask(self, ray_samples: RaySamples) -> TensorType:
        """_summary_

        Args:
            ray_samples (RaySamples): _description_
        """
        # TODO support multiple foreground type: box and sphere
        inside_sphere_mask = (ray_samples.frustums.get_start_positions().norm(dim=-1, keepdim=True) < 1.0).float()
        return inside_sphere_mask

    def forward_background_field_and_merge(self, ray_samples: RaySamples, field_outputs: Dict) -> Dict:
        """_summary_

        Args:
            ray_samples (RaySamples): _description_
            field_outputs (Dict): _description_
        """

        inside_sphere_mask = self.get_foreground_mask(ray_samples)
        # TODO only forward the points that are outside the sphere if there is a background model

        field_outputs_bg = self.field_background(ray_samples)
        field_outputs_bg[FieldHeadNames.ALPHA] = ray_samples.get_alphas(field_outputs_bg[FieldHeadNames.DENSITY])

        field_outputs[FieldHeadNames.ALPHA] = (
            field_outputs[FieldHeadNames.ALPHA] * inside_sphere_mask
            + (1.0 - inside_sphere_mask) * field_outputs_bg[FieldHeadNames.ALPHA]
        )
        field_outputs[FieldHeadNames.RGB] = (
            field_outputs[FieldHeadNames.RGB] * inside_sphere_mask
            + (1.0 - inside_sphere_mask) * field_outputs_bg[FieldHeadNames.RGB]
        )

        # TODO make everything outside the sphere to be 0
        return field_outputs

    def get_outputs(self, ray_bundle: RayBundle) -> Dict:
        samples_and_field_outputs = self.sample_and_forward_field(ray_bundle=ray_bundle)

        # Shotscuts
        field_outputs = samples_and_field_outputs["field_outputs"]
        ray_samples = samples_and_field_outputs["ray_samples"]
        weights = samples_and_field_outputs["weights"]
        transmittance = samples_and_field_outputs["transmittance"]

        sdf = field_outputs[FieldHeadNames.SDF]
        rgb = self.renderer_rgb(rgb=field_outputs[FieldHeadNames.RGB], weights=weights)
        depth = self.renderer_depth(weights=weights, ray_samples=ray_samples)
        # the rendered depth is point-to-point distance and we should convert to depth
        directions_norm = torch.norm(ray_bundle.directions_norm, dim=-1, keepdim=True)  # [..., 1]
        directions_norm = torch.nan_to_num(directions_norm, nan=1.0, posinf=1.0, neginf=1.0)
        directions_norm = torch.clamp(directions_norm, min=1e-9)  # avoid division by 0
        depth = depth / directions_norm
        
        semantics = self.renderer_semantic(semantics=field_outputs[FieldHeadNames.SEMANTICS], weights=weights)

        normal = self.renderer_normal(normals=field_outputs[FieldHeadNames.NORMAL], weights=weights)
        accumulation = self.renderer_accumulation(weights=weights)

        # TODO add a flat to control how the background model are combined with foreground sdf field
        # background model
        if self.config.background_model != "none" and "bg_transmittance" in samples_and_field_outputs:
            bg_transmittance = samples_and_field_outputs["bg_transmittance"]

            # sample inversely from far to 1000 and points and forward the bg model
            ray_bundle.nears = ray_bundle.fars
            ray_bundle.fars = torch.ones_like(ray_bundle.fars) * self.config.far_plane_bg

            ray_samples_bg = self.sampler_bg(ray_bundle)
            # use the same background model for both density field and occupancy field
            field_outputs_bg = self.field_background(ray_samples_bg)
            weights_bg = ray_samples_bg.get_weights(field_outputs_bg[FieldHeadNames.DENSITY])

            rgb_bg = self.renderer_rgb(rgb=field_outputs_bg[FieldHeadNames.RGB], weights=weights_bg)

            # merge background color to forgound color
            rgb = rgb + bg_transmittance * rgb_bg

        ray_steps = (ray_samples.frustums.starts + ray_samples.frustums.ends) / 2

        outputs = {
            "rgb": rgb,
            "sdf": sdf,
            "weights": weights,
            "transmittance": transmittance,
            "accumulation": accumulation,
            "depth": depth,
            "normal": normal,
            "semantics": semantics,
            "semantic_points": field_outputs[FieldHeadNames.SEMANTICS],
            "ray_points": self.scene_contraction(
                ray_samples.frustums.get_start_positions()
            ),  # used for creating visiblity mask
            "ray_steps": ray_steps,
            "directions_norm": ray_bundle.directions_norm,  # used to scale z_vals for free space and sdf loss
        }

        if self.training:
            grad_points = field_outputs[FieldHeadNames.GRADIENT]
            points_norm = field_outputs["points_norm"]
            outputs.update({"eik_grad": grad_points, "points_norm": points_norm})

            # TODO volsdf use different point set for eikonal loss
            # grad_points = self.field.gradient(eik_points)
            # outputs.update({"eik_grad": grad_points})

            outputs.update(samples_and_field_outputs)

        # TODO how can we move it to neus_facto without out of memory
        if "weights_list" in samples_and_field_outputs:
            weights_list = samples_and_field_outputs["weights_list"]
            ray_samples_list = samples_and_field_outputs["ray_samples_list"]

            for i in range(len(weights_list) - 1):
                outputs[f"prop_depth_{i}"] = self.renderer_depth(
                    weights=weights_list[i], ray_samples=ray_samples_list[i]
                )
        # this is used only in viewer
        outputs["normal_vis"] = (outputs["normal"] + 1.0) / 2.0
        return outputs

    def get_outputs_flexible(self, ray_bundle: RayBundle, additional_inputs: Dict[str, TensorType]) -> Dict:
        """run the model with additional inputs such as warping or rendering from unseen rays
        Args:
            ray_bundle: containing all the information needed to render that ray latents included
            additional_inputs: addtional inputs such as images, src_idx, src_cameras

        Returns:
            dict: information needed for compute gradients
        """
        if self.collider is not None:
            ray_bundle = self.collider(ray_bundle)

        outputs = self.get_outputs(ray_bundle)

        ray_samples = outputs["ray_samples"]
        field_outputs = outputs["field_outputs"]

        if self.config.patch_warp_loss_mult > 0:
            # patch warping
            warped_patches, valid_mask = self.patch_warping(
                ray_samples,
                field_outputs[FieldHeadNames.SDF],
                field_outputs[FieldHeadNames.NORMAL],
                additional_inputs["src_cameras"],
                additional_inputs["src_imgs"],
                pix_indices=additional_inputs["uv"],
            )

            outputs.update({"patches": warped_patches, "patches_valid_mask": valid_mask})

        return outputs


    def nanmean(self, data, **args):
        # This makes it ignore the first 'background' class
        return np.ma.masked_array(data, np.isnan(data)).mean(**args)


    def get_loss_dict(self, outputs, batch, step: int, metrics_dict=None) -> Dict:
        loss_dict = {}
        image = batch["image"].to(self.device)

        if self.training:
            loss_dict["rgb_loss"] = self.config.rgb_loss_mult * self.rgb_loss(image, outputs["rgb"])
            
            if "eik_grad" in outputs:
                # eikonal loss
                grad_theta = outputs["eik_grad"]
                if self.config.eikonal_loss_mult > 0:
                    loss_dict["eikonal_loss"] = ((grad_theta.norm(2, dim=-1) - 1) ** 2).mean() * self.config.eikonal_loss_mult
                # s3im loss
                if self.config.s3im_loss_mult > 0:
                    loss_dict["s3im_loss"] = self.s3im_loss(image, outputs["rgb"]) * self.config.s3im_loss_mult

            # foreground mask loss
            if "fg_mask" in batch and self.config.fg_mask_loss_mult > 0.0:
                fg_label = batch["fg_mask"].float().to(self.device)
                weights_sum = outputs["weights"].sum(dim=1).clip(1e-3, 1.0 - 1e-3)
                loss_dict["fg_mask_loss"] = (
                    F.binary_cross_entropy(weights_sum, fg_label) * self.config.fg_mask_loss_mult
                )

            # monocular normal loss
            if "normal" in batch and self.config.mono_normal_loss_mult > 0.0:
                normal_gt = batch["normal"].to(self.device)
                normal_pred = outputs["normal"]
                loss_dict["normal_loss"] = (
                    monosdf_normal_loss(normal_pred, normal_gt) * self.config.mono_normal_loss_mult
                )

            # monocular depth loss
            if "depth" in batch and self.config.mono_depth_loss_mult > 0.0:
                # TODO check it's true that's we sample from only a single image
                # TODO only supervised pixel that hit the surface and remove hard-coded scaling for depth
                depth_gt = batch["depth"].to(self.device)[..., None]
                depth_pred = outputs["depth"]

                mask = torch.ones_like(depth_gt).reshape(1, 32, -1).bool()
                loss_dict["depth_loss"] = (
                    self.depth_loss(depth_pred.reshape(1, 32, -1), (depth_gt * 50 + 0.5).reshape(1, 32, -1), mask)
                    * self.config.mono_depth_loss_mult
                )

            # sensor depth loss
            if "sensor_depth" in batch and (
                self.config.sensor_depth_l1_loss_mult > 0.0
                or self.config.sensor_depth_freespace_loss_mult > 0.0
                or self.config.sensor_depth_sdf_loss_mult > 0.0
            ):
                l1_loss, free_space_loss, sdf_loss = self.sensor_depth_loss(batch, outputs)

                loss_dict["sensor_l1_loss"] = l1_loss * self.config.sensor_depth_l1_loss_mult
                loss_dict["sensor_freespace_loss"] = free_space_loss * self.config.sensor_depth_freespace_loss_mult
                loss_dict["sensor_sdf_loss"] = sdf_loss * self.config.sensor_depth_sdf_loss_mult

            # multi-view photoconsistency loss as Geo-NeuS
            if "patches" in outputs and self.config.patch_warp_loss_mult > 0.0:
                patches = outputs["patches"]
                patches_valid_mask = outputs["patches_valid_mask"]

                loss_dict["patch_loss"] = (
                    self.patch_loss(patches, patches_valid_mask) * self.config.patch_warp_loss_mult
                )

            # sparse points sdf loss
            if "sparse_sfm_points" in batch and self.config.sparse_points_sdf_loss_mult > 0.0:
                sparse_sfm_points = batch["sparse_sfm_points"].to(self.device)
                sparse_sfm_points_sdf = self.field.forward_geonetwork(sparse_sfm_points)[:, 0].contiguous()
                loss_dict["sparse_sfm_points_sdf_loss"] = (
                    torch.mean(torch.abs(sparse_sfm_points_sdf)) * self.config.sparse_points_sdf_loss_mult
                )

            if "semantic_masks" in batch and self.config.semantics_loss_mult > 0.0:
                ### Flat Multiclass
                tissues_gt = torch.argmax(batch["semantic_masks"], dim=-1) # Beacuse it should be only containing the class index, not a vector
                loss_dict["flat_multiclass_loss"] = self.config.semantics_loss_mult/2 * self.crossentropy_loss(outputs["semantics"], tissues_gt)

            # total variational loss for multi-resolution periodic feature volume
            if self.config.periodic_tvl_mult > 0.0:
                assert self.field.config.encoding_type == "periodic"
                loss_dict["tvl_loss"] = self.field.encoding.get_total_variation_loss() * self.config.periodic_tvl_mult

        return loss_dict

    def display_segmentations(self,gt,image,rgb,pred):
        semantic_overlay = colormaps.apply_colormap_semantic(gt)
        gt_overlay = image.clone()
        mask = (semantic_overlay != 0).any(dim=-1)
        if mask.ndim == 3:
            mask = mask.unsqueeze(-1)
        gt_overlay[mask] = semantic_overlay[mask]
        semantic_overlay = colormaps.apply_colormap_semantic(pred)
        semantic_rgb = colormaps.apply_colormap_semantic(pred)
        rgb_overlay = rgb.clone()
        mask = (semantic_overlay != 0).any(dim=-1)
        if mask.ndim == 3:
            mask = mask.unsqueeze(-1)
        rgb_overlay[mask] = semantic_overlay[mask]

        combined_semantic = torch.cat([gt_overlay, rgb_overlay], dim=1)

        return semantic_rgb, combined_semantic
    
    def get_semantic_metrics(self,true_labels,predicted_labels):
        valid_labels = true_labels!=-1
        true_labels = true_labels[valid_labels]
        predicted_labels = predicted_labels[valid_labels]
        number_classes = self.config.sdf_field.num_semantic_classes

        conf_mat = confusion_matrix(true_labels, predicted_labels, labels=list(range(number_classes)))
        norm_conf_mat = np.transpose(np.transpose(conf_mat) / 
                                        (conf_mat.astype(np.float64).sum(axis=1) + 1e-9))

        missing_class_mask = np.isnan(norm_conf_mat.sum(1)) # missing class will have NaN at corresponding class
        exsiting_class_mask = ~ missing_class_mask

        class_average_accuracy = self.nanmean(np.diagonal(norm_conf_mat))
        total_accuracy = (np.sum(np.diagonal(conf_mat)) / np.sum(conf_mat))
        ious = np.zeros(number_classes)
        for class_id in range(number_classes):
            ious[class_id] = (conf_mat[class_id, class_id] / ((
                np.sum(conf_mat[class_id, :]) + 
                np.sum(conf_mat[:, class_id]) - conf_mat[class_id, class_id]) + 1e-9))
        miou = self.nanmean(ious)
        miou_valid_class = np.mean(ious[exsiting_class_mask])

        return miou, miou_valid_class, total_accuracy, class_average_accuracy

    def get_semantic_metrics_remi(self,mask,output_mask):
        mask_sitk = sitk.GetImageFromArray(mask.astype(np.uint8))
        output_sitk = sitk.GetImageFromArray(output_mask.astype(np.uint8))

        eval_overlap = sitk.LabelOverlapMeasuresImageFilter()
        eval_overlap.Execute(mask_sitk, output_sitk)
          
        lbl = 1
        dice = eval_overlap.GetDiceCoefficient(lbl)
        jaccard = eval_overlap.GetJaccardCoefficient(lbl)

        gt_array = sitk.GetArrayFromImage(output_sitk).astype(bool)
        pred_array = sitk.GetArrayFromImage(mask_sitk).astype(bool)
        surface_distances = sd.compute_surface_distances(gt_array, pred_array, spacing_mm=mask_sitk.GetSpacing())
        HD = sd.compute_robust_hausdorff(surface_distances, percent=100.0)
        HD95 = sd.compute_robust_hausdorff(surface_distances, percent=95.0)

        mask_np = mask.astype(np.uint8)
        rendered_np = output_mask.astype(np.uint8)
        TP = np.float64(np.sum(rendered_np * mask_np))
        FP = np.float64(np.sum(rendered_np * (1 - mask_np)))
        FN = np.float64(np.sum((1 - rendered_np) * mask_np))
        TN = np.float64(np.sum((1 - rendered_np) * (1 - mask_np)))
        precision = TP / (TP + FP) if (TP + FP) > 0 else 0
        fallout = FP / (FP + TN) if (FP + TN) > 0 else 0
        recall = TP / (TP + FN) if (TP + FN) > 0 else 0
        specificity = TN / (TN + FP) if (TN + FP) > 0 else 0
        area_gt = np.sum(mask_np > 0)

        return float(dice), float(jaccard), float(HD), float(HD95), float(FP), float(FN), float(precision), float(recall), float(specificity), float(fallout), float(area_gt)
            
    def get_metrics_dict(self, outputs, batch) -> Dict:
        metrics_dict = {}
        image = batch["image"].to(self.device)
        metrics_dict["psnr"] = self.psnr(outputs["rgb"], image)

        if "semantic_masks" in batch and self.config.semantics_loss_mult > 0.0:
            predicted_tissue = torch.argmax(torch.nn.functional.softmax(outputs["semantics"], dim=-1), dim=-1)
            tissue_mask = predicted_tissue.clone() > 0 # True for predicted tissue
            predicted_wound = predicted_tissue.clone()
            predicted_wound[tissue_mask] = 1 # Assign wound
            predicted_wound = predicted_wound.cpu().numpy()
            predicted_tissue = predicted_tissue.cpu().numpy()

            true_labels = batch["semantic_masks"].clone()
            if len(true_labels.shape) > 2:
                true_labels_wound = (true_labels[:, :, 1:]).sum(dim=-1) > 0
            else:
                true_labels_wound = (true_labels[:, 1:]).sum(dim=-1) > 0
            true_labels_tissues = true_labels.clone().cpu().numpy()

            dice, jaccard, HD, HD95, FP, FN, precision, recall, specificity, fallout, area = self.get_semantic_metrics_remi(true_labels_wound[None].cpu().numpy(),predicted_wound[None])
            metrics_dict["DICE_wound"] = dice
            metrics_dict["JAC_wound"] = jaccard
            metrics_dict["HD"] = HD
            metrics_dict["HD95"] = HD95
            metrics_dict["FN_wound"] = FN
            metrics_dict["FP_wound"] = FP
            metrics_dict["PRECISION_wound"] = precision
            metrics_dict["RECALL_wound"] = recall
            metrics_dict["SPECIFICITY_wound"] = specificity
            metrics_dict["FALLOUT_wound"] = fallout
            metrics_dict["AREA_wound"] = area

            ## Remap the classes according to self.config.semantic_classes_train
            tissue_remap = 0 # start from first tissue coded as 0
            for tissue in range(4): # this can be at most 4
                if (self.config.semantic_classes_train>0)[tissue+1]:
                    tissue_remap += 1
                    if len(true_labels.shape) > 2:
                        current_gt = true_labels_tissues[:, :, tissue_remap] # looping 1,2,3,4
                    else:
                        current_gt = true_labels_tissues[:, tissue_remap] # looping 1,2,3,4
                    current_pred = (predicted_tissue==tissue+1).astype(np.uint8)
                    dice, jaccard, HD, HD95, FP, FN, precision, recall, specificity, fallout, area = self.get_semantic_metrics_remi(current_gt[None],current_pred[None])
                    metrics_dict[f"DICE_tissues_{tissue}"] = dice
                    metrics_dict[f"JAC_tissues_{tissue}"] = jaccard
                    metrics_dict[f"HD_tissues_{tissue}"] = HD
                    metrics_dict[f"HD95_tissues_{tissue}"] = HD95
                    metrics_dict[f"FN_tissues_{tissue}"] = FN
                    metrics_dict[f"FP_tissues_{tissue}"] = FP
                    metrics_dict[f"PRECISION_tissues_{tissue}"] = precision
                    metrics_dict[f"RECALL_tissues_{tissue}"] = recall
                    metrics_dict[f"SPECIFICITY_tissues_{tissue}"] = specificity
                    metrics_dict[f"FALLOUT_tissues_{tissue}"] = fallout
                    metrics_dict[f"AREA_tissues_{tissue}"] = area
                else:
                    continue


        return metrics_dict
    
    def warp_undistorted_image(self, image, mtx, dist):
        # mtx: camera matrix (intrinsics)
        # dist: distortion coefficients
        h, w = image.shape[:2]
        newcameramtx, roi = cv2.getOptimalNewCameraMatrix(mtx, dist, (w,h), 0)
        # undistort
        mapx, mapy = cv2.initUndistortRectifyMap(mtx, dist, None, newcameramtx, (w,h), 5)
        dst = cv2.remap(image, mapx, mapy, cv2.INTER_LINEAR)
        
        # crop the image
        x, y, w, h = roi
        dst = dst[y:y+h, x:x+w]
        cv2.imwrite('test.png', dst)


    def check_for_nan_or_inf(tensor_dict: dict):
        for key, tensor in tensor_dict.items():
            if not torch.is_tensor(tensor):
                continue
            if not torch.isfinite(tensor).all():
                print(f"Tensor '{key}' contains NaN or Inf values.")


    def get_image_metrics_and_images(
        self, outputs: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]
    ) -> Tuple[Dict[str, float], Dict[str, torch.Tensor]]:

        image = batch["image"].to(self.device)
        rgb = outputs["rgb"]
        acc = colormaps.apply_colormap(outputs["accumulation"])

        if "semantic_masks" in batch:
            if "semantics_entropy_map" in outputs:
                predicted_tissue = torch.argmax(outputs["semantics"], dim=-1)
            else:
                predicted_tissue = torch.argmax(torch.nn.functional.softmax(outputs["semantics"], dim=-1), dim=-1)
            tissue_mask = predicted_tissue.clone() > 0 # True for predicted tissue
            predicted_wound = predicted_tissue.clone()
            predicted_wound[tissue_mask] = 1 # Assign wound
            semantic_wound = predicted_wound
            semantic_tissue = outputs["semantics"]

            true_labels = batch["semantic_masks"].clone()
            true_labels_wound = ((true_labels[:, :, 1:]).sum(dim=-1) > 0).long()
            true_labels_tissues = true_labels.clone()
            ## This will result shifted with respect to the prediction because I can have a different number of classes between training/test
            remap_pred, remap_gt = [], []
            remap_pred_idx, remap_gt_idx = 0, 0
            for idx, val in enumerate(self.config.semantic_classes_train>0):
                if val == 1:
                    remap_pred.append(semantic_tissue[:, :, remap_pred_idx])
                    remap_pred_idx += 1
                else:
                    remap_pred.append(torch.zeros_like(semantic_tissue[:, :, 0]))
                if (self.config.semantic_classes_eval>0)[idx] == 1:
                    remap_gt.append(true_labels_tissues[:, :, remap_gt_idx])
                    remap_gt_idx += 1
                else:
                    remap_gt.append(torch.zeros_like(true_labels_tissues[:, :, 0]))

            true_labels_tissues = torch.argmax(torch.stack(remap_gt, dim=-1), dim=-1)
            semantic_tissue = torch.argmax(torch.stack(remap_pred, dim=-1), dim=-1)
            ## ADD one to the argmax except for background to have different colors from the wound
            true_labels_tissues[true_labels_tissues>0] += 1
            semantic_tissue[semantic_tissue>0] += 1

            wound_semantic_rgb, wound_combined_semantic = self.display_segmentations(true_labels_wound,image,rgb,semantic_wound)
            tissues_semantic_rgb, tissues_combined_semantic = self.display_segmentations(true_labels_tissues,image,rgb,semantic_tissue)

        else:
            wound_semantic_rgb = torch.zeros_like(rgb)
            tissues_semantic_rgb = torch.zeros_like(rgb)
            wound_combined_semantic = torch.zeros_like(rgb)
            tissues_combined_semantic = torch.zeros_like(rgb)

        if "semantics_entropy_map" in outputs:
            semantics_entropy_map = outputs["semantics_entropy_map"]
            ## Normalize the entropy map to [0, 1] for visualization
            entropy_min = semantics_entropy_map.min()
            entropy_max = semantics_entropy_map.max()
            normalized_entropy_map = (semantics_entropy_map - entropy_min) / (entropy_max - entropy_min)
            semantics_entropy = colormaps.apply_depth_colormap(normalized_entropy_map)
        else:
            semantics_entropy = torch.zeros_like(rgb)

        normal = outputs["normal"]
        # don't need to normalize here
        # normal = torch.nn.functional.normalize(normal, p=2, dim=-1)
        normal = (normal + 1.0) / 2.0

        combined_rgb = torch.cat([image, rgb], dim=1)
        combined_acc = torch.cat([acc], dim=1)
        if "depth" in batch:
            depth_gt = batch["depth"].to(self.device)
            depth_pred = outputs["depth"]

            # align to predicted depth and normalize
            scale, shift = compute_scale_and_shift(
                depth_pred[None, ..., 0], depth_gt[None, ...], depth_gt[None, ...] > 0.0
            )
            depth_pred = depth_pred * scale + shift

            combined_depth = torch.cat([depth_gt[..., None], depth_pred], dim=1)
            combined_depth = colormaps.apply_depth_colormap(combined_depth)
        else:
            depth = colormaps.apply_depth_colormap(
                outputs["depth"],
                accumulation=outputs["accumulation"],
            )
            combined_depth = torch.cat([depth], dim=1)

        if "normal" in batch:
            normal_gt = (batch["normal"].to(self.device) + 1.0) / 2.0
            combined_normal = torch.cat([normal_gt, normal], dim=1)
        else:
            combined_normal = torch.cat([normal], dim=1)

        images_dict = {
            "img": rgb,
            "depth": depth,
            "normal": normal,
            "wound_semantic_rgb": wound_semantic_rgb,
            "tissues_semantic_rgb": tissues_semantic_rgb,
            "wound_semantic_combined": wound_combined_semantic,
            "tissues_semantic_combined": tissues_combined_semantic,
            "semantics_entropy": semantics_entropy,
        }

        if "sensor_depth" in batch:
            sensor_depth = batch["sensor_depth"]
            depth_pred = outputs["depth"]

            combined_sensor_depth = torch.cat([sensor_depth[..., None], depth_pred], dim=1)
            combined_sensor_depth = colormaps.apply_depth_colormap(combined_sensor_depth)
            images_dict["sensor_depth"] = combined_sensor_depth

        # Switch images from [H, W, C] to [1, C, H, W] for metrics computations
        image = torch.moveaxis(image, -1, 0)[None, ...]
        rgb = torch.moveaxis(rgb, -1, 0)[None, ...]

        psnr = self.psnr(image, rgb)
        ssim = self.ssim(image, rgb)
        lpips = self.lpips(image, rgb)
        mse = np.exp(-0.1 * np.log(10.) * psnr.item())

        metrics_dict = {"psnr": float(psnr.item()), "ssim": float(ssim), "mse": float(mse)}
        metrics_dict["lpips"] = float(lpips)

        if "semantic_masks" in batch:
            threshold = 0.5

            if "semantics_entropy_map" in outputs:
                predicted_tissue = torch.argmax(outputs["semantics"], dim=-1)
            else:
                predicted_tissue = torch.argmax(torch.nn.functional.softmax(outputs["semantics"], dim=-1), dim=-1)
            tissue_mask = predicted_tissue.clone() > 0 # True for predicted tissue
            predicted_wound = predicted_tissue.clone()
            predicted_wound[tissue_mask] = 1 # Assign wound
            predicted_wound = predicted_wound.cpu().numpy()
            predicted_tissue = predicted_tissue.cpu().numpy()

            true_labels = batch["semantic_masks"].clone()
            true_labels_wound = (true_labels[:, :, 1:]).sum(dim=-1) > 0
            true_labels_tissues = true_labels.clone().cpu().numpy()

            dice, jaccard, HD, HD95, FP, FN, precision, recall, specificity, fallout, area = self.get_semantic_metrics_remi(true_labels_wound.cpu().numpy(),predicted_wound)
            metrics_dict["DICE_wound"] = dice
            metrics_dict["JAC_wound"] = jaccard
            metrics_dict["HD_wound"] = HD
            metrics_dict["HD95_wound"] = HD95
            metrics_dict["FN_wound"] = FN
            metrics_dict["FP_wound"] = FP
            metrics_dict["PRECISION_wound"] = precision
            metrics_dict["RECALL_wound"] = recall
            metrics_dict["SPECIFICITY_wound"] = specificity
            metrics_dict["FALLOUT_wound"] = fallout
            metrics_dict["AREA_wound"] = area

            ## Remap the classes according to _train and _eval
            ## ATTENTION, here is where I have mismatches on the arrays because in the eval I can not see some classes
            tissue_remap_pred = 0
            tissue_remap = 0 # start from first tissue coded as 0
            for tissue in range(4): # this can be at most 4
                if (self.config.semantic_classes_train>0)[tissue+1]:
                    tissue_remap_pred += 1
                if (self.config.semantic_classes_eval>0)[tissue+1]:
                    tissue_remap += 1
                    current_gt = true_labels_tissues[:, :, tissue_remap]
                    current_pred = (predicted_tissue==tissue_remap_pred).astype(np.uint8)
                    dice, jaccard, HD, HD95, FP, FN, precision, recall, specificity, fallout, area = self.get_semantic_metrics_remi(current_gt,current_pred)
                    metrics_dict[f"DICE_tissues_{tissue}"] = dice
                    metrics_dict[f"JAC_tissues_{tissue}"] = jaccard
                    metrics_dict[f"HD_tissues_{tissue}"] = HD
                    metrics_dict[f"HD95_tissues_{tissue}"] = HD95
                    metrics_dict[f"FN_tissues_{tissue}"] = FN
                    metrics_dict[f"FP_tissues_{tissue}"] = FP
                    metrics_dict[f"PRECISION_tissues_{tissue}"] = precision
                    metrics_dict[f"RECALL_tissues_{tissue}"] = recall
                    metrics_dict[f"SPECIFICITY_tissues_{tissue}"] = specificity
                    metrics_dict[f"FALLOUT_tissues_{tissue}"] = fallout
                    metrics_dict[f"AREA_tissues_{tissue}"] = area
                else:
                    continue


        return metrics_dict, images_dict
