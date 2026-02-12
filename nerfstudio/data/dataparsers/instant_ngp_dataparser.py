# ------------------------------------------------------------------------
# Modifications:
# Copyright (c) 2026 Commonwealth Scientific and Industrial Research
# Organisation (CSIRO) ABN 41 687 119 230. All rights reserved.
# - Added semantics data loader
# - Added semantics weighting and mapping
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

"""Data parser for instant ngp data"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple, Type

import os
import glob
import numpy as np
import torch
from rich.console import Console
from PIL import Image

from nerfstudio.cameras import camera_utils
from nerfstudio.cameras.cameras import Cameras, CameraType
from nerfstudio.data.dataparsers.base_dataparser import (
    DataParser,
    DataParserConfig,
    DataparserOutputs,
)
from nerfstudio.data.scene_box import SceneBox
from nerfstudio.utils.images import BasicImages
from nerfstudio.utils.io import load_from_json

from scipy.ndimage import distance_transform_edt

CONSOLE = Console(width=120)

def get_sampling_masks(image_idx: int, sampling_masks):
    """function to process additional foreground_masks

    Args:
        image_idx: specific image index to work with
        fg_masks: foreground_masks
    """

    # sensor depth
    sampling_masks = sampling_masks[image_idx]

    return {"sampling_masks": sampling_masks}


def get_foreground_masks(image_idx: int, fg_masks):
    """function to process additional foreground_masks

    Args:
        image_idx: specific image index to work with
        fg_masks: foreground_masks
    """

    # sensor depth
    fg_mask = fg_masks[image_idx]

    return {"fg_mask": fg_mask}


def get_sparse_sfm_points(image_idx: int, sfm_points):
    """function to process additional sparse sfm points

    Args:
        image_idx: specific image index to work with
        sfm_points: sparse sfm points
    """

    # sfm points
    sparse_sfm_points = sfm_points[image_idx]
    sparse_sfm_points = BasicImages([sparse_sfm_points])
    return {"sparse_sfm_points": sparse_sfm_points}


def get_semantics(image_idx: int, semantic_masks, sampling_masks):#, distance_maps):
    """function to process semantic information

    Args:
        image_idx: specific image index to work with
        semantics: semantics data
    """

    semantic_masks = semantic_masks[image_idx]
    sampling_masks = sampling_masks[image_idx]

    return {"semantic_masks": semantic_masks, "sampling_masks": sampling_masks}#, "distance_maps": distance_maps}


def filter_list(list_to_filter, indices):
    """Returns a copy list with only selected indices"""
    if list_to_filter:
        return [list_to_filter[i] for i in indices]
    else:
        return []

from skimage.segmentation import find_boundaries
from scipy.ndimage import map_coordinates

def multi_class_boundary_jitter(mask_multi, max_offset=3):
    # np.random.seed(42)
    mask_multi = mask_multi.copy()
    H, W, C = mask_multi.shape
    for c in range(C):
        binary_mask = mask_multi[:,:,c]
        boundary = find_boundaries(binary_mask, mode='inner')
        coords = np.argwhere(boundary)
        for y, x in coords:
            dy, dx = np.random.randint(-max_offset, max_offset + 1, size=2)
            ny, nx = np.clip([y + dy, x + dx], [0,0], [H-1, W-1])
            # Remove from original location
            mask_multi[y, x, c] = 0
            # Set at new location (do not overwrite if another class is present)
            if mask_multi[ny, nx].sum() == 0:
                mask_multi[ny, nx, c] = 1
    return mask_multi

from scipy.ndimage import binary_erosion, binary_dilation
from skimage.morphology import disk

def multi_class_random_erosion_dilation(mask_multi, max_radius=3):
    # np.random.seed(42)
    mask_multi = mask_multi.copy()
    C = mask_multi.shape[2]
    for c in range(C):
        operation = np.random.choice(['erode', 'dilate'])
        radius = np.random.randint(1, max_radius + 1)
        selem = disk(radius)
        binary_mask = mask_multi[:,:,c].astype(bool)
        if operation == 'erode':
            result = binary_erosion(binary_mask, structure=selem)
        else:
            result = binary_dilation(binary_mask, structure=selem)
        mask_multi[:,:,c] = result.astype(np.uint8)
    # Optional: Ensure only one class per pixel (resolve overlaps)
    mask_multi = mask_multi * (mask_multi.sum(axis=-1, keepdims=True) == 1)
    return mask_multi



@dataclass
class InstantNGPDataParserConfig(DataParserConfig):
    """Instant-NGP dataset parser config"""

    _target: Type = field(default_factory=lambda: InstantNGP)
    """target class to instantiate"""
    data: Path = Path("data/ours/posterv2")
    """Directory specifying location of data."""
    scale_factor: float = 1.0
    """How much to scale the camera origins by."""
    scene_scale: float = 0.33
    """How much to scale the scene."""
    include_foreground_mask: bool = False
    """whether or not to load foreground mask""" 
    include_sampling_mask: bool = False
    """whether or not to load pixel sampling mask"""        
    include_sfm_points: bool = False
    """whether or not to load sfm points"""
    include_semantics: bool = False
    """whether or not to load semantic lables"""
    

@dataclass
class InstantNGP(DataParser):
    """Instant NGP Dataset"""

    config: InstantNGPDataParserConfig

    def _generate_dataparser_outputs(self, split="train"):

        config_data = self.config.data
        meta = load_from_json(config_data / "transforms.json")
        image_filenames = []
        poses = []
        num_skipped_image_filenames = 0

        woundbed_path = glob.glob(os.path.join(config_data, '*/woundbed/*'))
        woundbed_map = {}
        for img_path in woundbed_path:
            woundbed_map[os.path.basename(img_path)[:-4]] = img_path
        tissues_path = glob.glob(os.path.join(config_data, '*/tissues/*'))
        tissues_map = {}
        for img_path in tissues_path:
            tissues_map[os.path.basename(img_path)[:-4]] = img_path

        semantic_masks = []

        for n, frame in enumerate(meta["frames"]):
            file_split = frame["file_path"].split('/')[0]

            if split == 'test':
                if file_split != 'test':
                    continue
                print('Loading test and training image:', frame["file_path"])
            else:
                if file_split == 'test':
                    print('Skipping test image:', frame["file_path"])
                    continue
            # ## Testing the other way around: Segmentation from Doctors annotations
            # ## Careful, this has the reversed distortion, so distortion for semantics and the rendering is without distortion
            # if split == 'test':
            #     if file_split != 'training':
            #         continue
            #     print('Loading ''training'' image:', frame["file_path"])
            # else:
            #     if file_split == 'training':
            #         print('Skipping ''training'' image:', frame["file_path"])
            #         continue

            fname = config_data / Path(frame["file_path"])
            if not fname:
                num_skipped_image_filenames += 1
            else:
                image_filenames.append(fname)
                poses.append(np.array(frame["transform_matrix"]))        

                frame = os.path.basename(fname)[:-4]
                if self.config.include_semantics:
                    if os.path.exists(woundbed_map[frame]) and os.path.exists(tissues_map[frame]):
                        # in woundbed_masks the classes are 0,1
                        mask = np.array(Image.open(tissues_map[frame]))
                        mask_multi = np.zeros((mask.shape[0], mask.shape[1], 6))
                        
                        # In this configuration, the classes belong to ['Background', 'Granulation', 'Necrotic', 'Slough', 'Epithelia', 'Unknown'] 0-5
                        mask_multi[:,:,0] = (mask == 0).astype(np.uint8)
                        mask_multi[:,:,1] = (mask == 1).astype(np.uint8)
                        mask_multi[:,:,2] = (mask == 2).astype(np.uint8)
                        mask_multi[:,:,3] = (mask == 3).astype(np.uint8)
                        mask_multi[:,:,4] = (mask == 4).astype(np.uint8)
                        mask_multi[:,:,5] = (mask == 5).astype(np.uint8)
                        
                        semantic_masks.append(torch.from_numpy(mask_multi).long())
                    else:
                        CONSOLE.print(f"Segmentations not found for frame {frame}.")


        if num_skipped_image_filenames >= 0:
            CONSOLE.print(f"Skipping {num_skipped_image_filenames} files in dataset split {split}.")
        assert (
            len(image_filenames) != 0
        ), """
        No image files found. 
        You should check the file_paths in the transforms.json file to make sure they are correct.
        """
        poses = np.array(poses).astype(np.float32)
        poses[:, :3, 3] *= self.config.scene_scale        

        camera_to_world = torch.from_numpy(poses[:, :3])  # camera to world transform

        distortion_params = camera_utils.get_distortion_params(
            k1=float(meta["k1"]), k2=float(meta["k2"]), p1=float(meta["p1"]), p2=float(meta["p2"])
        )
        # Load intrinsics file for the distortion parameters
        if split == 'test':
            mr_intrinsics = load_from_json(Path(os.path.join(config_data, 'mr_intrinsics.json')))
            if mr_intrinsics['type'] == 'radial3':
                distortion_params = camera_utils.get_distortion_params(
                    k1=float(mr_intrinsics['distortionParams'][0]), k2=float(mr_intrinsics['distortionParams'][1]), k3=float(mr_intrinsics['distortionParams'][2])
                )
            else:
                CONSOLE.print("Distortion type not available")
        # ## Testing the other way around: Segmentation from Doctors annotations
        # ## Careful, this has the reversed distortion, so distortion for semantics and the rendering is without distortion
        # ## Load intrinsics file for the distortion parameters
        # # required when loading the GT annotations as they are on the original distorted images (before Meshroom)
        # if split == 'training':
        #     mr_intrinsics = load_from_json(Path(os.path.join(config_data, 'mr_intrinsics.json')))
        #     if mr_intrinsics['type'] == 'radial3':
        #         distortion_params = camera_utils.get_distortion_params(
        #             k1=float(mr_intrinsics['distortionParams'][0]), k2=float(mr_intrinsics['distortionParams'][1]), k3=float(mr_intrinsics['distortionParams'][2])
        #         )
        #     else:
        #         CONSOLE.print("Distortion type not available")

        # in x,y,z order
        # assumes that the scene is centered at the origin
        #### Sphere Collider :
        ## radius: radius of sphere
        ## soft_intersection: default False, we clamp the value if not intersection found
        ## if set to True, the distance between near and far is always  2*radius
        ## the collider radius should be ~1.1 for safety
        aabb_scale = meta["aabb_scale"]
        scene_box = SceneBox(
            aabb=torch.tensor(
                [[-aabb_scale, -aabb_scale, -aabb_scale], [aabb_scale, aabb_scale, aabb_scale]], dtype=torch.float32
            )
        )

        fl_x, fl_y = InstantNGP.get_focal_lengths(meta)        

        # Are distortion params used by the ray generator? I need a way to store them without using them during training
        cameras = Cameras(
            fx=float(fl_x),
            fy=float(fl_y),
            cx=float(meta["cx"]),
            cy=float(meta["cy"]),
            distortion_params=distortion_params,
            height=int(meta["h"]),
            width=int(meta["w"]),
            camera_to_worlds=camera_to_world,
            camera_type=CameraType.PERSPECTIVE,
        )

        additional_inputs_dict = {}

        ## Extract and remap the available classes
        self.semantic_classes = torch.zeros(6) # maximum known number of classes
        for weigths in semantic_masks:
            self.semantic_classes += weigths.sum(dim=(0, 1))

        self.classes_weight = self.semantic_classes[self.semantic_classes>0] # this also stores the weights
        print("number of tissues: ", (self.semantic_classes>0).sum().item())  # number of semantic classes
        tissues = np.array(["Background", "Granulation", "Necrotic", "Slough", "Epithelial", "Unknown"])
        print("tissues found: ", tissues[np.array(self.semantic_classes>0)])

        ## Remap the semantic vector, just slice
        semantic_masks_remap = []
        for mask in semantic_masks:
            semantic_masks_remap.append(mask[:,:,self.semantic_classes>0])


        ### CLASS WEIGHTS
        self.classes_weight[0] = 0.1 # clip for the background
        ## Distribute across the other 
        self.classes_weight[1:] = 0.1 + 0.9 * (self.classes_weight[1:] / self.classes_weight[1:].sum())

        print(self.classes_weight)

        ## Include sampling masks based on dataset semantic classes frequencies
        self.config.include_sampling_mask = True
        sampling_masks = []
        if self.config.include_sampling_mask:
            for mask in semantic_masks_remap:
                # By contruction this can assume only one label
                max_values,_ = torch.max(mask * self.classes_weight, dim=-1)
                sampling_masks.append(max_values)
        else:
            for mask in semantic_masks_remap:
                sampling_masks.append(torch.ones(mask.shape[0], mask.shape[1]))

        # ## Cannot remap if its test set?
        # if split == "test":
        #     semantic_masks_remap = semantic_masks
        
        if self.config.include_semantics:
            additional_inputs_dict = {
                "semantics": {
                    "func": get_semantics,
                    "kwargs": {
                        "semantic_masks": semantic_masks_remap,
                        "sampling_masks": sampling_masks
                        },
                }
            }

        # TODO(ethan): add alpha background color
        dataparser_outputs = DataparserOutputs(
            image_filenames=image_filenames,
            cameras=cameras,
            scene_box=scene_box,
            additional_inputs=additional_inputs_dict,
            semantic_classes=self.semantic_classes,
            classes_weight=self.classes_weight
        )

        return dataparser_outputs

    @classmethod
    def get_focal_lengths(cls, meta: Dict) -> Tuple[float, float]:
        """Reads or computes the focal length from transforms dict.
        Args:
            meta: metadata from transforms.json file.
        Returns:
            Focal lengths in the x and y directions. Error is raised if these cannot be calculated.
        """
        fl_x, fl_y = 0, 0

        def fov_to_focal_length(rad, res):
            return 0.5 * res / np.tan(0.5 * rad)

        if "fl_x" in meta:
            fl_x = meta["fl_x"]
        elif "x_fov" in meta:
            fl_x = fov_to_focal_length(np.deg2rad(meta["x_fov"]), meta["w"])
        elif "camera_angle_x" in meta:
            fl_x = fov_to_focal_length(meta["camera_angle_x"], meta["w"])

        if "fl_y" in meta:
            fl_y = meta["fl_y"]
        elif "y_fov" in meta:
            fl_y = fov_to_focal_length(np.deg2rad(meta["y_fov"]), meta["h"])
        elif "camera_angle_y" in meta:
            fl_y = fov_to_focal_length(meta["camera_angle_y"], meta["h"])

        if fl_x == 0 or fl_y == 0:
            raise AttributeError("Focal length cannot be calculated from transforms.json (missing fields).")

        return (fl_x, fl_y)
