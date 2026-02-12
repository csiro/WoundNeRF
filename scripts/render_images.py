#!/usr/bin/env python
# ------------------------------------------------------------------------
# Copyright (c) 2026 Commonwealth Scientific and Industrial Research
# Organisation (CSIRO) ABN 41 687 119 230. All rights reserved.
# ------------------------------------------------------------------------
"""
render.py
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional
from tqdm import tqdm
import pandas as pd
import cv2
import os
import time

import mediapy as media
import numpy as np
import torch
import tyro
from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    TaskProgressColumn,
    TextColumn,
    TimeRemainingColumn,
)
from typing_extensions import Literal, assert_never

from nerfstudio.cameras.camera_paths import get_path_from_json, get_spiral_path
from nerfstudio.cameras.cameras import Cameras
from nerfstudio.configs.base_config import Config  # pylint: disable=unused-import
from nerfstudio.pipelines.base_pipeline import Pipeline
from nerfstudio.utils import install_checks
from nerfstudio.utils.eval_utils import eval_setup
from nerfstudio.utils.rich_utils import ItersPerSecColumn

from PIL import Image

CONSOLE = Console(width=120)


@dataclass
class RenderImages:
    """Load a checkpoint, render images from test set."""

    # Path to config YAML file.
    load_config: Path
    # Name of the renderer outputs to use. rgb, depth, etc. concatenates them along y axis
    rendered_output_names: List[str] = field(default_factory=lambda: ["rgb"])

    output_path: Path = Path("renderings")
    # How to save output data.
    output_format: Literal["images", "video"] = "images"
    # Specifies number of rays per chunk during eval.
    eval_num_rays_per_chunk: Optional[int] = None
    # Call ropout or not
    mc_dropout: bool = False

    def main(self) -> None:
        """Main function."""
        
        output_dir = os.path.join(self.output_path, "test_renderings")
        os.makedirs(output_dir, exist_ok=True)
        
        # this should load the test set
        config, pipeline, _ = eval_setup(
            self.load_config, test_mode="test",
        )

        CONSOLE.print("Rendering test set...")

        if self.mc_dropout:
            print("Dropout with 50 iterations")
            iters = 50
            metrics_dict, images_dict, image_filenames = pipeline.get_average_eval_image_metrics_mc_dropout(iters)
        else:
            metrics_dict, images_dict, image_filenames = pipeline.get_average_eval_image_metrics()

        torch.no_grad()
        
        assert len(images_dict)==len(image_filenames)
        CONSOLE.print(f"Saving renderings to {output_dir}")
        for idx, image_filename in enumerate(tqdm(image_filenames)):
            image_filename = str(image_filename).split("/")[-1].split(".")[0]
            for img_name, img in images_dict[idx].items():
                if img_name == "depth" or img_name == "normal" or img_name == "img" or img_name == "wound_semantic_combined" or img_name == "tissues_semantic_combined" or img_name == "wound_semantic_rgb" or img_name == "tissues_semantic_rgb" or img_name == "semantics_entropy":
                    image_cpu = img.cpu().numpy()
                    image_norm = image_cpu * 255
                    image = Image.fromarray(np.asarray(image_norm).astype(np.uint8))
                    image_name = str(image_filename)+"_"+img_name+".png"

                    out_path = os.path.join(output_dir, image_name)
                    try:
                        image.save(out_path)

                    except RuntimeError:
                        time.sleep(0.03)
                        CONSOLE.rule("Error: PIL couldn't save the image.", style="red")
        
        df = pd.DataFrame(metrics_dict, index=[0]).round(4)
        
        df.to_csv(os.path.join(output_dir,"metrics.csv"), index=False)


def entrypoint():
    """Entrypoint for use with pyproject scripts."""
    tyro.extras.set_accent_color("bright_yellow")
    tyro.cli(RenderImages).main()


if __name__ == "__main__":
    entrypoint()

# For sphinx docs
get_parser_fn = lambda: tyro.extras.get_parser(RenderImages)  # noqa
