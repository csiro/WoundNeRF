# ------------------------------------------------------------------------
# Modifications:
# Copyright (c) 2026 Commonwealth Scientific and Industrial Research
# Organisation (CSIRO) ABN 41 687 119 230. All rights reserved.
# - Added staged training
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
Code to train model.
"""
from __future__ import annotations

import dataclasses
import functools
import os
import time
from typing import Dict, List, Tuple

import torch
from rich.console import Console
from torch.cuda.amp.grad_scaler import GradScaler
from typing_extensions import Literal

from nerfstudio.configs import base_config as cfg
from nerfstudio.engine.callbacks import (
    TrainingCallback,
    TrainingCallbackAttributes,
    TrainingCallbackLocation,
)
from nerfstudio.engine.optimizers import Optimizers, setup_optimizers
from nerfstudio.pipelines.base_pipeline import VanillaPipeline
from nerfstudio.utils import profiler, writer
from nerfstudio.utils.decorators import (
    check_eval_enabled,
    check_main_thread,
    check_viewer_enabled,
)
from nerfstudio.utils.misc import step_check
from nerfstudio.utils.writer import EventName, TimeWriter
from nerfstudio.viewer.server import viewer_utils

from tqdm import tqdm
import numpy as np
from PIL import Image

CONSOLE = Console(width=120)


class Trainer:
    """Trainer class

    Args:
        config: The configuration object.
        local_rank: Local rank of the process.
        world_size: World size of the process.

    Attributes:
        config: The configuration object.
        local_rank: Local rank of the process.
        world_size: World size of the process.
        device: The device to run the training on.
        pipeline: The pipeline object.
        optimizers: The optimizers object.
        callbacks: The callbacks object.
    """

    pipeline: VanillaPipeline
    optimizers: Optimizers
    callbacks: List[TrainingCallback]

    def __init__(self, config: cfg.Config, local_rank: int = 0, world_size: int = 1):
        self.config = config
        self.local_rank = local_rank
        self.world_size = world_size
        self.device = "cpu" if world_size == 0 else f"cuda:{local_rank}"
        self.mixed_precision = self.config.trainer.mixed_precision
        if self.device == "cpu":
            self.mixed_precision = False
            CONSOLE.print("Mixed precision is disabled for CPU training.")
        self._start_step = 0
        # optimizers
        self.grad_scaler = GradScaler(enabled=self.mixed_precision)

        self.base_dir = config.get_base_dir()
        # directory to save checkpoints
        self.checkpoint_dir = config.get_checkpoint_dir()
        CONSOLE.log(f"Saving checkpoints to: {self.checkpoint_dir}")
        # set up viewer if enabled
        viewer_log_path = self.base_dir / config.viewer.relative_log_filename
        self.viewer_state, banner_messages = None, None
        if self.config.is_viewer_enabled() and local_rank == 0:
            self.viewer_state, banner_messages = viewer_utils.setup_viewer(config.viewer, log_filename=viewer_log_path)
        self._check_viewer_warnings()
        # set up writers/profilers if enabled
        writer_log_path = self.base_dir / config.logging.relative_log_dir
        writer.setup_event_writer(config, log_dir=writer_log_path)
        # Slow down printing
        self.config.logging.steps_per_log = 1000
        writer.setup_local_writer(
            config.logging, max_iter=config.trainer.max_num_iterations, banner_messages=banner_messages
        )
        writer.put_config(name="config", config_dict=dataclasses.asdict(config), step=0)
        profiler.setup_profiler(config.logging)

        self.step2_activated = False
        self.step3_activated = False
        self.step3_warmup = False

    def freeze_geometry(self):
        # Freeze network
        for p in self.pipeline.model.field.encoding.parameters(): 
            p.requires_grad = False
            p.grad = None
        
        for l in range(0, self.pipeline.model.field.num_layers - 1):
            for p in getattr(self.pipeline.model.field, "glin" + str(l)).parameters():
                p.requires_grad = False
                p.grad = None
        
        for l in range(0, self.pipeline.model.field.num_layers_color - 1):
            for p in getattr(self.pipeline.model.field, "clin" + str(l)).parameters():
                p.requires_grad = False
                p.grad = None

        for p in self.pipeline.model.proposal_networks.parameters(): 
            p.requires_grad = False
            p.grad = None
        
        for p in self.pipeline.model.field.laplace_density.parameters():
            p.requires_grad = False
            p.grad = None
            
        for p in self.pipeline.model.field.deviation_network.parameters():
            p.requires_grad = False
            p.grad = None

        self.config.pipeline.model.rgb_loss_mult = 0
        self.config.pipeline.model.eikonal_loss_mult = 0
        self.config.pipeline.model.interlevel_loss_mult = 0
        # Finish freezing

    def freeze_semantics(self):
        for l in range(0, self.pipeline.model.field.num_layers_semantic - 1):
            for p in getattr(self.pipeline.model.field, "slin" + str(l)).parameters():
                p.requires_grad = False
                p.grad = None
        self.pipeline.model.field.use_semantics = False
        self.config.pipeline.model.semantics_loss_mult = 0
        
    def activate_semantics(self):
        for l in range(0, self.pipeline.model.field.num_layers_semantic - 1):
            for p in getattr(self.pipeline.model.field, "slin" + str(l)).parameters():
                p.requires_grad = True
        self.pipeline.model.field.use_semantics = True
        self.config.pipeline.model.semantics_loss_mult = 0.01 #obv default

    def step3(self, step: int):
        if self.step3_warmup == True: 
            if step >= 500:
                for p in self.pipeline.model.field.encoding.parameters(): 
                    p.requires_grad = True
                
                for l in range(0, self.pipeline.model.field.num_layers - 1):
                    for p in getattr(self.pipeline.model.field, "glin" + str(l)).parameters():
                        p.requires_grad = True
                
                for l in range(0, self.pipeline.model.field.num_layers_color - 1):
                    for p in getattr(self.pipeline.model.field, "clin" + str(l)).parameters():
                        p.requires_grad = True

                for p in self.pipeline.model.field.laplace_density.parameters():
                    p.requires_grad = True
                    
                for p in self.pipeline.model.field.deviation_network.parameters():
                    p.requires_grad = True

                # loss multiplier /10
                self.config.pipeline.model.rgb_loss_mult = 1.0
                self.config.pipeline.model.eikonal_loss_mult = 0.02
                self.config.pipeline.model.semantics_loss_mult = 0.001
            else:
                CONSOLE.log(f"Waiting warm-up of Step 3 in {500 - step}")
        else:
            for p in self.pipeline.model.proposal_networks.parameters(): 
                p.requires_grad = True
            self.config.pipeline.model.interlevel_loss_mult = 0.1
            self.step3_warmup = True


    def setup(self, test_mode: Literal["test", "val", "inference"] = "val"):
        """Setup the Trainer by calling other setup functions.

        Args:
            test_mode:
                'val': loads train/val datasets into memory
                'test': loads train/test datset into memory
                'inference': does not load any dataset into memory
        """
        self.pipeline = self.config.pipeline.setup(
            device=self.device, test_mode=test_mode, world_size=self.world_size, local_rank=self.local_rank
        )

        self.optimizers = setup_optimizers(self.config, self.pipeline.get_param_groups())

        ## Attention, here I may want to load the previus time steps
        self._load_checkpoint()

        CONSOLE.log(f"Starting Step 1")
        self.freeze_semantics()

        self.callbacks = self.pipeline.get_training_callbacks(
            TrainingCallbackAttributes(
                optimizers=self.optimizers,  # type: ignore
                grad_scaler=self.grad_scaler,  # type: ignore
                pipeline=self.pipeline,  # type: ignore
                config=self.config.trainer,  # type: ignore
            )
        )

    def train(self) -> None:
        """Train the model."""
        assert self.pipeline.datamanager.train_dataset is not None, "Missing DatsetInputs"

        self._init_viewer_state()
        with TimeWriter(writer, EventName.TOTAL_TRAIN_TIME):
            num_iterations = self.config.trainer.max_num_iterations
            ## Attention, here I may want to load the previus steps
            step = 0
            for step in range(self._start_step, self._start_step + num_iterations + 1):
                with TimeWriter(writer, EventName.ITER_TRAIN_TIME, step=step) as train_t:

                    self.pipeline.train()

                    # Step2 freezing geometry
                    if abs(self._start_step - step) > num_iterations/2 and self.step2_activated == False: #15000:
                    ## ATTENTION: At the moment, I load from step 1 and I want to disregard the iteration computation, so I train for only 5k steps
                    # if self.step2_activated == False: #15000:
                        CONSOLE.log(f"Starting Step 2 at the set {abs(self._start_step - step)} iterations")
                        self.freeze_geometry()
                        self.activate_semantics()
                        self.step2_activated = True

                    # Step3
                    if abs(self._start_step - step) > int(num_iterations*2/3) and self.step3_activated == False: #20000:
                        self.step3(abs(self._start_step - step) - int(num_iterations*2/3))
                        # Set a fast warmup for the proposal network to catch up
                        if abs(self._start_step - step) - int(num_iterations*2/3) >= 500:
                            CONSOLE.log(f"Starting Step 3 at the set {abs(self._start_step - step)} iterations")
                            self.step3_activated = True

                    # training callbacks before the training iteration
                    for callback in self.callbacks:
                        callback.run_callback_at_location(
                            step, location=TrainingCallbackLocation.BEFORE_TRAIN_ITERATION
                        )

                    # time the forward pass
                    loss, loss_dict, metrics_dict = self.train_iteration(step)

                    # training callbacks after the training iteration
                    for callback in self.callbacks:
                        callback.run_callback_at_location(step, location=TrainingCallbackLocation.AFTER_TRAIN_ITERATION)


                # a batch of train rays
                if step_check(step, self.config.logging.steps_per_log, run_at_zero=True):
                    loss_dict['total_loss'] = loss
                    writer.put_dict(name="Train Losses", scalar_dict=loss_dict, step=step)
                    writer.put_dict(name="Train Metrics", scalar_dict=metrics_dict, step=step)


                if step_check(step, self.config.trainer.steps_per_save):
                    self.save_checkpoint(step)
                
                # testing, move later
                self.eval_iteration(step)

                writer.write_out_storage()
            # save checkpoint at the end of training
            self.save_checkpoint(step)

            CONSOLE.rule()
            CONSOLE.print("[bold green]:tada: :tada: :tada: Training Finished :tada: :tada: :tada:", justify="center")
            if not self.config.viewer.quit_on_train_completion:
                CONSOLE.print("Use ctrl+c to quit", justify="center")
                self._always_render(step)

    @check_main_thread
    def _always_render(self, step):
        if self.config.is_viewer_enabled():
            while True:
                self.viewer_state.vis["renderingState/isTraining"].write(False)
                self._update_viewer_state(step)

    @check_main_thread
    def _check_viewer_warnings(self) -> None:
        """Helper to print out any warnings regarding the way the viewer/loggers are enabled"""
        if self.config.is_viewer_enabled():
            string = (
                "[NOTE] Not running eval iterations since only viewer is enabled."
                " Use [yellow]--vis wandb[/yellow] or [yellow]--vis tensorboard[/yellow] to run with eval instead."
            )
            CONSOLE.print(f"{string}")

    @check_viewer_enabled
    def _init_viewer_state(self) -> None:
        """Initializes viewer scene with given train dataset"""
        assert self.viewer_state and self.pipeline.datamanager.train_dataset
        self.viewer_state.init_scene(
            dataset=self.pipeline.datamanager.train_dataset,
            start_train=self.config.viewer.start_train,
        )
        if not self.config.viewer.start_train:
            self._always_render(self._start_step)

    @check_viewer_enabled
    def _update_viewer_state(self, step: int):
        """Updates the viewer state by rendering out scene with current pipeline
        Returns the time taken to render scene.

        Args:
            step: current train step
        """
        assert self.viewer_state is not None
        with TimeWriter(writer, EventName.ITER_VIS_TIME, step=step) as _:
            num_rays_per_batch = self.config.pipeline.datamanager.train_num_rays_per_batch
            try:
                self.viewer_state.update_scene(self, step, self.pipeline.model, num_rays_per_batch)
            except RuntimeError:
                time.sleep(0.03)  # sleep to allow buffer to reset
                assert self.viewer_state.vis is not None
                self.viewer_state.vis["renderingState/log_errors"].write(
                    "Error: GPU out of memory. Reduce resolution to prevent viewer from crashing."
                )

    @check_viewer_enabled
    def _update_viewer_rays_per_sec(self, train_t: TimeWriter, vis_t: TimeWriter, step: int):
        """Performs update on rays/sec calclation for training

        Args:
            train_t: timer object carrying time to execute total training iteration
            vis_t: timer object carrying time to execute visualization step
            step: current step
        """
        train_num_rays_per_batch = self.config.pipeline.datamanager.train_num_rays_per_batch
        writer.put_time(
            name=EventName.TRAIN_RAYS_PER_SEC,
            duration=train_num_rays_per_batch / (train_t.duration - vis_t.duration),
            step=step,
            avg_over_steps=True,
        )

    def _load_checkpoint(self) -> None:
        """Helper function to load pipeline and optimizer from prespecified checkpoint"""
        load_dir = self.config.trainer.load_dir
        if load_dir is not None:
            load_step = self.config.trainer.load_step
            if load_step is None:
                print("Loading latest checkpoint from load_dir")
                # NOTE: this is specific to the checkpoint name format
                load_step = sorted(int(x[x.find("-") + 1 : x.find(".")]) for x in os.listdir(load_dir))[-1]
            load_path = load_dir / f"step-{load_step:09d}.ckpt"
            assert load_path.exists(), f"Checkpoint {load_path} does not exist"
            loaded_state = torch.load(load_path, map_location="cpu")
            self._start_step = loaded_state["step"] + 1
            # load the checkpoints for pipeline, optimizers, and gradient scalar
            # self.pipeline.load_pipeline(loaded_state["pipeline"])

            # Load the checkpoint state dict separately.
            checkpoint_state_dict = loaded_state["pipeline"]

            model_state_dict = self.pipeline.state_dict()

            # Filter state dict to keep only weights matching the model shape.
            filtered_state_dict = {}
            for k, v in checkpoint_state_dict.items():
                if k in model_state_dict and v.size() == model_state_dict[k].size():
                    filtered_state_dict[k] = v
                else:
                    print(f"Skipping loading {k} due to size mismatch: checkpoint {v.size()}, model {model_state_dict[k].size()}")

            # Load the filtered state dict with strict=False to ignore missing keys.
            self.pipeline.load_state_dict(filtered_state_dict, strict=False)

            self.optimizers.load_optimizers(loaded_state["optimizers"])
            if "schedulers" in loaded_state and self.config.trainer.load_scheduler:
                self.optimizers.load_schedulers(loaded_state["schedulers"])
            self.grad_scaler.load_state_dict(loaded_state["scalers"])
            CONSOLE.print(f"done loading checkpoint from {load_path}")
        else:
            CONSOLE.print("No checkpoints to load, training from scratch")

    @check_main_thread
    def save_checkpoint(self, step: int) -> None:
        """Save the model and optimizers

        Args:
            step: number of steps in training for given checkpoint
        """
        # possibly make the checkpoint directory
        if not self.checkpoint_dir.exists():
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        # save the checkpoint
        ckpt_path = self.checkpoint_dir / f"step-{step:09d}.ckpt"
        torch.save(
            {
                "step": step,
                "pipeline": self.pipeline.module.state_dict()  # type: ignore
                if hasattr(self.pipeline, "module")
                else self.pipeline.state_dict(),
                "optimizers": {k: v.state_dict() for (k, v) in self.optimizers.optimizers.items()},
                "schedulers": {k: v.state_dict() for (k, v) in self.optimizers.schedulers.items()},
                "scalers": self.grad_scaler.state_dict(),
            },
            ckpt_path,
        )
        # possibly delete old checkpoints
        if self.config.trainer.save_only_latest_checkpoint:
            # delete everything else in the checkpoint folder
            for f in self.checkpoint_dir.glob("*"):
                if f != ckpt_path:
                    f.unlink()

    @profiler.time_function
    def train_iteration(self, step: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """Run one iteration with a batch of inputs. Returns dictionary of model losses.

        Args:
            step: Current training step.
        """
        self.optimizers.zero_grad_all()
        cpu_or_cuda_str = self.device.split(":")[0]
        for _ in range(self.config.trainer.accumulate_grad_steps):
            with torch.autocast(device_type=cpu_or_cuda_str, enabled=self.mixed_precision):
                _, loss_dict, metrics_dict = self.pipeline.get_train_loss_dict(step=step)
                loss = functools.reduce(torch.add, loss_dict.values())
            self.grad_scaler.scale(loss).backward()  # type: ignore
        self.optimizers.optimizer_scaler_step_all(self.grad_scaler)
        self.grad_scaler.update()
        self.optimizers.scheduler_step_all(step)

        # only return the last accumulate_grad_step's loss and metric for logging
        # Merging loss and metrics dict into a single output.
        return loss, loss_dict, metrics_dict

    @check_eval_enabled
    @profiler.time_function
    def eval_iteration(self, step):
        """Run one iteration with different batch/image/all image evaluations depending on step size.

        Args:
            step: Current training step.
        """

        # one eval image
        if step_check(step, self.config.trainer.steps_per_eval_image, run_at_zero=self.config.trainer.sanity_check):
            eval_loss_dict, metrics_dict, images_dict, image_filenames = self.pipeline.get_eval_image_metrics_and_images(step=step)

            writer.put_dict(name="Eval Losses", scalar_dict=eval_loss_dict, step=step)
            writer.put_dict(name="Eval Metrics", scalar_dict=metrics_dict, step=step)
            group = "Renderings"

            for i, item in enumerate(images_dict):
                for image_name, image in item.items():
                    writer.put_image(name=group + "/" + image_name+str(i+1), image=image, step=step)

        # all eval images
        if step_check(step, self.config.trainer.steps_per_eval_all_images):
            metrics_dict, images_dict, image_filenames = self.pipeline.get_average_eval_image_metrics(step=step)
            writer.put_dict(name="Eval Images Metrics Dict (all images)", scalar_dict=metrics_dict, step=step)
            assert len(images_dict)==len(image_filenames)
            output_dir = os.path.join(self.config.output_dir, self.config.experiment_name, "renderings_step_"+str(step))
            os.makedirs(output_dir, exist_ok=True)
            CONSOLE.print("Saving renderings...")
            for idx, image_filename in enumerate(tqdm(image_filenames)):
                image_filename = str(image_filename).split("/")[-1].split(".")[0]
                for img_name, img in images_dict[idx].items():
                    if img_name == "img" or img_name == "wound_semantic_rgb" or img_name == "tissues_semantic_rgb":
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
