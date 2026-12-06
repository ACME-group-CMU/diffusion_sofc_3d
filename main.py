import os
import sys
import signal
import argparse
import subprocess
import typing
import warnings
from omegaconf import OmegaConf

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from pytorch_lightning import LightningDataModule, Trainer, seed_everything
from pytorch_lightning.callbacks.progress import TQDMProgressBar
from pytorch_lightning.callbacks import Callback, ModelCheckpoint
from pytorch_lightning.plugins.environments import SLURMEnvironment
from pytorch_lightning.utilities import rank_zero_only

from diffusion import Diffusion
from data import BuildDataset
from monitoring import setup_logging, finish_wandb

warnings.filterwarnings("ignore")
torch.set_float32_matmul_precision("medium")


def main(config, use_wandb=True, config_path=None):
    """Main function to set up and start the training process."""
    if (config.training.n_gpu * config.training.n_nodes > 1) and config.training.divide_batch:
        config.training.batch_size = config.training.batch_size // (
            config.training.n_gpu * config.training.n_nodes
        )

    seed_everything(config.training.random_state, workers=True)
    image_size = [config.data.img_size] * 3

    dm = MicroData(
        data_path=config.data.path,
        characteristics=config.data.characteristics,
        apply_sym=config.data.apply_sym,
        batch_size=config.training.batch_size,
        num_workers=config.training.n_cpu,
        weighting=config.model.get("weighted_sampling", False),
        volume_file=config.data.get("volume_file", None),
        img_size=config.data.img_size,
        train_csv=config.data.get("train_csv", None),
        val_csv=config.data.get("val_csv", None),
    )

    model = Diffusion(
        config.model.channels,
        *image_size,
        config.model.base_dim,
        config.training.lr,
        config.model.sample_interval,
        config.model.diff_timesteps,
        config.model.inf_timesteps,
        config.model.sample_size,
        config.training.scheduler_gamma,
        config.training.scheduler_style,
        config.training.scheduler_freq,
        config.model.n_blocks,
        config.model.ch_mul,
        config.model.is_attn,
        config.model.beta_start,
        config.model.beta_end,
        config.model.var_schedule,
        config.model.timestep_weighting,
        config.model.dropout,
        config.model.cond_dim,
        config.model.cross_attn,
        config.model.train_base_model,
        config.training.conditional_validation_frequency,
        config.training.use_ema,
        config.training.ema_decay,
        config.training.validate_with_ema,
        config.model.condition_fn,
        condition_emb_type=config.model.get("condition_emb_type", "linear"),
        condition_injection=config.model.get("condition_injection", "adagn"),
        use_loss_weighting=config.model.get("use_loss_weighting", False),
        cfg_dropout_prob=config.model.get("cfg_dropout_prob", 0.15),
        cond_input_scale=config.model.get("cond_input_scale", 1000.0),
        per_cond_mask=config.model.get("per_cond_mask", False),
        per_cond_drop_prob=config.model.get("per_cond_drop_prob", 0.0),
        sr_channels=config.model.get("sr_channels", 0),
        sr_cross_attn=config.model.get("sr_cross_attn", False),
        cross_attn_res=config.model.get("cross_attn_res", None),
        grad_checkpoint_stages=config.model.get("grad_checkpoint_stages", None),
        attn_head_dim=config.model.get("attn_head_dim", 32),
    )

    if config.logging.uncond_path is not None and config.logging.ckpt is None:
        model.load_unconditional_weights(config.logging.uncond_path)

    # Compile only the UNet so Lightning hooks and logging don't cause graph breaks
    model.unet = torch.compile(model.unet)

    if (config.training.n_gpu * config.training.n_nodes) > 1:
        strategy = "ddp_find_unused_parameters_true"
    else:
        strategy = "auto"

    best_callback = ModelCheckpoint(
        save_top_k=1,
        monitor="loss",
        mode="min",
        filename="best_loss-{epoch:03d}-{loss:.6f}",
    )

    best_val_callback = ModelCheckpoint(
        save_top_k=1,
        monitor="val_loss",
        mode="min",
        filename="best_val_loss-{epoch:03d}-{val_loss:.6f}",
    )

    checkpoint_callback_1 = ModelCheckpoint(
        save_top_k=-1,
        monitor="epoch",
        mode="max",
        every_n_epochs=50,
        filename="loss-{epoch:03d}-{loss:.6f}",
    )

    checkpoint_callback_2 = ModelCheckpoint(
        save_top_k=-1,
        monitor="step",
        mode="max",
        every_n_train_steps=config.training.n_steps // config.training.n_batch_ckpts,
        filename="loss-{epoch:03d}-{step:03d}-{loss:.6f}",
    )

    # Frequently refreshed last.ckpt, used to resume after preemption / time limit.
    resume_callback = ModelCheckpoint(
        save_top_k=0,
        save_last=True,
        every_n_train_steps=config.training.get("resume_every_n_steps", 1000),
    )

    tqdm_callback = TQDMProgressBar(refresh_rate=64)

    # TensorBoard (always, loggers[0]) + optional W&B, and the monitoring callbacks.
    # Fixed run folder so a requeued job (same SLURM_JOB_ID) writes to the same place.
    loggers, monitor_callbacks = setup_logging(config, use_wandb=use_wandb, config_path=config_path)
    logger = loggers[0]
    ckpt_path = resolve_resume_ckpt(logger.log_dir, config.logging.ckpt)

    # Our PreemptionHandler replaces Lightning's SLURM auto-requeue.
    plugins = [SLURMEnvironment(auto_requeue=False)] if SLURMEnvironment.detect() else None

    trainer = Trainer(
        logger=loggers,
        default_root_dir=config.logging.dir,
        accelerator="auto",
        devices=config.training.n_gpu,
        num_nodes=config.training.n_nodes,
        max_epochs=config.training.n_epochs,
        max_steps=config.training.n_steps,
        limit_train_batches=(
            config.training.samples_per_epoch
            // (config.training.batch_size * config.training.grad_accumulate)
            if config.training.get("samples_per_epoch") else 1.0
        ),
        strategy=strategy,
        deterministic=config.training.get("deterministic", False),
        callbacks=[
            tqdm_callback,
            checkpoint_callback_1,
            checkpoint_callback_2,
            best_callback,
            best_val_callback,
            resume_callback,
            PreemptionHandler(os.path.join(logger.log_dir, "checkpoints", "last.ckpt")),
            *monitor_callbacks,
        ],
        plugins=plugins,
        precision=config.training.precision,
        gradient_clip_val=config.training.clip_val,
        accumulate_grad_batches=config.training.grad_accumulate,
    )

    save_config(config, logger.log_dir)
    trainer.fit(model, dm, ckpt_path=ckpt_path)


def resolve_resume_ckpt(log_dir: str, fallback: typing.Optional[str]) -> typing.Optional[str]:
    """Resume from this run's last.ckpt if it exists, else use the configured checkpoint."""
    last = os.path.join(log_dir, "checkpoints", "last.ckpt")
    if os.path.isfile(last):
        print(f"Resuming from {last}")
        return last
    return fallback


class PreemptionHandler(Callback):
    """Save last.ckpt and exit on SIGTERM (preemption) or SIGUSR1 (time limit; also requeues).

    Signals only set a flag; the checkpoint is written at the next training-batch boundary so
    the saved state is consistent. Requeue after SIGTERM is left to Slurm (preempt mode REQUEUE
    with --requeue), so a manual scancel is not undone.
    """

    def __init__(self, ckpt_path: str):
        self.ckpt_path = ckpt_path
        self.received: typing.Optional[int] = None

    def _handler(self, signum, frame):
        if self.received is None:
            self.received = signum
            print(f"Received signal {signum}; will checkpoint at the next step.", flush=True)

    def on_train_start(self, trainer, pl_module):
        # Installed here, after Lightning registers its own handlers, so ours take effect.
        signal.signal(signal.SIGTERM, self._handler)
        signal.signal(signal.SIGUSR1, self._handler)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if self.received is None:
            return
        trainer.save_checkpoint(self.ckpt_path)
        if trainer.is_global_zero:
            print(f"Saved {self.ckpt_path} at step {trainer.global_step}.", flush=True)
            job_id = os.environ.get("SLURM_JOB_ID")
            if self.received == signal.SIGUSR1 and job_id:
                try:
                    result = subprocess.run(["scontrol", "requeue", job_id])
                    print(f"scontrol requeue {job_id} -> exit code {result.returncode}", flush=True)
                except OSError as e:
                    print(f"Requeue failed ({e}); resubmit manually to resume.", flush=True)
        trainer.strategy.barrier()
        if trainer.is_global_zero:
            finish_wandb(preempted=True)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


@rank_zero_only
def save_config(config, log_dir):
    """Save the configuration file to the logging directory on rank 0."""
    os.makedirs(log_dir, exist_ok=True)
    config_save_path = os.path.join(log_dir, "training_config.yaml")
    OmegaConf.save(config, config_save_path)
    print(f"Configuration saved to: {config_save_path}")


class MicroData(LightningDataModule):
    def __init__(
        self,
        data_path: str = ".",
        characteristics: list = [],
        batch_size: int = 32,
        num_workers: int = 1,
        apply_sym: bool = True,
        weighting: bool = False,
        volume_file: typing.Optional[str] = None,
        img_size: typing.Optional[int] = None,
        train_csv: typing.Optional[str] = None,
        val_csv: typing.Optional[str] = None,
    ):
        super().__init__()
        self.data_dir = data_path
        self.characteristics = characteristics
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.apply_symmetry = apply_sym
        self.weighting = weighting
        # Folder mode (default) reads per-crop .npy files from data_path;
        # file mode (volume_file set) crops on the fly from one large .npy volume.
        self.volume_file = volume_file
        self.img_size = img_size
        self.train_csv = train_csv or os.path.join(data_path, "train_weighted.csv")
        self.val_csv = val_csv or os.path.join(data_path, "validation_weighted.csv")

    def setup(self, stage: typing.Optional[str] = None):
        if stage == "fit" or stage is None:
            self.data_train = BuildDataset(
                data_path=self.data_dir,
                conditional_csv=os.path.expanduser(self.train_csv),
                characteristics=self.characteristics,
                apply_symmetry=self.apply_symmetry,
                volume_file=self.volume_file,
                img_size=self.img_size,
            )
            self.data_val = BuildDataset(
                data_path=self.data_dir,
                conditional_csv=os.path.expanduser(self.val_csv),
                characteristics=self.characteristics,
                apply_symmetry=self.apply_symmetry,
                volume_file=self.volume_file,
                img_size=self.img_size,
            )

    def train_dataloader(self) -> DataLoader:
        persistent = self.num_workers > 0
        if self.weighting:
            dataset_weights = torch.tensor(self.data_train.weights, dtype=torch.float32)
            sampler = WeightedRandomSampler(
                weights=dataset_weights,
                num_samples=len(dataset_weights),
                replacement=True,
            )
            return DataLoader(
                self.data_train,
                batch_size=self.batch_size,
                num_workers=self.num_workers,
                pin_memory=True,
                persistent_workers=persistent,
                sampler=sampler,
            )
        return DataLoader(
            self.data_train,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=persistent,
            shuffle=True,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.data_val,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=(self.num_workers > 0),
            shuffle=False,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the model with a specified configuration file."
    )
    parser.add_argument("--config", type=str, help="Path to the configuration file.")
    parser.add_argument(
        "--wandb",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also log to Weights & Biases (default). --no-wandb: TensorBoard only.",
    )
    args = parser.parse_args()

    print(args.config)
    config = OmegaConf.load(args.config)
    main(config, use_wandb=args.wandb, config_path=args.config)
