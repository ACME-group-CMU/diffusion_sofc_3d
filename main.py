import os
import argparse
import typing
import warnings
from omegaconf import OmegaConf

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from pytorch_lightning import LightningDataModule, Trainer, seed_everything
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks.progress import TQDMProgressBar
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.utilities import rank_zero_only

from diffusion import Diffusion
from data import BuildDataset

warnings.filterwarnings("ignore")
torch.set_float32_matmul_precision("medium")


def main(config):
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
        save_last=True,
        filename="loss-{epoch:03d}-{loss:.6f}",
    )

    checkpoint_callback_2 = ModelCheckpoint(
        save_top_k=-1,
        monitor="step",
        mode="max",
        every_n_train_steps=config.training.n_steps // config.training.n_batch_ckpts,
        filename="loss-{epoch:03d}-{step:03d}-{loss:.6f}",
    )

    tqdm_callback = TQDMProgressBar(refresh_rate=64)
    logger = TensorBoardLogger(save_dir=config.logging.dir, name="lightning_logs")

    trainer = Trainer(
        logger=logger,
        default_root_dir=config.logging.dir,
        accelerator="auto",
        devices=config.training.n_gpu,
        num_nodes=config.training.n_nodes,
        max_epochs=config.training.n_epochs,
        max_steps=config.training.n_steps,
        strategy=strategy,
        deterministic=config.training.get("deterministic", False),
        callbacks=[
            tqdm_callback,
            checkpoint_callback_1,
            checkpoint_callback_2,
            best_callback,
            best_val_callback,
        ],
        precision=config.training.precision,
        gradient_clip_val=config.training.clip_val,
        accumulate_grad_batches=config.training.grad_accumulate,
    )

    save_config(config, logger.log_dir)
    trainer.fit(model, dm, ckpt_path=config.logging.ckpt)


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
    args = parser.parse_args()

    print(args.config)
    config = OmegaConf.load(args.config)
    main(config)
