import typing
import warnings
import numpy as np
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import ExponentialLR

from pytorch_lightning import LightningModule
from pytorch_lightning.utilities import grad_norm
from diffusers import DDPMScheduler

from unet_attention import UNet
from ema import EMA
from utils import *

warnings.filterwarnings("ignore")


class Diffusion(LightningModule):
    def __init__(
        self,
        channels,
        width,
        height,
        depth,
        base_dim,
        lr: float = 0.0001,
        save_freq: int = 20,
        dif_timesteps: int = 1000,
        inf_timesteps: int = 50,
        sample_amt: int = 36,
        scheduler_gamma: float = 0.95,
        scheduler_style: str = "epoch",
        scheduler_freq: int = 1,
        n_blocks: int = 1,
        ch_mul: tuple = (1, 2, 2, 4),
        is_attn: tuple = (0, 0, 1, 1),
        beta_start=0.0001,
        beta_end=0.1,
        var_sched="linear",
        timestep_weighting=None,
        dropout=0,
        condition_dim=None,
        cross_attn=False,
        train_base_model=False,
        conditional_validation_frequency: int = 5,
        use_ema: bool = True,
        ema_decay: float = 0.995,
        validate_with_ema: bool = True,
        condition_fn: typing.Optional[str] = None,
        condition_emb_type: str = "linear",
        condition_injection: str = "adagn",
        use_loss_weighting: bool = False,
        cfg_dropout_prob: float = 0.15,
        cond_input_scale: float = 1000.0,
        per_cond_mask: bool = False,
        per_cond_drop_prob: float = 0.0,
        sr_channels: int = 0,
        sr_cross_attn: bool = False,
        cross_attn_res: typing.Optional[typing.Sequence[bool]] = None,
        grad_checkpoint_stages: typing.Optional[typing.Sequence[bool]] = None,
        attn_head_dim: int = 32,
        **kwargs,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.save_freq = save_freq
        self.unet = UNet(
            image_channels=channels,
            n_channels=base_dim,
            ch_mults=ch_mul,
            is_attn=is_attn,
            n_blocks=n_blocks,
            dropout=dropout,
            condition_dim=condition_dim,
            cross_attn=cross_attn,
            condition_emb_type=condition_emb_type,
            condition_injection=condition_injection,
            cond_input_scale=cond_input_scale,
            per_cond_mask=per_cond_mask,
            sr_channels=sr_channels,
            sr_cross_attn=sr_cross_attn,
            cross_attn_res=cross_attn_res,
            grad_checkpoint_stages=grad_checkpoint_stages,
            attn_head_dim=attn_head_dim,
        )

        self.ema = EMA(self.unet, decay=ema_decay) if use_ema else None

        if var_sched == "cosine":
            self.noise_scheduler = DDPMScheduler(
                num_train_timesteps=dif_timesteps,
                beta_schedule="squaredcos_cap_v2",
                timestep_spacing="linspace",
            )
        elif var_sched == "linear":
            self.noise_scheduler = DDPMScheduler(
                num_train_timesteps=dif_timesteps,
                beta_schedule="linear",
                beta_start=beta_start,
                beta_end=beta_end,
                timestep_spacing="linspace",
            )

        snr = self.noise_scheduler.alphas_cumprod / (
            1 - self.noise_scheduler.alphas_cumprod
        )
        self.register_buffer("SNR", snr, persistent=False)

        if timestep_weighting is not None:
            min_snr = torch.min(timestep_weighting / snr, torch.ones_like(snr))
        else:
            min_snr = torch.ones_like(snr)
        self.register_buffer("min_SNR", min_snr, persistent=False)

        self.mse = nn.MSELoss()
        self.lr = lr

        self.channels = channels
        self.width = width
        self.height = height
        self.depth = depth
        self.sample_amt = sample_amt
        self.condition_dim = condition_dim
        self.train_base_model = train_base_model

        try:
            self.condition_fn = eval(condition_fn) if condition_fn is not None else None
        except Exception:
            self.condition_fn = None

    def configure_optimizers(self):
        optimizer = AdamW(
            (p for p in self.unet.parameters() if p.requires_grad), lr=self.lr
        )
        scheduler_style = self.hparams.get("scheduler_style", "epoch")
        scheduler_gamma = self.hparams.get("scheduler_gamma", 0.95)
        scheduler_freq = self.hparams.get("scheduler_freq", 10)
        scheduler = ExponentialLR(optimizer, gamma=scheduler_gamma)

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "frequency": scheduler_freq,
                "interval": scheduler_style,
            },
        }

    def get_input(self, batch):
        weight = None
        sr_img = None
        condition = None

        if isinstance(batch, dict):
            imgs = batch["image"]
            condition = batch.get("condition", None)
            weight = batch.get("weight", None)
            sr_img = batch.get("sr_img", None)
        elif self.condition_dim is not None:
            if len(batch) == 4:
                imgs, condition, weight, sr_img = batch
            elif len(batch) == 3:
                imgs, condition, weight = batch
            else:
                imgs, condition = batch
        else:
            if isinstance(batch, (list, tuple)):
                if len(batch) == 3:
                    imgs, weight, sr_img = batch
                elif len(batch) == 2:
                    imgs, weight = batch
                else:
                    imgs = batch[0]
            else:
                imgs = batch

        if weight is None:
            weight = torch.ones(imgs.shape[0], device=imgs.device, dtype=torch.float32)

        return imgs, condition, weight, sr_img

    def shared_step(self, batch, model, log_timestep=False):
        imgs, condition, batch_weight, sr_img = self.get_input(batch)
        bs = imgs.shape[0]

        # Sample noise and timesteps
        noise = torch.randn_like(imgs)
        timesteps = torch.randint(
            0, self.hparams.dif_timesteps, (bs,), device=imgs.device
        ).long()
        noisy_imgs = self.noise_scheduler.add_noise(imgs, noise, timesteps)

        # Per-sample CFG dropout & optional per-scalar masking during training
        drop_mask = None
        cond_mask = None
        if condition is not None and model.training:
            cfg_prob = self.hparams.get("cfg_dropout_prob", 0.15)
            if cfg_prob > 0.0:
                drop_mask = torch.rand(bs, device=imgs.device) < cfg_prob

            if self.hparams.get("per_cond_mask", False):
                per_drop = self.hparams.get("per_cond_drop_prob", 0.0)
                if per_drop > 0.0:
                    cond_mask = (
                        torch.rand_like(condition, dtype=torch.float32) >= per_drop
                    ).to(condition.dtype)

        noise_pred = model(
            noisy_imgs,
            timesteps,
            condition,
            cond_mask=cond_mask,
            drop_mask=drop_mask,
            sr_img=sr_img,
        )

        # Per-sample MSE loss
        loss_per_sample = (
            F.mse_loss(noise_pred, noise, reduction="none").view(bs, -1).mean(dim=1)
        )

        if log_timestep:
            self.log_timestep_loss(loss_per_sample, timesteps, num_bins=4)

        loss = loss_per_sample
        if (
            self.hparams.get("use_loss_weighting", False)
            and condition is not None
            and not self.train_base_model
        ):
            batch_weight = batch_weight.to(loss.device)
            mean_w = batch_weight.mean()
            if mean_w > 0:
                batch_weight = batch_weight / mean_w
            loss = loss * batch_weight

        weights = self.min_SNR[timesteps].to(loss.device)
        return (loss * weights).mean()

    @torch.no_grad()
    @torch._dynamo.disable
    def log_timestep_loss(self, loss_per_sample, timesteps, num_bins=4):
        """Log mean MSE loss per timestep bin without GPU-CPU synchronization."""
        max_timesteps = self.hparams.dif_timesteps
        bin_width = max_timesteps // num_bins
        bin_boundaries = torch.linspace(
            0, max_timesteps, num_bins + 1, device=timesteps.device
        )
        timestep_bins = torch.bucketize(
            timesteps.float(), bin_boundaries[1:], right=False
        )

        for bin_idx in range(num_bins):
            bin_mask = timestep_bins == bin_idx
            if not bin_mask.any():
                continue
            bin_loss = loss_per_sample[bin_mask].mean()
            bin_start = bin_idx * bin_width
            bin_end = (bin_idx + 1) * bin_width if bin_idx < num_bins - 1 else max_timesteps
            self.log(
                f"timestep_loss_bin_{bin_idx}_{bin_start}_{bin_end}",
                bin_loss,
                on_step=False,
                on_epoch=True,
                logger=True,
                sync_dist=True,
            )

    def training_step(self, batch, batch_idx):
        loss = self.shared_step(batch, self.unet, log_timestep=True)
        self.log(
            "loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            logger=True,
            sync_dist=True,
        )
        return loss

    def _val_uses_ema(self):
        return self.ema is not None and self.hparams.validate_with_ema

    def on_validation_epoch_start(self):
        if self._val_uses_ema():
            self.ema.apply_shadow()
            self.ema.model.eval()
        else:
            self.unet.eval()

    def on_validation_epoch_end(self):
        if self._val_uses_ema():
            self.ema.restore()
        self.unet.train()

    @torch.no_grad()
    def validation_step(self, batch, batch_idx):
        model = self.ema.model if self._val_uses_ema() else self.unet
        # Same noise + timesteps every validation run -> comparable val_loss
        with torch.random.fork_rng(devices=[self.device] if self.device.type == "cuda" else []):
            torch.manual_seed(batch_idx)
            val_loss = self.shared_step(batch, model, log_timestep=False)

        self.log("val_loss", val_loss, on_step=False, on_epoch=True,
                 prog_bar=True, logger=True, sync_dist=True)
        return val_loss

    def on_before_optimizer_step(self, optimizer):
        norms = grad_norm(self.unet, norm_type=2)
        if "grad_2.0_norm_total" in norms:
            self.log("grad_norm_pre_clip/total", norms["grad_2.0_norm_total"], logger=True)

    def optimizer_step(self, *args, **kwargs):
        super().optimizer_step(*args, **kwargs)
        if self.ema is not None:
            self.ema.update()

    def configure_gradient_clipping(
        self, optimizer, gradient_clip_val, gradient_clip_algorithm
    ):
        self.clip_gradients(
            optimizer,
            gradient_clip_val=gradient_clip_val,
            gradient_clip_algorithm=gradient_clip_algorithm,
        )
        norms = grad_norm(self.unet, norm_type=2)
        if "grad_2.0_norm_total" in norms:
            self.log("grad_norm_post_clip/total", norms["grad_2.0_norm_total"], logger=True)

    @torch.no_grad()
    def on_train_epoch_end(self):
        freq = self.hparams.conditional_validation_frequency
        if (
            self.condition_dim is None
            or self.condition_fn is None
            or freq <= 0
            or (self.current_epoch + 1) % freq != 0
        ):
            return

        use_ema = self.ema is not None and self.hparams.validate_with_ema
        if use_ema:
            self.ema.apply_shadow()
            model = self.ema.model.eval()
        else:
            model = self.unet.eval()

        val_dataloader = self.trainer.val_dataloaders
        try:
            batch = next(iter(val_dataloader))
        except (StopIteration, IndexError, TypeError):
            if self.trainer.is_global_zero:
                print("No validation data available, skipping conditional validation.")
            if use_ema:
                self.ema.restore()
            else:
                self.unet.train()
            return

        imgs, conditions, _, sr_img = self.get_input(batch)
        if conditions is None:
            if use_ema:
                self.ema.restore()
            else:
                self.unet.train()
            return

        generated_images = self.generate(
            inf_timesteps=self.hparams.inf_timesteps,
            sample_shape=imgs.shape,
            condition=conditions.cpu().numpy(),
            model=model,
            sr_img=sr_img.to(self.device) if sr_img is not None else None,
        )
        gen_vols = np.asarray(generated_images)
        if gen_vols.ndim > 4:
            gen_vols = gen_vols.squeeze(1)
        elif gen_vols.ndim == 3:
            gen_vols = gen_vols[None, ...]

        gen_conditions_local, correct_segment = self.condition_fn(gen_vols)

        try:
            gen_conditions_tensor = torch.as_tensor(
                gen_conditions_local, device=self.device, dtype=torch.float32
            )[correct_segment]
            conditions_tensor = conditions.to(self.device, dtype=torch.float32)[
                correct_segment
            ]
            loss = self.mse(gen_conditions_tensor.flatten(), conditions_tensor.flatten())
        except Exception:
            loss = torch.tensor(0.0, device=self.device)

        self.log(
            "generation_loss",
            loss,
            prog_bar=True,
            on_epoch=True,
            logger=True,
            sync_dist=True,
        )

        if use_ema:
            self.ema.restore()
        else:
            self.unet.train()

    @torch.no_grad()
    def generate(
        self,
        inf_timesteps=None,
        sample_shape=(10, 1, 96, 96, 96),
        condition=None,
        model=None,
        noise=None,
        w=3.0,
        sr_img=None,
        guidance_interval: typing.Optional[typing.Tuple[float, float]] = None,
    ):
        applied_ema = False
        if model is None:
            if self.ema is not None and self.hparams.validate_with_ema:
                self.ema.apply_shadow()
                model = self.ema.model.eval()
                applied_ema = True
            else:
                model = self.unet.eval()

        if inf_timesteps is not None:
            self.noise_scheduler.set_timesteps(inf_timesteps)

        device = next(model.parameters()).device
        if noise is None:
            x = torch.randn(sample_shape, device=device)
        else:
            x = torch.as_tensor(noise, device=device, dtype=torch.float32)

        if condition is not None:
            cond_arr = np.asarray(condition)
            if cond_arr.shape[0] != sample_shape[0]:
                cond_arr = np.broadcast_to(cond_arr, (sample_shape[0], *cond_arr.shape[1:]))
            condition_t = torch.as_tensor(cond_arr, device=device, dtype=x.dtype)
        else:
            condition_t = None

        if sr_img is not None:
            sr_t = torch.as_tensor(sr_img, device=device, dtype=x.dtype)
        else:
            sr_t = None

        amp_enabled = device.type == "cuda"
        amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16

        timesteps = self.noise_scheduler.timesteps
        total_steps = len(timesteps)
        bs = x.shape[0]

        for step_idx, t_val in enumerate(tqdm(timesteps, miniters=100, mininterval=40)):
            t_int = int(t_val.item())
            frac = step_idx / max(1, total_steps - 1)
            in_guidance = (
                guidance_interval is None
                or (guidance_interval[0] <= frac <= guidance_interval[1])
            )
            use_cfg = condition_t is not None and w != 0.0 and in_guidance

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                if use_cfg:
                    # Single batched forward pass for conditional + unconditional
                    x_double = torch.cat((x, x), dim=0)
                    t_double = x.new_full((bs * 2,), t_int, dtype=torch.long)
                    cond_double = torch.cat((condition_t, condition_t), dim=0)
                    drop_mask = torch.cat(
                        (
                            torch.zeros(bs, device=device, dtype=torch.bool),
                            torch.ones(bs, device=device, dtype=torch.bool),
                        ),
                        dim=0,
                    )
                    sr_double = torch.cat((sr_t, sr_t), dim=0) if sr_t is not None else None
                    noise_both = model(
                        x_double, t_double, cond_double, drop_mask=drop_mask, sr_img=sr_double
                    )
                    noise_cond, noise_uncond = noise_both.chunk(2, dim=0)
                    residual_noise = ((1.0 + w) * noise_cond) - (w * noise_uncond)
                else:
                    t_single = x.new_full((bs,), t_int, dtype=torch.long)
                    residual_noise = model(x, t_single, condition_t, sr_img=sr_t)

            residual_noise = residual_noise.to(x.dtype)
            x = self.noise_scheduler.step(residual_noise, t_int, x).prev_sample

        x_out = x.cpu().numpy().squeeze(1)

        if applied_ema:
            self.ema.restore()

        return x_out

    def load_unconditional_weights(self, checkpoint_path, use_ema=True):
        """Load pretrained weights from an unconditional model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        state_dict = checkpoint["state_dict"]
        unet_state_dict = {}

        if use_ema:
            ema_keys = [k for k in state_dict.keys() if k.startswith("ema.shadow.")]
            if ema_keys:
                print(f"Loading EMA shadow weights from {checkpoint_path}")
                for k, v in state_dict.items():
                    if k.startswith("ema.shadow."):
                        unet_state_dict[k.replace("ema.shadow.", "")] = v
            else:
                print("Warning: EMA shadow weights not found; falling back to unet weights.")
                for k, v in state_dict.items():
                    if k.startswith("unet."):
                        unet_state_dict[k.replace("unet.", "")] = v
        else:
            print(f"Loading regular training weights from {checkpoint_path}")
            for k, v in state_dict.items():
                if k.startswith("unet."):
                    unet_state_dict[k.replace("unet.", "")] = v

        if not unet_state_dict:
            raise ValueError(
                f"No compatible weights found in checkpoint {checkpoint_path}."
            )

        missing_keys, unexpected_keys = self.unet.load_state_dict(
            unet_state_dict, strict=False
        )
        print(f"Loaded {len(unet_state_dict)} parameter tensors")
        if missing_keys:
            print(f"Missing keys (expected for new/conditional layers): {len(missing_keys)}")
        if unexpected_keys:
            print(f"Unexpected keys: {len(unexpected_keys)}")

        if not self.train_base_model:
            for param in self.unet.parameters():
                param.requires_grad = False

            cond_keywords = (
                "condition_emb",
                "cross_attn",
                "time_concat",
                "cond_adapter",
                "emb_layers",
                "sr_encoder",
            )
            trainable_count = 0
            for name, param in self.unet.named_parameters():
                if any(kw in name for kw in cond_keywords):
                    param.requires_grad = True
                    trainable_count += param.numel()

            if trainable_count == 0:
                print("Warning: No conditional layers found; unfreezing all parameters.")
                for param in self.unet.parameters():
                    param.requires_grad = True
                    trainable_count += param.numel()

            total_params = sum(p.numel() for p in self.unet.parameters())
            print(
                f"Trainable parameters: {trainable_count:,} / {total_params:,} "
                f"({100 * trainable_count / total_params:.2f}%)"
            )

        if self.hparams.use_ema:
            self.ema = EMA(self.unet, decay=self.hparams.ema_decay)
