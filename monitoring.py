"""Training monitoring: TensorBoard always, Weights & Biases optionally.

main.py calls ``setup_logging`` and gets back the loggers and the callbacks below.
Nothing here changes training: every callback only reads the model, optimizer and
data, and all heavy work runs on rank 0.

What is logged (W&B section / TensorBoard tag prefix):

  perf/      step time, samples/s, dataloader wait fraction, CUDA memory, ETA
  lr-*       learning rate (Lightning LearningRateMonitor)
  health/    per layer group: grad norm, weight norm, update/weight ratio,
             Adam gradient signal-to-noise, drift since launch; plus a status table
  hist/      per layer group histograms of weights and gradients
  diag/      on a fixed validation batch with fixed noise: eps-MSE and x0-PSNR at
             10 timesteps for raw and EMA weights, activation stats per block,
             condition influence (conditional models)
  samples/   every N steps: slices of generated volumes (same starting noise each
             time), the x0 prediction along the denoising trajectory, x0 intensity
             histograms at each recorded denoising step vs the real data
  system/    (W&B only, automatic) GPU utilisation, memory, power, temperature,
             CPU, RAM, disk and network

W&B also stores the console output (Logs tab), the resolved config, the git
commit, and sends alerts on NaN loss, crashes and the end of training.

How often each of these runs can be changed per job with environment variables,
without touching the config:

  MON_PERF_EVERY=50  MON_HEALTH_EVERY=250  MON_HIST_EVERY=1000
  MON_DIAG_EVERY=1000  MON_SAMPLE_EVERY=2500  MON_N_SAMPLES=4
  MON_SAMPLE_STEPS=250  MON_X0_SNAPSHOTS=10  WANDB_PROJECT=conditional_diffusion
  WANDB_ENTITY=<team>   (default: your W&B default entity)

Set any of the *_EVERY values to 0 to switch that part off.
"""

import copy
import getpass
import math
import os
import re
import socket
import time
import typing
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from pytorch_lightning import Callback
from pytorch_lightning.callbacks import LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.utilities import rank_zero_only

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

try:
    import wandb
    from pytorch_lightning.loggers import WandbLogger
except ImportError:  # W&B is optional; TensorBoard keeps working
    wandb = None
    WandbLogger = None


# Root-mean-square of m / sqrt(v) in Adam (beta1=0.9, beta2=0.999) when the gradient
# is pure noise: sqrt((1 - beta1) / (1 + beta1)). Values well above this mean the
# gradient keeps pointing the same way, i.e. the layer is still moving somewhere.
ADAM_NOISE_SNR = math.sqrt(0.1 / 1.9)

HIST_BINS = 100
HIST_RANGE = (-1.5, 1.5)  # data lives in [-1, 1]; a margin shows overshoot


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    return int(value) if value not in (None, "") else default


@dataclass
class MonitorSettings:
    perf_every: int = field(default_factory=lambda: _env_int("MON_PERF_EVERY", 50))
    health_every: int = field(default_factory=lambda: _env_int("MON_HEALTH_EVERY", 250))
    hist_every: int = field(default_factory=lambda: _env_int("MON_HIST_EVERY", 1000))
    diag_every: int = field(default_factory=lambda: _env_int("MON_DIAG_EVERY", 1000))
    sample_every: int = field(default_factory=lambda: _env_int("MON_SAMPLE_EVERY", 2500))
    n_samples: int = field(default_factory=lambda: _env_int("MON_N_SAMPLES", 4))
    sample_steps: int = field(default_factory=lambda: _env_int("MON_SAMPLE_STEPS", 250))
    x0_snapshots: int = field(default_factory=lambda: _env_int("MON_X0_SNAPSHOTS", 10))
    diag_timesteps: int = 10
    cfg_scale: float = 3.0
    project: str = field(
        default_factory=lambda: os.environ.get("WANDB_PROJECT", "conditional_diffusion")
    )
    entity: typing.Optional[str] = field(
        default_factory=lambda: os.environ.get("WANDB_ENTITY") or None
    )


class _Overhead:
    """Time spent in monitoring and validation, so PerfMonitor can leave it out of
    step time and dataloader wait."""

    seconds = 0.0

    @classmethod
    def add(cls, s: float):
        cls.seconds += s

    @classmethod
    def take(cls) -> float:
        s, cls.seconds = cls.seconds, 0.0
        return s


def _due(step: int, every: int) -> bool:
    return every > 0 and step > 0 and step % every == 0


# --------------------------------------------------------------------------------------
# Entry point used by main.py
# --------------------------------------------------------------------------------------


def setup_logging(config, use_wandb: bool = True, config_path: typing.Optional[str] = None):
    """Build the loggers and monitoring callbacks.

    Returns (loggers, callbacks). TensorBoard is always loggers[0], so checkpoints and
    resume paths stay where they were before W&B was added.
    """
    settings = MonitorSettings()
    run_name = config.logging.get("run_name", None) or os.environ.get("SLURM_JOB_ID")
    tb = TensorBoardLogger(save_dir=config.logging.dir, name="lightning_logs", version=run_name)
    loggers = [tb]

    if use_wandb:
        if WandbLogger is None:
            print("wandb is not installed; logging to TensorBoard only.")
        else:
            loggers.append(_make_wandb_logger(config, settings, tb, run_name, config_path))

    callbacks = [
        LearningRateMonitor(logging_interval="step"),
        PerfMonitor(settings),
        ModelHealthMonitor(settings),
        DiffusionMonitor(settings, characteristics=list(config.data.get("characteristics", []))),
    ]
    if use_wandb and WandbLogger is not None:
        callbacks.append(WandbAlerts(settings))
    return loggers, callbacks


def _make_wandb_logger(config, settings, tb, run_name, config_path):
    config_stem = os.path.splitext(os.path.basename(config_path))[0] if config_path else None
    group = os.path.basename(os.path.dirname(os.path.abspath(config_path))) if config_path else None
    job_id = os.environ.get("SLURM_JOB_ID")

    # One W&B run per log folder: a requeued job (same SLURM_JOB_ID / run_name) resumes
    # the same run instead of starting a new one.
    run_id = None
    if run_name:
        run_id = re.sub(r"[^A-Za-z0-9_-]", "-", f"{getpass.getuser()}-{run_name}")

    display_name = "-".join(x for x in (config_stem, run_name) if x) or None

    meta = {
        "config_path": os.path.abspath(config_path) if config_path else None,
        "log_dir": os.path.abspath(os.path.expanduser(tb.log_dir)),
        "slurm_job_id": job_id,
        "host": socket.gethostname(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "n_gpu_visible": torch.cuda.device_count(),
    }
    wb_config = OmegaConf.to_container(config, resolve=True)
    wb_config["run"] = meta

    save_dir = os.path.expanduser(tb.log_dir)
    os.makedirs(save_dir, exist_ok=True)
    return WandbLogger(
        project=settings.project,
        entity=settings.entity,
        name=display_name,
        id=run_id,
        resume="allow",
        save_dir=save_dir,
        group=group,
        tags=[t for t in (config_stem, group) if t],
        job_type="train",
        config=wb_config,
        log_model=False,  # checkpoints stay on the cluster
    )


def finish_wandb(preempted: bool = False):
    """Flush W&B before the process exits (used by PreemptionHandler before os._exit)."""
    if wandb is None or wandb.run is None:
        return
    try:
        if preempted:
            wandb.run.mark_preempting()
        wandb.finish(exit_code=0, quiet=True)
    except Exception as e:  # never let logging block a checkpoint-and-exit
        print(f"wandb finish failed: {e}", flush=True)


# --------------------------------------------------------------------------------------
# Writing to TensorBoard and W&B with one call
# --------------------------------------------------------------------------------------


class _Sink:
    """Collects metrics, images, histograms and tables for one step and writes them to
    every logger in a single flush, so W&B gets one row per call."""

    def __init__(self, trainer, step: typing.Optional[int] = None):
        self.step = trainer.global_step if step is None else step
        self.tb = None
        self.wb = None
        for lg in trainer.loggers:
            if isinstance(lg, TensorBoardLogger):
                self.tb = lg.experiment
            elif WandbLogger is not None and isinstance(lg, WandbLogger):
                self.wb = lg.experiment
        self._wb_row = {}

    def scalars(self, metrics: typing.Dict[str, float]):
        for k, v in metrics.items():
            if v is None or not np.isfinite(v):
                continue
            v = float(v)
            if self.tb is not None:
                self.tb.add_scalar(k, v, self.step)
            self._wb_row[k] = v

    def histogram(self, tag: str, values: np.ndarray, bins=HIST_BINS, range=None):
        values = np.asarray(values, dtype=np.float32).ravel()
        values = values[np.isfinite(values)]
        if values.size == 0:
            return
        if self.tb is not None:
            self.tb.add_histogram(tag, values, self.step, bins="auto")
        if self.wb is not None:
            counts, edges = np.histogram(values, bins=bins, range=range)
            self._wb_row[tag] = wandb.Histogram(np_histogram=(counts, edges))

    def figure(self, tag: str, fig):
        if self.tb is not None:
            self.tb.add_figure(tag, fig, self.step, close=False)
        if self.wb is not None:
            self._wb_row[tag] = wandb.Image(fig)
        plt.close(fig)

    def image(self, tag: str, img: np.ndarray, caption: typing.Optional[str] = None):
        """img: HxW float in [-1, 1]."""
        img8 = ((np.clip(img, -1, 1) + 1) * 127.5).astype(np.uint8)
        if self.tb is not None:
            self.tb.add_image(tag, img8, self.step, dataformats="HW")
        if self.wb is not None:
            self._wb_row[tag] = wandb.Image(img8, caption=caption)

    def table(self, tag: str, columns: typing.List[str], rows: typing.List[list]):
        if self.tb is not None:
            lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
            lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
            self.tb.add_text(tag, "\n".join(lines), self.step)
        if self.wb is not None:
            self._wb_row[tag] = wandb.Table(columns=columns, data=rows)

    def flush(self):
        if self.wb is not None and self._wb_row:
            self._wb_row["trainer/global_step"] = self.step
            self.wb.log(self._wb_row)
        self._wb_row = {}


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def _base_unet(pl_module):
    """The eager UNet (torch.compile wraps it in OptimizedModule; weights are shared)."""
    return getattr(pl_module.unet, "_orig_mod", pl_module.unet)


def _group_of(name: str) -> str:
    parts = name.split(".")
    return ".".join(parts[:2]) if parts[0] in ("down", "up") and len(parts) > 1 else parts[0]


def _named_groups(module) -> "OrderedDict[str, list]":
    groups: "OrderedDict[str, list]" = OrderedDict()
    for name, p in module.named_parameters():
        groups.setdefault(_group_of(name), []).append((name, p))
    return groups


def _subsample(t: torch.Tensor, n: int = 200_000) -> np.ndarray:
    t = t.detach().flatten()
    if t.numel() > n:
        idx = torch.randint(0, t.numel(), (n,), device=t.device)
        t = t[idx]
    return t.float().cpu().numpy()


def _fixed_batch(trainer, n: int):
    """First n validation items (train items as a fallback), stacked on CPU."""
    dm = trainer.datamodule
    ds = getattr(dm, "data_val", None) if dm is not None else None
    if ds is None or len(ds) == 0:
        ds = getattr(dm, "data_train", None) if dm is not None else None
    if ds is None or len(ds) == 0:
        return None
    state = torch.random.get_rng_state()
    np_state = np.random.get_state()
    torch.manual_seed(0)
    np.random.seed(0)
    items = [ds[i] for i in range(min(n, len(ds)))]
    torch.random.set_rng_state(state)
    np.random.set_state(np_state)
    return torch.utils.data.default_collate(items)


def _amp(device):
    enabled = device.type == "cuda"
    dtype = torch.bfloat16 if enabled and torch.cuda.is_bf16_supported() else torch.float16
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=enabled)


def _hist_np(values: np.ndarray):
    counts, edges = np.histogram(values, bins=HIST_BINS, range=HIST_RANGE)
    return counts / max(1, counts.sum()), edges


def _wasserstein_1d(a: np.ndarray, b: np.ndarray, n: int = 200_000) -> float:
    rng = np.random.default_rng(0)
    a = rng.choice(a.ravel(), size=min(n, a.size), replace=False)
    b = rng.choice(b.ravel(), size=min(n, b.size), replace=False)
    qs = np.linspace(0, 1, 1001)
    return float(np.mean(np.abs(np.quantile(a, qs) - np.quantile(b, qs))))


# --------------------------------------------------------------------------------------
# Throughput, memory, ETA
# --------------------------------------------------------------------------------------


class PerfMonitor(Callback):
    def __init__(self, settings: MonitorSettings):
        self.s = settings
        self._reset()
        self._last_end = None
        self._val_start = None
        self._last_logged = None

    def _reset(self):
        self._n = 0
        self._samples = 0
        self._wait = 0.0
        self._excluded = 0.0
        self._t0 = time.perf_counter()

    def on_train_start(self, trainer, pl_module):
        self._reset()
        self._last_end = None
        _Overhead.take()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        now = time.perf_counter()
        overhead = _Overhead.take()
        self._excluded += overhead
        if self._last_end is not None:
            self._wait += max(0.0, now - self._last_end - overhead)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self._last_end = time.perf_counter()
        self._n += 1
        imgs = pl_module.get_input(batch)[0]
        self._samples += imgs.shape[0] * trainer.world_size

        step = trainer.global_step
        if (
            not _due(step, self.s.perf_every)
            or step == self._last_logged
            or self._n == 0
            or not trainer.is_global_zero
        ):
            return
        self._last_logged = step
        elapsed = max(time.perf_counter() - self._t0 - self._excluded, 1e-9)
        iter_time = elapsed / self._n
        metrics = {
            "perf/iter_time_s": iter_time,
            "perf/samples_per_s": self._samples / elapsed,
            "perf/dataloader_wait_frac": min(1.0, self._wait / elapsed),
            "perf/epoch": trainer.current_epoch,
        }
        if trainer.max_steps and trainer.max_steps > 0:
            steps_per_batch = 1.0 / max(1, trainer.accumulate_grad_batches)
            metrics["perf/eta_hours"] = (
                (trainer.max_steps - step) * iter_time / steps_per_batch / 3600.0
            )
        if torch.cuda.is_available():
            gb = 1024**3
            metrics.update(
                {
                    "perf/cuda_mem_allocated_gb": torch.cuda.memory_allocated() / gb,
                    "perf/cuda_mem_reserved_gb": torch.cuda.memory_reserved() / gb,
                    "perf/cuda_mem_peak_gb": torch.cuda.max_memory_allocated() / gb,
                }
            )
            torch.cuda.reset_peak_memory_stats()
        try:
            import psutil

            metrics["perf/process_rss_gb"] = psutil.Process().memory_info().rss / 1024**3
        except ImportError:
            pass
        sink = _Sink(trainer)
        sink.scalars(metrics)
        sink.flush()
        self._reset()

    def on_validation_start(self, trainer, pl_module):
        self._val_start = time.perf_counter()

    def on_validation_end(self, trainer, pl_module):
        if self._val_start is None or trainer.sanity_checking:
            return
        if not trainer.is_global_zero:
            _Overhead.add(time.perf_counter() - self._val_start)
            return
        dt = time.perf_counter() - self._val_start
        _Overhead.add(dt)
        sink = _Sink(trainer)
        sink.scalars({"perf/validation_s": dt})
        sink.flush()


# --------------------------------------------------------------------------------------
# Which layers are learning
# --------------------------------------------------------------------------------------


class ModelHealthMonitor(Callback):
    """Per layer group, every `health_every` optimizer steps:

    grad_norm      L2 norm of the gradient before clipping
    weight_norm    L2 norm of the weights
    update_ratio   ||w_after - w_before|| / ||w_before|| for this optimizer step.
                   Around 1e-3 is typical for healthy training; far below the other
                   groups means the layer barely moves, above ~1e-2 means unstable.
    adam_snr       RMS of m / sqrt(v) from Adam's state, divided by its pure-noise
                   value (0.23). ~1 means gradients are noise (plateau / noise floor),
                   clearly > 1 means a consistent direction (still learning).
    drift          ||w - w_launch|| / ||w_launch||, how far the group moved since this
                   job started (resets on resume).
    zero_grad_frac fraction of gradient entries that are exactly 0 (unused weights)
    """

    def __init__(self, settings: MonitorSettings):
        self.s = settings
        self._before = None
        self._step = None
        self._launch = None

    def on_train_start(self, trainer, pl_module):
        if not trainer.is_global_zero:
            return
        base = _base_unet(pl_module)
        self.groups = _named_groups(base)
        self._launch = {
            n: p.detach().float().cpu().clone() for g in self.groups.values() for n, p in g
        }
        rows = []
        for g, params in self.groups.items():
            n_total = sum(p.numel() for _, p in params)
            n_train = sum(p.numel() for _, p in params if p.requires_grad)
            rows.append([g, type(base.get_submodule(g)).__name__, n_total, n_train])
        total = sum(r[2] for r in rows)
        trainable = sum(r[3] for r in rows)
        sink = _Sink(trainer)
        sink.table("health/param_groups", ["group", "type", "params", "trainable"], rows)
        sink.scalars({"health/params_total": total, "health/params_trainable": trainable})
        sink.flush()

    def _trainable(self):
        return [(g, n, p) for g, ps in self.groups.items() for n, p in ps if p.requires_grad]

    @torch.no_grad()
    def on_before_optimizer_step(self, trainer, pl_module, optimizer):
        step = trainer.global_step
        if not trainer.is_global_zero:
            return
        health = _due(step, self.s.health_every) or step == 1
        hist = _due(step, self.s.hist_every)
        if not (health or hist):
            return
        t0 = time.perf_counter()
        sink = _Sink(trainer, step)
        items = self._trainable()

        if health:
            grads = {n: p.grad for _, n, p in items if p.grad is not None}
            per_group = OrderedDict()
            for g, n, p in items:
                d = per_group.setdefault(g, {"g2": [], "zero": 0, "numel": 0})
                if n in grads:
                    d["g2"].append(grads[n].float().pow(2).sum())
                    d["zero"] += (grads[n] == 0).sum()
                    d["numel"] += grads[n].numel()
            metrics = {}
            self._grad_cache = {}
            for g, d in per_group.items():
                if d["g2"]:
                    gn = torch.stack(d["g2"]).sum().sqrt().item()
                    zf = float(d["zero"]) / max(1, d["numel"])
                else:
                    gn, zf = 0.0, 1.0
                metrics[f"health/grad_norm/{g}"] = gn
                metrics[f"health/zero_grad_frac/{g}"] = zf
                self._grad_cache[g] = (gn, zf)
            sink.scalars(metrics)
            self._before = {n: p.detach().clone() for _, n, p in items}
            self._step = step

        if hist:
            for g, params in self.groups.items():
                w = torch.cat([p.detach().flatten() for _, p in params])
                sink.histogram(f"hist/weight/{g}", _subsample(w))
                gs = [p.grad.flatten() for _, p in params if p.grad is not None]
                if gs:
                    sink.histogram(f"hist/grad/{g}", _subsample(torch.cat(gs)))
        sink.flush()
        _Overhead.add(time.perf_counter() - t0)

    @torch.no_grad()
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if self._before is None or not trainer.is_global_zero:
            return
        if trainer.global_step == self._step:  # accumulating, optimizer has not stepped
            return
        t0 = time.perf_counter()
        optimizer = trainer.optimizers[0]
        per_group = OrderedDict()
        for g, n, p in self._trainable():
            if n not in self._before:
                continue
            d = per_group.setdefault(g, {"dw2": [], "w2": [], "snr": [], "snr_n": 0, "drift2": [], "w02": []})
            w = p.detach().float()
            w_prev = self._before[n].float()
            d["dw2"].append((w - w_prev).pow(2).sum())
            d["w2"].append(w_prev.pow(2).sum())
            state = optimizer.state.get(p, {})
            if "exp_avg" in state and "exp_avg_sq" in state:
                r = state["exp_avg"] / (state["exp_avg_sq"].sqrt() + 1e-8)
                d["snr"].append(r.float().pow(2).sum())
                d["snr_n"] += r.numel()
            w0 = self._launch[n].to(w.device, non_blocking=True)
            d["drift2"].append((w - w0).pow(2).sum())
            d["w02"].append(w0.pow(2).sum())

        metrics, rows, ratios = {}, [], {}
        for g, d in per_group.items():
            wn = torch.stack(d["w2"]).sum().sqrt().item()
            ratio = torch.stack(d["dw2"]).sum().sqrt().item() / max(wn, 1e-12)
            drift = torch.stack(d["drift2"]).sum().sqrt().item() / max(
                torch.stack(d["w02"]).sum().sqrt().item(), 1e-12
            )
            snr = (
                math.sqrt(torch.stack(d["snr"]).sum().item() / d["snr_n"]) / ADAM_NOISE_SNR
                if d["snr"]
                else float("nan")
            )
            ratios[g] = ratio
            metrics[f"health/weight_norm/{g}"] = wn
            metrics[f"health/update_ratio/{g}"] = ratio
            metrics[f"health/log10_update_ratio/{g}"] = math.log10(max(ratio, 1e-12))
            metrics[f"health/drift/{g}"] = drift
            metrics[f"health/adam_snr/{g}"] = snr
            gn, zf = self._grad_cache.get(g, (float("nan"), float("nan")))
            rows.append([g, gn, wn, ratio, snr, drift, zf])

        frozen = [g for g in self.groups if g not in per_group]
        median = float(np.median(list(ratios.values()))) if ratios else 0.0
        table = []
        counts = {"learning": 0, "plateau": 0, "slow": 0, "unstable": 0, "unused": 0}
        for g, gn, wn, ratio, snr, drift, zf in rows:
            status = _status(gn, ratio, snr, zf, median)
            counts[status] += 1
            table.append([g, f"{gn:.3e}", f"{wn:.3e}", f"{ratio:.2e}", f"{snr:.2f}", f"{drift:.3e}", f"{zf:.3f}", status])
        for g in frozen:
            table.append([g, "-", "-", "-", "-", "-", "-", "frozen"])
        for k, v in counts.items():
            metrics[f"health/n_groups_{k}"] = v
        metrics["health/median_update_ratio"] = median

        sink = _Sink(trainer, self._step)
        sink.scalars(metrics)
        sink.table(
            "health/status",
            ["group", "grad_norm", "weight_norm", "update_ratio", "adam_snr", "drift", "zero_grad_frac", "status"],
            table,
        )
        sink.flush()
        self._before = None
        _Overhead.add(time.perf_counter() - t0)


def _status(grad_norm, ratio, snr, zero_frac, median_ratio) -> str:
    if grad_norm == 0.0 or zero_frac > 0.99:
        return "unused"
    if ratio > 1e-2:
        return "unstable"
    if median_ratio > 0 and ratio < median_ratio / 10:
        return "slow"
    if np.isfinite(snr) and snr < 1.3:
        return "plateau"
    return "learning"


# --------------------------------------------------------------------------------------
# Diffusion-specific diagnostics and samples
# --------------------------------------------------------------------------------------


class DiffusionMonitor(Callback):
    def __init__(self, settings: MonitorSettings, characteristics: typing.Sequence[str] = ()):
        self.s = settings
        self.characteristics = list(characteristics)
        self.batch = None
        self._probe = None

    # ---- setup --------------------------------------------------------------------

    def on_train_start(self, trainer, pl_module):
        if trainer.is_global_zero:
            self._safe(self._setup, trainer, pl_module, "setup")

    def _setup(self, trainer, pl_module):
        n = max(self.s.n_samples, 4)
        self.batch = _fixed_batch(trainer, n)
        if self.batch is None:
            print("DiffusionMonitor: no dataset found, diagnostics and samples disabled.")
            return
        imgs, cond, _, sr = pl_module.get_input(self.batch)
        self.imgs = imgs.float()
        self.cond = cond.float() if cond is not None else None
        self.sr = sr.float() if sr is not None else None

        g = torch.Generator().manual_seed(1234)
        self.diag_noise = torch.randn(self.imgs.shape, generator=g)
        self.sample_noise = torch.randn((self.s.n_samples, *self.imgs.shape[1:]), generator=g)

        # Eager copy of the UNet for probing activations: hooks on the compiled module
        # would trigger recompiles, so they go on this copy instead.
        self._probe = copy.deepcopy(_base_unet(pl_module)).eval()
        for p in self._probe.parameters():
            p.requires_grad_(False)

        real = self.imgs.numpy()[:, 0]  # (N, D, H, W)
        self.real_values = real
        self.real_hist, self.hist_edges = _hist_np(real)

        sink = _Sink(trainer)
        sink.image("samples/real_slices", _slice_grid(real[: self.s.n_samples]), "rows: volumes; cols: xy, xz, yz")
        sink.histogram("samples/real_hist", real, range=HIST_RANGE)
        sink.flush()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not trainer.is_global_zero or self.batch is None or self._probe is None:
            return
        step = trainer.global_step
        if step == getattr(self, "_last_step", None):
            return
        self._last_step = step
        if _due(step, self.s.diag_every):
            self._safe(self.diagnostics, trainer, pl_module, "diagnostics")
        if _due(step, self.s.sample_every):
            self._safe(self.samples, trainer, pl_module, "samples")

    @staticmethod
    def _safe(fn, trainer, pl_module, what):
        t0 = time.perf_counter()
        try:
            fn(trainer, pl_module)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"DiffusionMonitor: out of memory during {what}; skipped this time.", flush=True)
        except Exception as e:  # monitoring must never kill training
            print(f"DiffusionMonitor: {what} failed: {type(e).__name__}: {e}", flush=True)
        finally:
            _Overhead.add(time.perf_counter() - t0)

    def _models(self, pl_module):
        self._probe.load_state_dict(_base_unet(pl_module).state_dict())
        models = {"raw": self._probe}
        if getattr(pl_module, "ema", None) is not None:
            models["ema"] = pl_module.ema.shadow.eval()
        return models

    # ---- loss / reconstruction across timesteps, activations, condition influence --

    @torch.no_grad()
    def diagnostics(self, trainer, pl_module):
        t0 = time.perf_counter()
        device = pl_module.device
        sched = pl_module.noise_scheduler
        T = pl_module.hparams.dif_timesteps
        ts = np.unique(np.linspace(0, T - 1, self.s.diag_timesteps).round().astype(int))
        x0 = self.imgs.to(device)
        noise = self.diag_noise.to(device)
        cond = self.cond.to(device) if self.cond is not None else None
        sr = self.sr.to(device) if self.sr is not None else None
        bs = x0.shape[0]
        acp = sched.alphas_cumprod.to(device)

        metrics = {}
        curves = {}
        act_stats = {}
        hooks = []
        for name, mod in self._probe.named_children():
            targets = [(f"{name}.{i}", m) for i, m in enumerate(mod)] if isinstance(mod, torch.nn.ModuleList) else [(name, mod)]
            for label, m in targets:
                hooks.append(m.register_forward_hook(_act_hook(label, act_stats)))

        models = self._models(pl_module)
        try:
            for kind, model in models.items():
                eps_curve, psnr_curve = [], []
                for t in ts:
                    tt = torch.full((bs,), int(t), device=device, dtype=torch.long)
                    xt = sched.add_noise(x0, noise, tt)
                    with _amp(device):
                        eps = model(xt, tt, cond, sr_img=sr).float()
                    eps_mse = F.mse_loss(eps, noise).item()
                    a = acp[t]
                    x0_hat = ((xt - (1 - a).sqrt() * eps) / a.sqrt()).clamp(-1, 1)
                    mse = F.mse_loss(x0_hat, x0).item()
                    psnr = 10 * math.log10(4.0 / max(mse, 1e-12))  # peak-to-peak range is 2
                    eps_curve.append(eps_mse)
                    psnr_curve.append(psnr)
                    metrics[f"diag/eps_mse_{kind}/t{t:04d}"] = eps_mse
                    metrics[f"diag/x0_psnr_{kind}/t{t:04d}"] = psnr
                metrics[f"diag/eps_mse_{kind}/mean"] = float(np.mean(eps_curve))
                curves[kind] = (eps_curve, psnr_curve)
                if kind == "raw":
                    for h in hooks:
                        h.remove()
                    hooks = []
        finally:
            for h in hooks:
                h.remove()

        for label, vals in act_stats.items():
            metrics[f"diag/act_std/{label}"] = float(np.mean(vals["std"]))
            metrics[f"diag/act_absmax/{label}"] = float(np.max(vals["absmax"]))
            metrics[f"diag/act_mean/{label}"] = float(np.mean(vals["mean"]))

        if "ema" in curves:
            metrics["diag/ema_minus_raw_eps_mse"] = float(np.mean(curves["ema"][0]) - np.mean(curves["raw"][0]))

        if cond is not None:
            model = models.get("ema", models["raw"])
            metrics.update(self._condition_influence(pl_module, model, cond, sr, x0, noise, ts, device))

        fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
        for kind, (eps_c, psnr_c) in curves.items():
            axes[0].plot(ts, eps_c, marker="o", label=kind)
            axes[1].plot(ts, psnr_c, marker="o", label=kind)
        axes[0].set(xlabel="timestep t", ylabel="eps MSE", yscale="log", title="noise-prediction error")
        axes[1].set(xlabel="timestep t", ylabel="PSNR of x0 estimate (dB)", title="one-step x0 reconstruction")
        for ax in axes:
            ax.grid(alpha=0.3)
            ax.legend()
        fig.suptitle(f"fixed batch, step {trainer.global_step}")
        fig.tight_layout()

        metrics["perf/diagnostics_s"] = time.perf_counter() - t0
        sink = _Sink(trainer)
        sink.scalars(metrics)
        sink.figure("diag/loss_vs_t", fig)
        sink.flush()

    def _condition_influence(self, pl_module, model, cond, sr, x0, noise, ts, device):
        """How much the noise prediction changes when the condition is dropped (CFG null)
        or, with per_cond_mask, when one property at a time is masked out."""
        sched = pl_module.noise_scheduler
        bs = x0.shape[0]
        per_dim = pl_module.hparams.get("per_cond_mask", False)
        names = self.characteristics or [f"c{i}" for i in range(cond.shape[1])]
        total, per = [], {n: [] for n in names}
        for t in ts[1:-1] if len(ts) > 2 else ts:
            tt = torch.full((bs,), int(t), device=device, dtype=torch.long)
            xt = sched.add_noise(x0, noise, tt)
            with _amp(device):
                e_c = model(xt, tt, cond, sr_img=sr).float()
                drop = torch.ones(bs, dtype=torch.bool, device=device)
                e_u = model(xt, tt, cond, drop_mask=drop, sr_img=sr).float()
                denom = e_c.norm() + 1e-8
                total.append(((e_c - e_u).norm() / denom).item())
                if per_dim:
                    for j, n in enumerate(names):
                        mask = torch.ones_like(cond)
                        mask[:, j] = 0
                        e_m = model(xt, tt, cond, cond_mask=mask, sr_img=sr).float()
                        per[n].append(((e_c - e_m).norm() / denom).item())
        out = {"diag/cond_influence/all": float(np.mean(total))}
        if per_dim:
            for n, v in per.items():
                out[f"diag/cond_influence/{n}"] = float(np.mean(v))
        return out

    # ---- sampling with x0 trajectory --------------------------------------------

    @torch.no_grad()
    def samples(self, trainer, pl_module):
        from diffusers import DDPMScheduler

        t_start = time.perf_counter()
        device = pl_module.device
        models = self._models(pl_module)
        model = models["ema"] if "ema" in models and pl_module.hparams.get("validate_with_ema", True) else models["raw"]

        sched = DDPMScheduler.from_config(pl_module.noise_scheduler.config)
        sched.set_timesteps(self.s.sample_steps)
        timesteps = sched.timesteps
        n_steps = len(timesteps)
        snap_idx = sorted(set(np.linspace(0, n_steps - 1, self.s.x0_snapshots).round().astype(int).tolist()))

        n = self.s.n_samples
        x = self.sample_noise.to(device)
        cond = self.cond[:n].to(device) if self.cond is not None else None
        sr = self.sr[:n].to(device) if self.sr is not None else None
        w = self.s.cfg_scale
        gen = torch.Generator(device=device).manual_seed(4321)  # same DDPM noise each time

        snaps = []  # (t, x0_hat numpy)
        for i, t in enumerate(timesteps):
            t_int = int(t)
            tt = torch.full((n,), t_int, device=device, dtype=torch.long)
            with _amp(device):
                if cond is not None and w != 0:
                    drop = torch.cat([torch.zeros(n, dtype=torch.bool, device=device), torch.ones(n, dtype=torch.bool, device=device)])
                    e = model(
                        torch.cat([x, x]), torch.cat([tt, tt]), torch.cat([cond, cond]),
                        drop_mask=drop, sr_img=torch.cat([sr, sr]) if sr is not None else None,
                    ).float()
                    e_c, e_u = e.chunk(2)
                    eps = (1 + w) * e_c - w * e_u
                else:
                    eps = model(x, tt, cond, sr_img=sr).float()
            out = sched.step(eps, t_int, x, generator=gen)
            if i in snap_idx:
                snaps.append((t_int, out.pred_original_sample.float().cpu().numpy()[:, 0]))
            x = out.prev_sample
        final = x.float().cpu().numpy()[:, 0]
        gen_s = time.perf_counter() - t_start

        sink = _Sink(trainer)
        step = trainer.global_step

        # final samples: central slices along the three axes
        sink.image("samples/generated_slices", _slice_grid(final), f"step {step}; rows: samples; cols: xy, xz, yz")

        # x0 prediction along the trajectory (central xy slice of each sample)
        sink.figure("samples/x0_trajectory", _trajectory_figure(snaps, step))

        # x0 histograms at each recorded denoising step, overlaid, vs the real data
        sink.figure("samples/x0_hist_overlay", _hist_overlay_figure(snaps, self.real_hist, self.hist_edges, step))
        metrics = {}
        for k, (t, x0h) in enumerate(snaps):
            sink.histogram(f"samples/x0_hist/k{k:02d}_t{t:04d}", x0h, range=HIST_RANGE)
            metrics[f"samples/x0_w1_vs_real/k{k:02d}_t{t:04d}"] = _wasserstein_1d(x0h, self.real_values)
        sink.histogram("samples/final_hist", final, range=HIST_RANGE)

        metrics.update(
            {
                "samples/w1_vs_real": _wasserstein_1d(final, self.real_values),
                "samples/mean": float(final.mean()),
                "samples/std": float(final.std()),
                "samples/real_mean": float(self.real_values.mean()),
                "samples/real_std": float(self.real_values.std()),
                "samples/frac_out_of_range": float((np.abs(final) > 1).mean()),
                "perf/sampling_s": gen_s,
            }
        )
        sink.scalars(metrics)
        sink.flush()

        # keep the volumes next to the TensorBoard logs for later inspection
        out_dir = os.path.join(os.path.expanduser(trainer.loggers[0].log_dir), "monitor_samples")
        os.makedirs(out_dir, exist_ok=True)
        vol8 = ((np.clip(final, -1, 1) + 1) * 127.5).astype(np.uint8)
        np.save(os.path.join(out_dir, f"samples_step{step:07d}.npy"), vol8)


def _act_hook(label, store):
    def hook(module, inputs, output):
        if isinstance(output, (tuple, list)):
            output = output[0]
        o = output.detach().float()
        d = store.setdefault(label, {"std": [], "absmax": [], "mean": []})
        d["std"].append(o.std().item())
        d["absmax"].append(o.abs().max().item())
        d["mean"].append(o.mean().item())

    return hook


def _slice_grid(vols: np.ndarray, gap: int = 2) -> np.ndarray:
    """vols: (N, D, H, W) -> one image, rows = volumes, columns = central xy / xz / yz."""
    rows = []
    for v in vols:
        d, h, w = v.shape
        sl = [v[d // 2], v[:, h // 2, :], v[:, :, w // 2]]
        size = max(max(s.shape) for s in sl)
        padded = []
        for s in sl:
            p = np.full((size, size), -1.0, dtype=np.float32)
            p[: s.shape[0], : s.shape[1]] = s
            padded.append(p)
            padded.append(np.full((size, gap), 1.0, dtype=np.float32))
        rows.append(np.concatenate(padded[:-1], axis=1))
        rows.append(np.full((gap, rows[-1].shape[1]), 1.0, dtype=np.float32))
    return np.concatenate(rows[:-1], axis=0)


def _trajectory_figure(snaps, step):
    n_vol = snaps[0][1].shape[0]
    fig, axes = plt.subplots(n_vol, len(snaps), figsize=(1.6 * len(snaps), 1.6 * n_vol), squeeze=False)
    for j, (t, x0h) in enumerate(snaps):
        for i in range(n_vol):
            v = x0h[i]
            axes[i, j].imshow(v[v.shape[0] // 2], cmap="gray", vmin=-1, vmax=1)
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
            if i == 0:
                axes[i, j].set_title(f"t={t}", fontsize=8)
    fig.suptitle(f"x0 prediction while denoising (step {step})", fontsize=10)
    fig.tight_layout()
    return fig


def _hist_overlay_figure(snaps, real_hist, edges, step):
    centers = 0.5 * (edges[:-1] + edges[1:])
    fig, ax = plt.subplots(figsize=(7, 4))
    cmap = plt.get_cmap("viridis")
    for k, (t, x0h) in enumerate(snaps):
        h, _ = _hist_np(x0h)
        ax.plot(centers, h, color=cmap(k / max(1, len(snaps) - 1)), lw=1.2, label=f"t={t}")
    ax.plot(centers, real_hist, color="black", ls="--", lw=2, label="real data")
    ax.set(xlabel="intensity (scaled to [-1, 1])", ylabel="fraction of voxels",
           title=f"x0 prediction histogram per denoising step (step {step})")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------------------
# Alerts (W&B emails / Slack, depending on your W&B notification settings)
# --------------------------------------------------------------------------------------


class WandbAlerts(Callback):
    def __init__(self, settings: MonitorSettings):
        self.s = settings
        self._nan_sent = False

    @staticmethod
    def _alert(title, text, level="INFO"):
        if wandb is None or wandb.run is None:
            return
        try:
            wandb.alert(title=title, text=text, level=getattr(wandb.AlertLevel, level))
        except Exception as e:
            print(f"wandb alert failed: {e}", flush=True)

    def _run_label(self, trainer):
        return wandb.run.name if wandb is not None and wandb.run is not None else "run"

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if self._nan_sent or not trainer.is_global_zero:
            return
        if not _due(trainer.global_step, self.s.perf_every):
            return
        loss = outputs["loss"] if isinstance(outputs, dict) else outputs
        if loss is not None and not torch.isfinite(loss).all():
            self._nan_sent = True
            self._alert(f"{self._run_label(trainer)}: loss is {loss.item()}",
                        f"Non-finite loss at step {trainer.global_step} on {socket.gethostname()}.",
                        "ERROR")

    @rank_zero_only
    def on_train_end(self, trainer, pl_module):
        self._alert(f"{self._run_label(trainer)}: training finished",
                    f"Stopped at step {trainer.global_step}, epoch {trainer.current_epoch}.")

    @rank_zero_only
    def on_exception(self, trainer, pl_module, exception):
        self._alert(f"{self._run_label(trainer)}: crashed",
                    f"{type(exception).__name__}: {exception} (step {trainer.global_step}, "
                    f"host {socket.gethostname()})", "ERROR")
