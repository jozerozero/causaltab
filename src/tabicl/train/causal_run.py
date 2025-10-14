from __future__ import annotations

import os
import timeit
import warnings
import functools
from contextlib import nullcontext

import math
import numpy as np

import torch
from torch import nn
from torch import optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.multiprocessing import set_start_method
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group

from tqdm import tqdm
import wandb

from tabicl import CausalTabICL
from tabicl.prior.temporal_prior import TemporalCausalPriorDataset
from tabicl.train.optim import get_scheduler
from tabicl.train.train_config import build_parser

warnings.filterwarnings(
    "ignore", message=".*The PyTorch API of nested tensors is in prototype stage.*", category=UserWarning
)


class Timer:
    """Context manager for timing code execution."""

    def __enter__(self):
        self.start_time = timeit.default_timer()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.elapsed = timeit.default_timer() - self.start_time
        return False


def ddp_cleanup(func):
    """Decorator to clean up DDP process group after method execution."""

    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        try:
            return func(self, *args, **kwargs)
        finally:
            if self.ddp:
                destroy_process_group()

    return wrapper


class Trainer:
    """Training pipeline for `CausalTabICL` on temporal causal priors."""

    def __init__(self, config):
        self.config = config
        self.configure_ddp()
        self.configure_wandb()
        self.build_model()
        self.configure_prior()
        self.configure_optimizer()
        self.configure_amp()
        self.load_checkpoint()

    def configure_ddp(self):
        """Set up distributed training and device configuration."""
        self.ddp = int(os.environ.get("RANK", -1)) != -1

        if self.ddp:
            init_process_group(backend="nccl")
            self.ddp_rank = int(os.environ["RANK"])
            self.ddp_local_rank = int(os.environ["LOCAL_RANK"])
            self.ddp_world_size = int(os.environ["WORLD_SIZE"])
            self.master_process = self.ddp_rank == 0
            self.config.device = f"cuda:{self.ddp_local_rank}"
            torch.cuda.set_device(self.config.device)

            original_batch_size = self.config.batch_size
            self.config.batch_size = math.ceil(original_batch_size / self.ddp_world_size)

            if self.master_process:
                print(f"DDP training with {self.ddp_world_size} processes")
                if original_batch_size % self.ddp_world_size == 0:
                    print(f"Per-GPU batch size: {self.config.batch_size}")
                else:
                    print(
                        f"Original batch size ({original_batch_size}) cannot be divided by world size ({self.ddp_world_size}).\n"
                        f"Use ceiling division for per-GPU batch size: {self.config.batch_size}.\n"
                        f"Effective batch size is {self.config.batch_size * self.ddp_world_size}.\n"
                    )
        else:
            self.master_process = True
            self.ddp_rank = 0
            self.ddp_world_size = 1
            self.ddp_local_rank = 0
            print("No DDP training")

        self.curr_step = 0

        seed_offset = self.ddp_rank if self.ddp else 0
        np.random.seed(self.config.np_seed + seed_offset)
        torch.manual_seed(self.config.torch_seed + seed_offset)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    def configure_wandb(self):
        """Initialise Weights & Biases logging if enabled."""
        if self.config.wandb_log and self.master_process:
            id_path = os.path.join(self.config.checkpoint_dir, "wand_id.txt")
            if self.config.wandb_id is None and os.path.exists(id_path):
                with open(id_path, "r") as f:
                    self.config.wandb_id = f.read().strip()

            self.wandb_run = wandb.init(
                dir=self.config.wandb_dir,
                project=self.config.wandb_project,
                name=self.config.wandb_name,
                id=self.config.wandb_id,
                config=self.config,
                resume="allow",
                mode=self.config.wandb_mode,
            )

            with open(id_path, "w") as f:
                f.write(self.wandb_run.id)
        else:
            self.wandb_run = None

    def build_model(self):
        """Instantiate `CausalTabICL`."""
        self.model_config = {
            "max_nodes": self.config.max_features,
            "embed_dim": self.config.embed_dim,
            "col_num_blocks": self.config.col_num_blocks,
            "col_nhead": self.config.col_nhead,
            "col_num_inds": self.config.col_num_inds,
            "row_num_blocks": self.config.row_num_blocks,
            "row_nhead": self.config.row_nhead,
            "row_num_cls": self.config.row_num_cls,
            "row_rope_base": self.config.row_rope_base,
            "icl_num_blocks": self.config.icl_num_blocks,
            "icl_nhead": self.config.icl_nhead,
            "ff_factor": self.config.ff_factor,
            "dropout": self.config.dropout,
            "activation": self.config.activation,
            "norm_first": self.config.norm_first,
        }

        model = CausalTabICL(**self.model_config).to(device=self.config.device)

        if self.master_process:
            num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"Model has {num_params} parameters.")

        if self.config.freeze_col:
            model.col_embedder.eval()
            for param in model.col_embedder.parameters():
                param.requires_grad = False

        if self.config.freeze_row:
            model.row_interactor.eval()
            for param in model.row_interactor.parameters():
                param.requires_grad = False

        if self.config.freeze_icl:
            model.icl_predictor.eval()
            for param in model.icl_predictor.parameters():
                param.requires_grad = False

        if self.config.model_compile:
            model = torch.compile(model, dynamic=True)
            if self.master_process:
                print("Model compiled successfully.")

        if self.ddp:
            self.model = DDP(model, device_ids=[self.ddp_local_rank], broadcast_buffers=False)
            self.raw_model = self.model.module
        else:
            self.model = model
            self.raw_model = model

    def configure_prior(self):
        """Set up temporal causal dataset generator."""
        dataset = TemporalCausalPriorDataset(
            batch_size=self.config.batch_size,
            batch_size_per_gp=self.config.batch_size_per_gp,
            min_features=self.config.min_features,
            max_features=self.config.max_features,
            min_seq_len=self.config.min_seq_len,
            max_seq_len=self.config.max_seq_len,
            log_seq_len=self.config.log_seq_len,
            seq_len_per_gp=self.config.seq_len_per_gp,
            min_train_size=self.config.min_train_size,
            max_train_size=self.config.max_train_size,
            edge_prob=getattr(self.config, "edge_prob", 0.3),
            min_noise_scale=getattr(self.config, "min_noise_scale", 0.01),
            max_noise_scale=getattr(self.config, "max_noise_scale", 0.5),
            nonlinearity=getattr(self.config, "nonlinearity", "leaky_relu"),
            neg_slope=getattr(self.config, "neg_slope", 0.2),
            device=self.config.prior_device,
        )

        if self.master_process:
            print(dataset)

        self.dataloader = DataLoader(
            dataset,
            batch_size=None,
            shuffle=False,
            num_workers=1,
            prefetch_factor=4,
            pin_memory=True if self.config.prior_device == "cpu" else False,
            pin_memory_device=self.config.device if self.config.prior_device == "cpu" else "",
        )

    def configure_optimizer(self):
        """Initialise optimizer and scheduler."""
        self.optimizer = optim.AdamW(
            params=self.raw_model.parameters(), lr=self.config.lr, weight_decay=self.config.weight_decay
        )
        self.scheduler = get_scheduler(config=self.config, optimizer=self.optimizer)

    def configure_amp(self):
        """Configure automatic mixed precision."""
        self.amp = self.config.amp and "cuda" in self.config.device
        self.scaler = torch.GradScaler("cuda", enabled=self.amp)
        if self.amp:
            if self.master_process:
                print("Automatic Mixed Precision is enabled.")
            dtype = torch.float16 if self.config.dtype == "float16" else torch.float32
            self.amp_ctx = torch.autocast(device_type="cuda", dtype=dtype)
        else:
            self.amp_ctx = nullcontext()

    def get_latest_checkpoint(self):
        """Locate latest checkpoint if present."""
        ckpt_dir = self.config.checkpoint_dir
        if not os.path.isdir(ckpt_dir):
            return None

        checkpoints = [f for f in os.listdir(ckpt_dir) if f.startswith("step-") and f.endswith(".ckpt")]
        if not checkpoints:
            return None

        try:
            latest_checkpoint = sorted(checkpoints, key=lambda x: int(x.split("-")[1].split(".")[0]))[-1]
            return os.path.join(ckpt_dir, latest_checkpoint)
        except Exception as exc:
            print(f"Error parsing checkpoint filenames: {exc}")
            return None

    def load_checkpoint(self):
        """Restore model state from checkpoint if available."""
        checkpoint_path = getattr(self.config, "checkpoint_path", None)
        if checkpoint_path is None and getattr(self.config, "checkpoint_dir", None):
            checkpoint_path = self.get_latest_checkpoint()

        if checkpoint_path is None or not os.path.exists(checkpoint_path):
            print("No checkpoint found, starting from scratch.")
            return

        print(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.config.device, weights_only=True)

        if "state_dict" not in checkpoint:
            raise ValueError("Checkpoint does not contain model state")

        self.raw_model.load_state_dict(checkpoint["state_dict"])

        if getattr(self.config, "only_load_model", False):
            print("Only loading model weights")
            return

        self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state"])
        self.curr_step = checkpoint["curr_step"]
        print(f"Resuming training at step {self.curr_step}")

    def save_checkpoint(self, name: str):
        """Persist model and optimizer state."""
        os.makedirs(self.config.checkpoint_dir, exist_ok=True)
        checkpoint_path = os.path.join(self.config.checkpoint_dir, name)
        checkpoint = {
            "config": self.model_config,
            "state_dict": self.raw_model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
            "curr_step": self.curr_step,
        }
        torch.save(checkpoint, checkpoint_path)

    def manage_checkpoint(self):
        """Prune temporary checkpoints beyond retention limit."""
        ckpt_dir = self.config.checkpoint_dir
        limit = self.config.max_checkpoints
        checkpoints = [f for f in os.listdir(ckpt_dir) if f.startswith("step-") and f.endswith(".ckpt")]

        temp = []
        for ckpt in checkpoints:
            try:
                step = int(ckpt.split("-")[1].split(".")[0])
                if step % self.config.save_perm_every != 0:
                    temp.append((step, ckpt))
            except Exception:
                continue

        temp.sort(key=lambda x: x[0])
        excess = len(temp) - limit
        if excess > 0:
            for _, ckpt_name in temp[:excess]:
                try:
                    os.remove(os.path.join(ckpt_dir, ckpt_name))
                except Exception as exc:
                    print(f"Error removing checkpoint {ckpt_name}: {exc}")

    @ddp_cleanup
    def train(self):
        """Execute training loop."""
        if self.master_process:
            step_progress = tqdm(range(self.curr_step, self.config.max_steps), desc="Step", leave=True)
        else:
            step_progress = range(self.curr_step, self.config.max_steps)

        dataloader = iter(self.dataloader)
        for step in step_progress:
            with Timer() as prior_timer:
                batch = next(dataloader)
            prior_time = prior_timer.elapsed

            with Timer() as train_timer:
                results = self.run_batch(batch)
            train_time = train_timer.elapsed

            torch.cuda.empty_cache()
            self.curr_step = step + 1

            if self.master_process:
                results.update({"prior_time": prior_time, "train_time": train_time})
                step_progress.set_postfix(**{k: round(v, 3) if isinstance(v, float) else v for k, v in results.items()})

                is_temp = self.curr_step % self.config.save_temp_every == 0
                is_perm = self.curr_step % self.config.save_perm_every == 0
                if is_temp or is_perm:
                    ckpt_name = f"step-{self.curr_step}.ckpt"
                    self.save_checkpoint(ckpt_name)
                    if is_temp and not is_perm and self.config.max_checkpoints > 0:
                        self.manage_checkpoint()

            if self.wandb_run is not None:
                results["lr"] = self.scheduler.get_last_lr()[0]
                wandb.log(results, step=self.curr_step)

    def validate_micro_batch(self, micro_seq_len, micro_train_size):
        """Ensure consistent sequence length and train size within micro batch."""
        if len(torch.unique(micro_seq_len)) > 1:
            raise ValueError("All datasets in the micro batch must share the same sequence length.")
        if len(torch.unique(micro_train_size)) > 1:
            raise ValueError("All datasets in the micro batch must share the same training size.")
        return micro_seq_len[0].item(), micro_train_size[0].item()

    def align_micro_batch(self, micro_X, micro_y, micro_d, seq_len):
        """Trim tensors to validated sequence length."""
        if micro_X.shape[1] > seq_len:
            micro_X = micro_X[:, :seq_len]
        if micro_y.shape[1] > seq_len:
            micro_y = micro_y[:, :seq_len]
        max_features = micro_d.max().item()
        if micro_X.shape[-1] > max_features:
            micro_X = micro_X[..., :max_features]
        return micro_X, micro_y

    def _edge_mask(self, node_counts: torch.Tensor, test_size: int) -> torch.Tensor:
        """Create mask for valid edges given node counts."""
        max_nodes = self.raw_model.max_nodes
        device = node_counts.device
        node_idx = torch.arange(max_nodes, device=device)
        valid = node_idx.unsqueeze(0) < node_counts.unsqueeze(1)
        mask = valid.unsqueeze(-1) & valid.unsqueeze(1)  # (B, N, N)
        mask = mask.unsqueeze(1).expand(node_counts.size(0), test_size, max_nodes, max_nodes)
        return mask.float()

    def run_micro_batch(self, micro_batch, micro_batch_idx, num_micro_batches):
        """Process a micro batch during gradient accumulation."""
        micro_X, micro_y, micro_d, micro_seq_len, micro_train_size = micro_batch
        seq_len, train_size = self.validate_micro_batch(micro_seq_len, micro_train_size)
        micro_X, micro_y = self.align_micro_batch(micro_X, micro_y, micro_d, seq_len)

        micro_X = micro_X.to(self.config.device)
        micro_y = micro_y.to(self.config.device)
        micro_d = micro_d.to(self.config.device)

        y_train = micro_y[:, :train_size]
        y_test = micro_y[:, train_size:]

        node_counts = (micro_d // 2).clamp(min=1, max=self.raw_model.max_nodes)
        max_nodes = self.raw_model.max_nodes
        y_test = y_test.view(y_test.size(0), y_test.size(1), max_nodes, max_nodes)
        mask = self._edge_mask(node_counts, y_test.size(1))

        if self.ddp:
            self.model.require_backward_grad_sync = micro_batch_idx == num_micro_batches - 1

        with self.amp_ctx:
            pred = self.model(micro_X, y_train, micro_d)  # (B, test_size, N, N)
            loss_map = F.binary_cross_entropy_with_logits(pred, y_test, reduction="none")
            loss = (loss_map * mask).sum() / mask.sum().clamp_min(1.0)

        scaled_loss = loss / num_micro_batches
        self.scaler.scale(scaled_loss).backward()

        with torch.no_grad():
            micro_results = {}
            micro_results["bce"] = scaled_loss.item()
            probs = torch.sigmoid(pred)
            preds = (probs > 0.5).float()
            accuracy = ((preds == y_test) * mask).sum() / mask.sum().clamp_min(1.0)
            micro_results["edge_acc"] = accuracy.item() / num_micro_batches

        return micro_results

    def run_batch(self, batch):
        """Train on a full batch by accumulating gradients over micro batches."""
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        batch = [t.to_padded_tensor(padding=0.0) if getattr(t, "is_nested", False) and t.is_nested else t for t in batch]

        num_micro_batches = math.ceil(self.config.batch_size / self.config.micro_batch_size)
        micro_batches = [torch.split(t, self.config.micro_batch_size, dim=0) for t in batch]
        micro_batches = list(zip(*micro_batches))

        results = {"bce": 0.0, "edge_acc": 0.0}
        failed = 0

        for idx, micro_batch in enumerate(micro_batches):
            try:
                micro_results = self.run_micro_batch(micro_batch, idx, num_micro_batches)
                for key, value in micro_results.items():
                    results[key] += value
            except torch.cuda.OutOfMemoryError:
                print(
                    f"Warning: OOM error in micro-batch {idx + 1}/{num_micro_batches} at step {self.curr_step}. Skipping."
                )
                torch.cuda.empty_cache()
                failed += 1
                continue

        if failed / max(1, num_micro_batches) > 0.1:
            raise RuntimeError(
                f"More than 10% of micro-batches failed due to OOM at step {self.curr_step}. "
                "Reduce batch size or model complexity."
            )

        if self.config.gradient_clipping > 0:
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clipping)

        self.scaler.step(self.optimizer)
        self.scaler.update()

        self.optimizer.zero_grad(set_to_none=True)
        self.scheduler.step()

        return results


if __name__ == "__main__":
    parser = build_parser()
    parser.add_argument("--edge_prob", type=float, default=0.3, help="Edge probability for the causal graph prior.")
    parser.add_argument(
        "--min_noise_scale", type=float, default=0.01, help="Minimum noise scale for temporal causal data generation."
    )
    parser.add_argument(
        "--max_noise_scale", type=float, default=0.5, help="Maximum noise scale for temporal causal data generation."
    )
    parser.add_argument(
        "--nonlinearity",
        type=str,
        default="leaky_relu",
        help="Non-linearity applied in the temporal prior (leaky_relu, tanh, sigmoid, sin, cos, identity).",
    )
    parser.add_argument("--neg_slope", type=float, default=0.2, help="Negative slope used by the leaky ReLU prior.")

    config = parser.parse_args()

    try:
        set_start_method("spawn")
    except RuntimeError:
        pass

    trainer = Trainer(config)
    trainer.train()
