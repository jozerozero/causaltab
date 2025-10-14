"""
Temporal Granger-causal dataset generation.

This module produces supervised datasets for time-series Granger causality
discovery. It mirrors the batching semantics of :mod:`tabicl.prior.dataset`,
including per-group sequence-length sampling and distributed-friendly batching.
Each dataset is defined by a binary lag-1 causal graph together with a
non-linear autoregressive sequence. The observations are converted to pairs
``[x_{t-1}, x_t]`` so downstream models can learn to predict the underlying
adjacency matrix.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple
import pdb

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nested import nested_tensor
from torch.utils.data import IterableDataset

from .dataset import DisablePrinting, Prior


@dataclass(frozen=True)
class TemporalPriorParams:
    """
    Configuration for generating a single dataset.

    Attributes
    ----------
    seq_len : int
        Number of observation pairs to generate for the dataset.
    train_size : int
        Number of pairs reserved for training splits.
    num_features : int
        Number of variables in the dataset.
    noise_scale : float
        Standard deviation of the additive noise.
    device : torch.device
        Device on which tensors should be created.
    """

    seq_len: int
    train_size: int
    num_features: int
    noise_scale: float
    device: torch.device


def adjacency_to_dense_vector(
    adjacency: Tensor, max_features: int, pad: bool = True, repeat: int | None = None
) -> Tensor:
    """
    Convert a square adjacency matrix to a flattened dense vector with optional padding.

    Parameters
    ----------
    adjacency : Tensor
        Square adjacency matrix of shape ``(d, d)``.
    max_features : int
        Maximum feature dimension used for padding.
    pad : bool, default=True
        If True, pad the vector to length ``max_features²``; otherwise return the unpadded vector.

    repeat : int, optional
        If provided, repeats the flattened (and optionally padded) vector along a new
        leading dimension ``repeat`` times, yielding shape ``(repeat, dim)``.

    Returns
    -------
    Tensor
        Flattened vector. Length is ``max_features²`` when ``pad`` is True, otherwise ``d²``.
        If ``repeat`` is specified, returns a tensor of shape ``(repeat, dim)``.
    """
    d = adjacency.size(0)
    if d > max_features:
        raise ValueError(f"adjacency dimension {d} exceeds max_features {max_features}")
    flat = adjacency.reshape(-1).to(torch.float32)
    vec = flat
    if pad:
        vec = torch.zeros(max_features * max_features, device=adjacency.device, dtype=torch.float32)
        vec[: d * d] = flat
    if repeat is not None:
        vec = vec.unsqueeze(0).repeat(repeat, 1)
    return vec


def dense_vector_to_adjacency(vector: Tensor, num_features: int, max_features: int) -> Tensor:
    """
    Convert a flattened dense vector with padding back to a square adjacency matrix.

    Parameters
    ----------
    vector : Tensor
        Flattened adjacency of length ``max_features²``.
    num_features : int
        Number of active features to recover (original ``d``).
    max_features : int
        Maximum feature dimension used for padding.

    Returns
    -------
    Tensor
        Square adjacency matrix of shape ``(num_features, num_features)``.
    """
    vec_len = vector.numel()
    if vec_len not in {num_features * num_features, max_features * max_features}:
        raise ValueError(
            f"Vector length {vec_len} is invalid for num_features={num_features} and max_features={max_features}."
        )
    if num_features > max_features:
        raise ValueError("num_features cannot exceed max_features.")
    matrix = vector[: num_features * num_features].reshape(num_features, num_features)
    return matrix.to(torch.float32)


class TemporalCausalPrior(Prior):
    """
    Generates supervised Granger-causal datasets with a single time lag (lag-1).

    The generation pipeline mirrors :class:`SCMPrior` by first sampling grouped
    hyperparameters and then materialising datasets with consistent metadata.
    Each dataset is produced by:
    1. Sampling a binary adjacency matrix that guarantees every target receives
       at least one parent from the previous time-step.
    2. Drawing transition weights aligned with the adjacency.
    3. Producing triads of length-3 sequences via a non-linear autoregressive
       process and converting the last two timesteps into observation pairs.
    4. Padding the flattened adjacency to ``max_features²`` for downstream use.

    Parameters
    ----------
    batch_size : int, default=256
        Total number of datasets to generate per batch.
    batch_size_per_gp : int, default=4
        Number of datasets per group sharing similar characteristics.
    batch_size_per_subgp : int, optional
        Number of datasets per subgroup with tightly shared sampled
        hyperparameters. Defaults to ``batch_size_per_gp``.
    min_features : int, default=2
        Minimum number of variables allowed in a dataset.
    max_features : int, default=100
        Maximum number of variables allowed in a dataset.
    min_seq_len : int, optional
        Minimum number of pairs per dataset. If ``None``, uses
        ``max(512, 2 * max_features)``.
    max_seq_len : int, default=1024
        Maximum number of pairs per dataset.
    log_seq_len : bool, default=False
        If True, sample sequence length from a log-uniform distribution.
    seq_len_per_gp : bool, default=False
        If True, sample sequence length independently for each group.
    min_train_size : float, default=0.6
        Lower bound (ratio) for the train/test split over the number of pairs.
    max_train_size : float, default=0.8
        Upper bound (ratio) for the train/test split over the number of pairs.
    edge_prob : float, default=0.3
        Probability of assigning an edge between any parent-child pair.
    min_noise_scale : float, default=0.01
        Minimum standard deviation of the additive noise.
    max_noise_scale : float, default=0.5
        Maximum standard deviation of the additive noise.
    nonlinearity : str, default="leaky_relu"
        Element-wise activation applied after linear transitions. Supported values:
        ``"leaky_relu"``, ``"tanh"``, ``"sigmoid"``, ``"sin"``, ``"cos"``, ``"identity"``.
    neg_slope : float, default=0.2
        Negative slope parameter used by the leaky-ReLU non-linearity.
    device : str, default="cpu"
        Computation device (``'cpu'`` or ``'cuda'``).
    """

    def __init__(
        self,
        batch_size: int = 256,
        batch_size_per_gp: int = 4,
        batch_size_per_subgp: Optional[int] = None,
        min_features: int = 2,
        max_features: int = 100,
        min_seq_len: Optional[int] = None,
        max_seq_len: int = 1024,
        log_seq_len: bool = False,
        seq_len_per_gp: bool = False,
        min_train_size: float = 0.6,
        max_train_size: float = 0.8,
        edge_prob: float = 0.3,
        min_noise_scale: float = 0.01,
        max_noise_scale: float = 0.5,
        nonlinearity: str = "leaky_relu",
        neg_slope: float = 0.2,
        device: str = "cpu",
    ):
        assert 0 < edge_prob < 1, "edge_prob must lie in (0, 1)"
        assert 0.0 < min_noise_scale <= max_noise_scale, "noise scales must satisfy 0 < min <= max"
        assert nonlinearity in {"leaky_relu", "tanh", "sigmoid", "sin", "cos", "identity"}, (
            "nonlinearity must be one of "
            "{'leaky_relu', 'tanh', 'sigmoid', 'sin', 'cos', 'identity'}"
        )
        # dangerous
        required_min_len = max(512, 2 * max_features)
        if min_seq_len is None:
            min_seq_len = required_min_len
        else:
            min_seq_len = max(min_seq_len, required_min_len)
        max_seq_len = max(max_seq_len, min_seq_len)

        super().__init__(
            batch_size=batch_size,
            min_features=min_features,
            max_features=max_features,
            max_classes=2,
            min_seq_len=min_seq_len,
            max_seq_len=max_seq_len,
            log_seq_len=log_seq_len,
            min_train_size=min_train_size,
            max_train_size=max_train_size,
        )

        self.batch_size_per_gp = batch_size_per_gp
        self.batch_size_per_subgp = batch_size_per_subgp or batch_size_per_gp
        self.seq_len_per_gp = seq_len_per_gp
        self.edge_prob = edge_prob
        self.min_noise_scale = min_noise_scale
        self.max_noise_scale = max_noise_scale
        self.nonlinearity = nonlinearity
        self.neg_slope = neg_slope
        self.device = torch.device(device)

    # ------------------------------------------------------------------ helpers
    def _sample_sequence_length(self) -> int:
        """
        Sample a valid number of observation pairs for a dataset.

        Returns
        -------
        int
            Sequence length (number of pairs) respecting configured bounds.
        """
        if self.min_seq_len == self.max_seq_len:
            return self.min_seq_len
        seq_len = self.sample_seq_len(
            self.min_seq_len, self.max_seq_len, log=self.log_seq_len, replay_small=self.replay_small
        )
        return max(seq_len, self.min_seq_len)

    def _sample_train_size_pairs(self, pair_len: int) -> int:
        """
        Sample a train/test split index for a given number of consecutive pairs.

        Parameters
        ----------
        pair_len : int
            Total number of pair examples in the dataset.

        Returns
        -------
        int
            Index at which to split the pairs into train and test segments.
        """
        train_size = int(self.sample_train_size(self.min_train_size, self.max_train_size, pair_len))
        return max(1, min(pair_len - 1, train_size))

    def _sample_noise_scale(self) -> float:
        """
        Uniformly sample a noise scale between the configured minimum and maximum.

        Returns
        -------
        float
            Sampled standard deviation for the additive noise term.
        """
        if self.min_noise_scale == self.max_noise_scale:
            return self.min_noise_scale
        return float(np.random.uniform(self.min_noise_scale, self.max_noise_scale))

    def _ensure_valid_feature_range(self, seq_len: int) -> int:
        """
        Compute the maximum allowed feature count for the given sequence length.

        Parameters
        ----------
        seq_len : int
            Number of pair examples planned for the dataset.

        Returns
        -------
        int
            Upper bound on the number of features compatible with ``seq_len``.
        """
        max_allowed = min(self.max_features, seq_len // 2)
        return max(self.min_features, max_allowed)

    def _sample_num_features(self, seq_len: int) -> int:
        """
        Sample a feature count compatible with the current sequence length.

        Parameters
        ----------
        seq_len : int
            Number of pair examples planned for the dataset.

        Returns
        -------
        int
            Sampled number of features.
        """
        max_allowed = self._ensure_valid_feature_range(seq_len)
        if self.min_features == max_allowed:
            return self.min_features
        return int(np.random.randint(self.min_features, max_allowed + 1))

    def _sample_adjacency(self, d: int, device: torch.device) -> Tensor:
        """
        Sample a binary lag-1 adjacency matrix ensuring every target has at least one parent.

        Parameters
        ----------
        d : int
            Number of variables.
        device : torch.device
            Device on which to allocate the matrix.

        Returns
        -------
        Tensor
            Binary adjacency matrix of shape ``(d, d)``.
        """
        mask = torch.bernoulli(torch.full((d, d), self.edge_prob, device=device))
        mask.fill_diagonal_(0.0)
        # Ensure every target has at least one parent
        for j in range(d):
            if mask[:, j].sum() == 0:
                i = torch.randint(0, d, (1,), device=device).item()
                while i == j:
                    i = torch.randint(0, d, (1,), device=device).item()
                mask[i, j] = 1.0
        return mask

    def _sample_transition(self, adjacency: Tensor) -> Tensor:
        """
        Sample real-valued transition weights compatible with ``adjacency``.

        Parameters
        ----------
        adjacency : Tensor
            Binary matrix describing allowed parent→child edges.

        Returns
        -------
        Tensor
            Real-valued weight matrix with unit column norms.
        """
        d = adjacency.size(0)
        weights = torch.randn((d, d), device=adjacency.device)
        weights = weights * adjacency
        # Normalise columns to keep dynamics stable
        col_norms = torch.norm(weights, dim=0, keepdim=True).clamp_min(1e-6)
        weights = weights / col_norms
        return weights

    def _apply_nonlinearity(self, tensor: Tensor) -> Tensor:
        """
        Apply the configured non-linear activation function.

        Parameters
        ----------
        tensor : Tensor
            Input tensor to transform.

        Returns
        -------
        Tensor
            Activated tensor according to ``self.nonlinearity``.
        """
        if self.nonlinearity == "leaky_relu":
            return F.leaky_relu(tensor, negative_slope=self.neg_slope)
        if self.nonlinearity == "tanh":
            return torch.tanh(tensor)
        if self.nonlinearity == "sigmoid":
            return torch.sigmoid(tensor)
        if self.nonlinearity == "sin":
            return torch.sin(tensor)
        if self.nonlinearity == "cos":
            return torch.cos(tensor)
        if self.nonlinearity == "identity":
            return tensor
        raise RuntimeError(f"Unsupported nonlinearity: {self.nonlinearity}")

    def _initial_state(self, d: int, device: torch.device, num_samples: int = 1) -> Tensor:
        """
        Draw and standardise the initial observation used to seed the process.

        Parameters
        ----------
        d : int
            Number of variables.
        device : torch.device
            Device on which to place the tensor.
        num_samples : int, default=1
            Number of independent initial observations to generate.

        Returns
        -------
        Tensor
            Tensor of shape ``(num_samples, d)`` with zero mean and unit variance per dimension.
        """
        init = torch.randn(num_samples, d, device=device)
        init = init - init.mean(dim=0, keepdim=True)
        init = init / (init.std(dim=0, unbiased=False, keepdim=True) + 1e-6)
        if num_samples == 1:
            return init.squeeze(0)
        return init

    # ---------------------------------------------------------------- generation
    def _build_param_list(self, batch_size: int) -> List[TemporalPriorParams]:
        """
        Construct dataset-specific parameter sets following the group/subgroup sampling scheme.

        Parameters
        ----------
        batch_size : int
            Number of datasets requested in the upcoming batch.

        Returns
        -------
        list[TemporalPriorParams]
            Parameter objects describing each dataset to generate.
        """
        # pdb.set_trace()
        params: List[TemporalPriorParams] = []

        size_per_gp = min(self.batch_size_per_gp, batch_size)
        num_gps = math.ceil(batch_size / size_per_gp)
        size_per_subgp = min(self.batch_size_per_subgp, size_per_gp)

        global_seq_len = None
        global_train_size = None
        if not self.seq_len_per_gp:
            global_seq_len = self._sample_sequence_length()
            global_train_size = self._sample_train_size_pairs(global_seq_len)

        for gp_idx in range(num_gps):
            actual_gp_size = min(size_per_gp, batch_size - gp_idx * size_per_gp)
            if actual_gp_size <= 0:
                break

            if self.seq_len_per_gp:
                gp_seq_len = self._sample_sequence_length()
                gp_train_size = self._sample_train_size_pairs(gp_seq_len)
            else:
                gp_seq_len = global_seq_len
                gp_train_size = global_train_size

            num_subgps = math.ceil(actual_gp_size / size_per_subgp)
            for subgp_idx in range(num_subgps):
                actual_subgp_size = min(size_per_subgp, actual_gp_size - subgp_idx * size_per_subgp)
                if actual_subgp_size <= 0:
                    break

                for _ in range(actual_subgp_size):
                    seq_len = gp_seq_len
                    # ensure sequence long enough after picking features
                    d = self._sample_num_features(seq_len)
                    required_len = max(self.min_seq_len, 2 * d)
                    if seq_len < required_len:
                        seq_len = required_len
                        train_size = self._sample_train_size_pairs(seq_len)
                    else:
                        train_size = gp_train_size

                    train_size = max(1, min(seq_len - 1, train_size))

                    params.append(
                        TemporalPriorParams(
                            seq_len=seq_len,
                            train_size=train_size,
                            num_features=d,
                            noise_scale=self._sample_noise_scale(),
                            device=self.device,
                        )
                    )

        return params

    @torch.no_grad()
    def _generate_sequence(self, params: TemporalPriorParams) -> Tuple[Tensor, Tensor]:
        """
        Generate triad-based observation pairs and the padded adjacency label for one dataset.

        Each triad consists of three successive timesteps: the seed observation
        drawn from noise and two autoregressive updates. Only the last two
        timesteps are concatenated to form a supervised pair.

        Parameters
        ----------
        params : TemporalPriorParams
            Dataset-specific settings such as sequence length, feature count and noise scale.

        Returns
        -------
        tuple
            ``(inputs, targets, feature_count, pair_len, train_size)`` for downstream batching.
        """
        # pdb.set_trace() 
        d = params.num_features
        seq_len = params.seq_len

        adjacency = self._sample_adjacency(d, params.device)
        transition = self._sample_transition(adjacency)

        pair_len = seq_len
        seeds = self._initial_state(d, params.device, num_samples=pair_len)

        state_t1 = torch.matmul(seeds, transition)
        state_t1 = self._apply_nonlinearity(state_t1)
        state_t1 = state_t1 + torch.randn(pair_len, d, device=params.device) * params.noise_scale

        state_t2 = torch.matmul(state_t1, transition)
        state_t2 = self._apply_nonlinearity(state_t2)
        state_t2 = state_t2 + torch.randn(pair_len, d, device=params.device) * params.noise_scale

        inputs = torch.cat([state_t1, state_t2], dim=-1).to(torch.float32)

        max_input_dim = 2 * self.max_features
        if inputs.size(-1) > max_input_dim:
            raise ValueError(
                f"Input feature dimension {inputs.size(-1)} exceeds configured maximum {max_input_dim}."
            )
        pad_features = max_input_dim - inputs.size(-1)
        if pad_features > 0:
            inputs = F.pad(inputs, (0, pad_features), mode="constant", value=0.0)

        targets = adjacency_to_dense_vector(adjacency, self.max_features, pad=True, repeat=pair_len)

        feature_count = torch.tensor(2 * d, device=params.device, dtype=torch.long)

        return inputs, targets, feature_count, pair_len, params.train_size

    @torch.no_grad()
    def get_batch(
        self, batch_size: Optional[int] = None
    ) -> Tuple[Tensor | torch.nested.NestedTensor, Tensor, Tensor, Tensor, Tensor]:
        """
        Generate a batch of temporal datasets and associated metadata.

        Parameters
        ----------
        batch_size : int, optional
            Overrides the configured batch size when provided.

        Returns
        -------
        tuple
            A tuple containing:
            - X : Tensor or NestedTensor
                Observation pairs. Shape is ``(batch_size, pair_len, 2 * max_features)``
                when fixed-length, otherwise a nested tensor.
            - y : Tensor
                Flattened adjacency matrices padded to ``max_features²``.
            - d : Tensor
                Number of active input features (``2 * num_features``) per dataset.
            - seq_lens : Tensor
                Number of pairs generated for each dataset.
            - train_sizes : Tensor
                Train/test split indices for each dataset.
        """
        # pdb.set_trace() 
        batch_size = batch_size or self.batch_size
        param_list = self._build_param_list(batch_size)

        results = [self._generate_sequence(p) for p in param_list]
        inputs_list, targets_list, feature_counts, pair_lens, train_sizes = zip(*results)

        def _stack_or_nested(tensors):
            shapes = [tuple(t.shape) for t in tensors]
            same_shape = all(s == shapes[0] for s in shapes)
            if same_shape and not self.seq_len_per_gp:
                return torch.stack([t.to(self.device) for t in tensors])
            return nested_tensor([t.to(self.device) for t in tensors], device=self.device)

        X = _stack_or_nested(inputs_list)
        y = _stack_or_nested(targets_list)
        d = torch.stack(feature_counts).to(self.device)
        seq_lens = torch.tensor(pair_lens, device=self.device, dtype=torch.long)
        train_sizes_tensor = torch.tensor(train_sizes, device=self.device, dtype=torch.long)

        return X, y, d, seq_lens, train_sizes_tensor


class TemporalCausalPriorDataset(IterableDataset):
    """Iterable wrapper that exposes batches from :class:`TemporalCausalPrior`."""

    def __init__(self, **prior_kwargs):
        """
        Initialise the dataset wrapper.

        Parameters
        ----------
        **prior_kwargs
            Keyword arguments forwarded to :class:`TemporalCausalPrior`.
        """
        super().__init__()
        self.prior = TemporalCausalPrior(**prior_kwargs)

    def get_batch(self, batch_size: Optional[int] = None):
        """
        Generate a batch by delegating to the underlying prior.

        Parameters
        ----------
        batch_size : int, optional
            Optional override for the batch size.

        Returns
        -------
        tuple
            Same output as :meth:`TemporalCausalPrior.get_batch`.
        """
        return self.prior.get_batch(batch_size)

    def __iter__(self) -> "TemporalCausalPriorDataset":
        """
        Return the dataset iterator (self).

        Returns
        -------
        TemporalCausalPriorDataset
            Iterator over this dataset.
        """
        return self

    def __next__(self):
        """
        Yield the next batch while suppressing verbose output.

        Returns
        -------
        tuple
            Batch generated by :meth:`TemporalCausalPrior.get_batch`.
        """
        with DisablePrinting():
            return self.get_batch()

    def __repr__(self) -> str:
        """
        Return a human-readable summary of the prior configuration.

        Returns
        -------
        str
            String summary describing key prior parameters.
        """
        return (
            "TemporalCausalPriorDataset(\n"
            f"  batch_size: {self.prior.batch_size}\n"
            f"  features: {self.prior.min_features} - {self.prior.max_features}\n"
            f"  pairs: {self.prior.min_seq_len} - {self.prior.max_seq_len}\n"
            f"  edge_prob: {self.prior.edge_prob}\n"
            f"  nonlinearity: {self.prior.nonlinearity}\n"
            f"  noise_scale: [{self.prior.min_noise_scale:.3f}, {self.prior.max_noise_scale:.3f}]\n"
            f"  device: {self.prior.device}\n"
            ")"
        )
