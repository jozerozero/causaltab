#!/usr/bin/env python
"""
Quick sanity checks for the temporal causal prior.

This script exercises the configurable non-linearities, batch generation, and
the dense/sparse adjacency conversion helpers.
"""

import argparse
import os
import sys
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
SRC_ROOT = os.path.join(PROJECT_ROOT, "src")
for path in (SRC_ROOT, PROJECT_ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

try:
    from tabicl.prior.temporal_prior import (
        TemporalCausalPrior,
        adjacency_to_dense_vector,
        dense_vector_to_adjacency,
    )
except ModuleNotFoundError as exc:
    missing = exc.name
    if missing in {"einops", "huggingface_hub"}:
        import types

        dummy = types.ModuleType(missing)

        def _identity(x, *args, **kwargs):
            return x

        if missing == "einops":
            dummy.rearrange = _identity
            dummy.repeat = _identity
        elif missing == "huggingface_hub":
            dummy.hf_hub_download = _identity
        sys.modules[missing] = dummy

        from tabicl.prior.temporal_prior import (
            TemporalCausalPrior,
            adjacency_to_dense_vector,
            dense_vector_to_adjacency,
        )
    else:
        raise


def run_single_case(nonlinearity: str, device: str, seq_len_per_gp: bool) -> None:
    print(f"Testing nonlinearity='{nonlinearity}' (seq_len_per_gp={seq_len_per_gp}) on device='{device}'")
    prior = TemporalCausalPrior(
        batch_size=3,
        batch_size_per_gp=1,
        min_features=2,
        max_features=10,
        min_seq_len=128,
        max_seq_len=1024,
        edge_prob=0.4,
        min_noise_scale=0.01,
        max_noise_scale=0.05,
        nonlinearity=nonlinearity,
        device=device,
        seq_len_per_gp=seq_len_per_gp,
    )


    # print(prior.min_seq_len, prior.max_seq_len)
    # exit()
    X, y, d, seq_lens, train_sizes = prior.get_batch()
    x_is_tensor = isinstance(X, torch.Tensor) and not getattr(X, "is_nested", False)
    y_is_tensor = isinstance(y, torch.Tensor) and not getattr(y, "is_nested", False)

    pair_len_expected = seq_lens[0].item()

    if x_is_tensor:
        seq_actual = X.shape[1]
        assert seq_actual == pair_len_expected, "Sequence length mismatch"
        feature_dim = X.shape[-1]
        sample_vec = y[0]
    else:
        # Nested tensor: validate each sample individually
        feature_dim = None
        for idx, length in enumerate(seq_lens.tolist()):
            sample = X[idx]
            assert sample.size(0) == length, f"Sequence length mismatch at index {idx}"
            if feature_dim is None:
                feature_dim = sample.size(-1)
        sample_vec = y[0]

    if y_is_tensor:
        assert sample_vec.shape[0] == pair_len_expected, "Target sequence length mismatch"
        dense_vec = sample_vec[0]
        target_dim = sample_vec.shape[-1]
    else:
        dense_vec = sample_vec[0]
        target_dim = dense_vec.size(-1)
        assert sample_vec.size(0) == pair_len_expected, "Target sequence length mismatch (nested)"

    num_features = d[0].item() // 2
    adj_matrix = dense_vector_to_adjacency(dense_vec, num_features=num_features, max_features=prior.max_features)
    recon_dense = adjacency_to_dense_vector(adj_matrix, max_features=prior.max_features, pad=True, repeat=pair_len_expected)
    torch.testing.assert_close(
        sample_vec[:pair_len_expected, : num_features * num_features],
        recon_dense[:pair_len_expected, : num_features * num_features],
    )

    x_shape_str = tuple(X.shape) if x_is_tensor else "nested"
    y_shape_str = tuple(y.shape) if y_is_tensor else "nested"
    print(
        f"  -> Shapes: X={x_shape_str}, y={y_shape_str}, "
        f"d={tuple(d.tolist())}, seq={tuple(seq_lens.tolist())}, train={tuple(train_sizes.tolist())}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Sanity checks for temporal causal prior.")
    parser.add_argument("--device", default="cpu", help="Computation device, e.g. 'cpu' or 'cuda:0'")
    args = parser.parse_args()

    torch.manual_seed(0)
    nonlinearities = ["leaky_relu", "tanh", "sigmoid", "sin", "cos", "identity"]
    for nl in nonlinearities:
        run_single_case(nl, device=args.device, seq_len_per_gp=False)
        # run_single_case(nl, device=args.device, seq_len_per_gp=True)

    print("All tests completed successfully.")


if __name__ == "__main__":
    main()
