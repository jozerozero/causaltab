import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
SRC_ROOT = os.path.join(PROJECT_ROOT, 'src')
for path in (SRC_ROOT, PROJECT_ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

from tabicl.prior.temporal_prior import TemporalCausalPrior

prior = TemporalCausalPrior(
    batch_size=1,
    batch_size_per_gp=1,
    min_features=2,
    max_features=2,
    min_seq_len=512,
    max_seq_len=512,
    nonlinearity="tanh",
)
prior.get_batch()
