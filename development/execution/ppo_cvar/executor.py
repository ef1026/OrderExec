"""PPO-11 keeps the E8 inference policy. Estimate VaR only on training episodes."""
import numpy as np

from development.execution.common.ppo9_policy import Quantity as Executor

TAIL = .05
WEIGHT = .5


def penalties(costs):
    threshold = np.percentile(costs, 100*(1-TAIL))
    # Rockafellar-Uryasev sample objective at a fixed, detached batch quantile.
    return WEIGHT*(threshold + np.maximum(0., costs-threshold)/TAIL), float(threshold)
