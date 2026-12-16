"""PPO-10 keeps the E8 inference policy. Two training costs have separate duals."""
from development.execution.common.ppo9_policy import Quantity as Executor

RATE = .01


def penalty(dual, costs, budget):
    """Costs, E0 budget and duals are ordered as incomplete, unfilled fraction."""
    excess = costs - budget
    result = excess @ dual
    for i in range(2):
        dual[i] = max(0., dual[i] + RATE*excess[i])
    return float(result)
