# Reproducibility and implementation notes

## Stochasticity

The model draws customer arrivals, individual demands, and replenishment lead times randomly. The supplied scripts do not set a fixed global random seed, so repeated runs can produce different numerical estimates and Pareto fronts.

## Simulation budget

Each evaluated policy is estimated using 10 independent replications over a 180-day horizon. The GA and MOPSO use a population/swarm size of 20 and 10 generations/iterations in the supplied implementation. These are computational settings, not evidence that the algorithms have converged to a global optimum.

## Evaluation cache

The scripts cache the estimated objectives for an integer policy during a run. When an already-evaluated policy is encountered again, its cached estimate is reused rather than running another set of replications.

## Interpreting the Pareto front

A candidate is non-dominated relative to the evaluated candidate set if no other candidate is at least as good in both objectives and strictly better in one. The combined front is formed from the GA and MOPSO candidate sets. It is therefore an approximate front over the solutions found by these runs.

## Before publishing

- Verify that the report, plots, scripts, and notebook correspond to the same final experiment version.
- Check citations and bibliography details.
- Do not claim exact reproducibility unless seeds, software versions, and all experimental settings are recorded.
- Do not describe the approximate Pareto front as a proven global optimum.
