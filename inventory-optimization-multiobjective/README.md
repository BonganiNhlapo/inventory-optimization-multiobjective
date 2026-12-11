# Multi-Objective Inventory Optimisation Using Genetic Algorithm and MOPSO

A computational research project investigating a stochastic, single-item inventory system under a continuous-review \((Q,r)\) replenishment policy. The project compares a Genetic Algorithm (GA) and Multi-Objective Particle Swarm Optimisation (MOPSO) for the two conflicting objectives of minimising average inventory holding cost and maximising customer service level.

> **Research context:** BSc Honours in Computational & Applied Mathematics, University of the Witwatersrand (2026).  
> **Supervisor:** Prof. Montaz Ali.

## Project overview

Inventory decisions involve a trade-off. Keeping more stock can improve the probability of meeting customer demand, but it also increases holding cost. This project uses Monte Carlo simulation to evaluate candidate \((r,Q)\) policies and applies two population-based optimisation methods to approximate the Pareto set.

### Objectives

- Minimise average daily inventory holding cost.
- Maximise the proportion of customers whose full demand is met.

The output is an **approximate Pareto set/front**, not a claim of a globally optimal solution.

## Model summary

The implementation and report use the following model inputs:

| Component | Specification |
|---|---|
| Inventory policy | Continuous-review \((Q,r)\) |
| Decision variables | Reorder point \(r\), order quantity \(Q\) |
| Decision bounds | Integer values in \([100,400]\) |
| Initial inventory | 200 units |
| Simulation horizon | 180 days |
| Daily customer arrivals | Poisson distribution, \(\lambda=3\) |
| Individual customer demand | Weibull distribution, shape \(k=2\), scale \(\eta=15\); discretised using the floor function |
| Replenishment lead time | \(P(L=1)=0.25,\ P(L=2)=0.50,\ P(L=3)=0.25\) |
| Holding cost | 1 cost unit per unit held per day |
| Replications | 10 independent replications per evaluated policy |

### Objective functions

The two estimated objectives are:

1. Average inventory holding cost over the simulation horizon (to be minimised).
2. Customer-level service level, calculated as the fraction of customers whose complete demand is met (to be maximised).

See the full report for the mathematical formulation, simulation procedure, algorithm descriptions, plots, results, limitations, and references.

## Repository structure

```text
inventory-optimization-multiobjective/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── run_optimisation.py
│   └── run_ga_mopso_comparison.py
├── notebooks/
│   ├── inventory_optimisation_combined.ipynb
│   └── inventory_optimisation_cached.ipynb
├── report/
│   ├── Inventory_Optimisation_Updated_Report.tex
│   ├── Inventory_Optimisation_Updated_Report.pdf
│   └── figures/
│       ├── poisson_arrivals.png
│       ├── weibull_demand.png
│       └── lead_time.png
├── results/
│   └── figures/
│       ├── pareto_comparison.png
│       └── final_pareto_front.png
└── docs/
    └── REPRODUCIBILITY.md
```

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/inventory-optimization-multiobjective.git
cd inventory-optimization-multiobjective
```

Replace `YOUR-USERNAME` with your GitHub username.

### 2. Create and activate a virtual environment

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the optimisation

```bash
python src/run_optimisation.py
```

This runs the combined GA and MOPSO workflow, prints the resulting Pareto sets, and displays the comparison and combined Pareto plots.

To run the GA/MOPSO comparison version:

```bash
python src/run_ga_mopso_comparison.py
```

### 5. Open the notebooks

Launch Jupyter:

```bash
jupyter lab
```

Open either notebook in the `notebooks/` directory.

## Report

The complete report is in `report/`.

- **PDF:** `report/Inventory_Optimisation_Updated_Report.pdf`
- **LaTeX source:** `report/Inventory_Optimisation_Updated_Report.tex`
- **Figures:** `report/figures/`

The LaTeX source expects the three distribution figures to be in the same directory as the `.tex` file. If compiling locally, run:

```bash
cd report
pdflatex Inventory_Optimisation_Updated_Report.tex
pdflatex Inventory_Optimisation_Updated_Report.tex
```

The two Pareto figures produced for the results section are included separately under `results/figures/`.

## Important notes on results and reproducibility

- The simulation is stochastic. Results may differ between runs unless random seeds are explicitly fixed.
- The implementation uses Monte Carlo estimates based on 10 replications per evaluated policy.
- A shared policy-evaluation cache avoids repeating the 10-replication evaluation when the same integer \((r,Q)\) policy is encountered again during one run.
- The reported Pareto front is an approximation obtained from the candidates explored by the algorithms. It is not a proof of global optimality.
- The parameter settings and simulation budget are modest and should be considered when interpreting the results.

Additional reproducibility notes and known limitations are in [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

## Technologies

- Python
- NumPy
- Matplotlib
- Jupyter Notebook
- LaTeX

## Academic integrity and attribution

This repository documents a student research project. If you reuse material, code, figures, or text, cite this repository and the associated report appropriately. Check all references and results against the final submitted version and your supervisor's guidance before publication.

The report bibliography contains the sources used in the written research. Do not present third-party ideas or text as original work.

## Author

Bongani Nhlapo  
BSc Honours Computational & Applied Mathematics  
University of the Witwatersrand
