import numpy as np
import matplotlib.pyplot as plt


# ============================================================
#                    PROJECT PARAMETERS
# ============================================================

DAYS = 180
INITIAL_INVENTORY = 200

# Customer arrivals
CUSTOMER_LAMBDA = 3

# Individual customer demand
WEIBULL_SCALE = 15
WEIBULL_SHAPE = 2

# Lead time distribution
LEAD_TIMES = np.array([1, 2, 3])
LEAD_TIME_PROBS = np.array([0.25, 0.50, 0.25])

# Holding cost
HOLDING_COST = 1

# Replications per policy
REPLICATIONS = 10

# Cache each policy evaluation so repeated (r, Q) policies reuse
# the average from their first 10 simulation replications.
POLICY_CACHE = {}

# Decision-variable bounds
R_MIN = 100
R_MAX = 400

Q_MIN = 100
Q_MAX = 400

# Optimisation parameters
POPULATION_SIZE = 20
ITERATIONS = 10


# ============================================================
#                 RANDOM DEMAND GENERATION
# ============================================================

def generate_customers():
    """
    Generate the number of customers arriving during one day.
    """

    return np.random.poisson(CUSTOMER_LAMBDA)


def generate_customer_demand():
    """
    Generate the demand of one customer.

    Weibull:
        scale = 15
        shape = 2

    Demand is discretised by taking the floor.
    """

    demand = (
        np.random.weibull(WEIBULL_SHAPE)
        * WEIBULL_SCALE
    )

    return int(np.floor(demand))


# ============================================================
#                 LEAD TIME GENERATION
# ============================================================

def generate_lead_time():
    """
    Generate stochastic replenishment lead time.
    """

    return np.random.choice(
        LEAD_TIMES,
        p=LEAD_TIME_PROBS
    )


# ============================================================
#                 ONE INVENTORY SIMULATION
# ============================================================

def simulate_period(Q, r):
    """
    Simulate one 180-day period for a given (r,Q) policy.

    Returns:
        average_cost
        service_level
        inventory_history
        total_customers
        customers_served
    """

    inventory = INITIAL_INVENTORY

    inventory_history = []

    total_customers = 0
    customers_served = 0

    # Outstanding order:
    # (arrival_day, quantity)
    outstanding_order = None

    # --------------------------------------------------------
    # Simulate each day
    # --------------------------------------------------------

    for day in range(DAYS):

        # ====================================================
        # 1. RECEIVE REPLENISHMENT
        # ====================================================

        if outstanding_order is not None:

            arrival_day, quantity = outstanding_order

            if arrival_day == day:

                inventory += quantity

                outstanding_order = None

        # ====================================================
        # 2. GENERATE CUSTOMERS
        # ====================================================

        number_of_customers = generate_customers()

        total_customers += number_of_customers

        # ====================================================
        # 3. SERVE CUSTOMERS
        # ====================================================

        for _ in range(number_of_customers):

            demand = generate_customer_demand()

            # Customer is fully served
            if inventory >= demand:

                inventory -= demand

                customers_served += 1

            # Customer cannot be fully served
            else:

                # Demand is not satisfied.
                # Remaining inventory is unavailable
                # for this customer's full demand.
                inventory = 0

        # ====================================================
        # 4. REORDER
        # ====================================================

        if (
            inventory < r
            and outstanding_order is None
        ):

            lead_time = generate_lead_time()

            arrival_day = day + lead_time

            outstanding_order = (
                arrival_day,
                Q
            )

        # ====================================================
        # 5. RECORD INVENTORY
        # ====================================================

        inventory_history.append(inventory)

    # ========================================================
    # PERFORMANCE MEASURES
    # ========================================================

    average_inventory = np.mean(
        inventory_history
    )

    average_cost = (
        HOLDING_COST
        * average_inventory
    )

    if total_customers > 0:

        service_level = (
            customers_served
            / total_customers
        )

    else:

        service_level = 0

    return (
        average_cost,
        service_level,
        inventory_history,
        total_customers,
        customers_served
    )


# ============================================================
#                 10 REPLICATIONS
# ============================================================

def evaluate_policy(Q, r):
    """
    Evaluate one (r,Q) policy using 10 independent
    180-day simulation replications.
    """

    costs = []
    service_levels = []

    for _ in range(REPLICATIONS):

        (
            cost,
            service,
            inventory,
            total_customers,
            customers_served
        ) = simulate_period(
            Q=Q,
            r=r
        )

        costs.append(cost)
        service_levels.append(service)

    average_cost = np.mean(costs)
    average_service = np.mean(service_levels)

    return average_cost, average_service


def evaluate_policy_cached(Q, r):
    """
    Return the cached average performance for a policy.
    The first evaluation runs REPLICATIONS simulations; subsequent
    evaluations of the same integer (r, Q) reuse those averages.
    """
    Q = int(round(Q))
    r = int(round(r))
    key = (r, Q)

    if key not in POLICY_CACHE:
        POLICY_CACHE[key] = evaluate_policy(Q=Q, r=r)

    return POLICY_CACHE[key]


# ============================================================
#                 INITIAL POPULATION
# ============================================================

def create_population(size=POPULATION_SIZE):
    """
    Create random initial population of (r,Q) policies.
    """

    population = []

    for _ in range(size):

        r = np.random.randint(
            R_MIN,
            R_MAX + 1
        )

        Q = np.random.randint(
            Q_MIN,
            Q_MAX + 1
        )

        population.append(
            [r, Q]
        )

    return np.array(
        population,
        dtype=int
    )


# ============================================================
#                 POPULATION EVALUATION
# ============================================================

def evaluate_population(population):
    """
    Evaluate every (r,Q) policy in a population.

    Result columns:

        r
        Q
        cost
        service
    """

    results = []

    for individual in population:

        r = int(individual[0])
        Q = int(individual[1])

        cost, service = evaluate_policy_cached(
            Q=Q,
            r=r
        )

        results.append(
            [r, Q, cost, service]
        )

    return np.array(results)


# ============================================================
#                 PARETO DOMINANCE
# ============================================================

def dominates(a, b):
    """
    Check whether solution a dominates solution b.

    Objective 1:
        minimise cost

    Objective 2:
        maximise service level
    """

    cost_a = a[2]
    service_a = a[3]

    cost_b = b[2]
    service_b = b[3]

    no_worse = (
        cost_a <= cost_b
        and
        service_a >= service_b
    )

    strictly_better = (
        cost_a < cost_b
        or
        service_a > service_b
    )

    return no_worse and strictly_better


# ============================================================
#                 PARETO FRONT
# ============================================================

def get_pareto_front(results):
    """
    Return all non-dominated solutions.
    """

    pareto_indices = []

    for i in range(len(results)):

        dominated = False

        for j in range(len(results)):

            if i == j:
                continue

            if dominates(
                results[j],
                results[i]
            ):

                dominated = True
                break

        if not dominated:

            pareto_indices.append(i)

    return results[pareto_indices]


# ============================================================
#                 NON-DOMINATED SORTING
# ============================================================

def non_dominated_sort(results):
    """
    Divide solutions into Pareto fronts.
    """

    fronts = []

    domination_count = np.zeros(
        len(results),
        dtype=int
    )

    dominated_solutions = [
        []
        for _ in range(len(results))
    ]

    first_front = []

    for p in range(len(results)):

        for q in range(len(results)):

            if p == q:
                continue

            if dominates(
                results[p],
                results[q]
            ):

                dominated_solutions[p].append(q)

            elif dominates(
                results[q],
                results[p]
            ):

                domination_count[p] += 1

        if domination_count[p] == 0:

            first_front.append(p)

    fronts.append(first_front)

    current_front = first_front

    while len(current_front) > 0:

        next_front = []

        for p in current_front:

            for q in dominated_solutions[p]:

                domination_count[q] -= 1

                if domination_count[q] == 0:

                    next_front.append(q)

        if len(next_front) > 0:

            fronts.append(next_front)

        current_front = next_front

    return fronts


# ============================================================
#                 CROWDING DISTANCE
# ============================================================

def crowding_distance(results, front):
    """
    Calculate crowding distance for a Pareto front.

    This helps maintain diversity across the front.
    """

    distance = {
        i: 0.0
        for i in front
    }

    if len(front) <= 2:

        for i in front:
            distance[i] = np.inf

        return distance

    # --------------------------------------------------------
    # Cost objective
    # --------------------------------------------------------

    sorted_cost = sorted(
        front,
        key=lambda i: results[i, 2]
    )

    distance[sorted_cost[0]] = np.inf
    distance[sorted_cost[-1]] = np.inf

    cost_min = results[
        sorted_cost[0], 2
    ]

    cost_max = results[
        sorted_cost[-1], 2
    ]

    if cost_max != cost_min:

        for j in range(
            1,
            len(sorted_cost) - 1
        ):

            previous_cost = results[
                sorted_cost[j - 1], 2
            ]

            next_cost = results[
                sorted_cost[j + 1], 2
            ]

            distance[sorted_cost[j]] += (
                (next_cost - previous_cost)
                /
                (cost_max - cost_min)
            )

    # --------------------------------------------------------
    # Service objective
    # --------------------------------------------------------

    sorted_service = sorted(
        front,
        key=lambda i: results[i, 3]
    )

    distance[sorted_service[0]] = np.inf
    distance[sorted_service[-1]] = np.inf

    service_min = results[
        sorted_service[0], 3
    ]

    service_max = results[
        sorted_service[-1], 3
    ]

    if service_max != service_min:

        for j in range(
            1,
            len(sorted_service) - 1
        ):

            previous_service = results[
                sorted_service[j - 1], 3
            ]

            next_service = results[
                sorted_service[j + 1], 3
            ]

            distance[sorted_service[j]] += (
                (next_service - previous_service)
                /
                (service_max - service_min)
            )

    return distance


# ============================================================
#                 GA TOURNAMENT SELECTION
# ============================================================

def tournament_selection(
        population,
        results):

    i = np.random.randint(
        len(population)
    )

    j = np.random.randint(
        len(population)
    )

    a = results[i]
    b = results[j]

    if dominates(a, b):

        return population[i].copy()

    elif dominates(b, a):

        return population[j].copy()

    else:

        if np.random.rand() < 0.5:

            return population[i].copy()

        else:

            return population[j].copy()


# ============================================================
#                 GA CROSSOVER
# ============================================================

def crossover(parent1, parent2):
    """
    Real-valued arithmetic crossover.
    """

    alpha = np.random.rand()

    child1 = (
        alpha * parent1
        +
        (1 - alpha) * parent2
    )

    child2 = (
        (1 - alpha) * parent1
        +
        alpha * parent2
    )

    child1 = np.rint(child1).astype(int)
    child2 = np.rint(child2).astype(int)

    child1 = np.clip(
        child1,
        [R_MIN, Q_MIN],
        [R_MAX, Q_MAX]
    )

    child2 = np.clip(
        child2,
        [R_MIN, Q_MIN],
        [R_MAX, Q_MAX]
    )

    return child1, child2


# ============================================================
#                 GA MUTATION
# ============================================================

def mutate(
        individual,
        mutation_rate=0.10):

    child = individual.copy()

    if np.random.rand() < mutation_rate:

        child[0] += np.random.randint(
            -30,
            31
        )

    if np.random.rand() < mutation_rate:

        child[1] += np.random.randint(
            -30,
            31
        )

    child[0] = np.clip(
        child[0],
        R_MIN,
        R_MAX
    )

    child[1] = np.clip(
        child[1],
        Q_MIN,
        Q_MAX
    )

    return child.astype(int)


# ============================================================
#                 GA NEXT GENERATION
# ============================================================

def select_next_generation(
        combined_population,
        combined_results,
        population_size):

    fronts = non_dominated_sort(
        combined_results
    )

    selected_indices = []

    for front in fronts:

        if (
            len(selected_indices)
            + len(front)
            <= population_size
        ):

            selected_indices.extend(
                front
            )

        else:

            remaining = (
                population_size
                - len(selected_indices)
            )

            distances = crowding_distance(
                combined_results,
                front
            )

            sorted_front = sorted(
                front,
                key=lambda i:
                    distances[i],
                reverse=True
            )

            selected_indices.extend(
                sorted_front[:remaining]
            )

            break

    return (
        combined_population[selected_indices],
        combined_results[selected_indices]
    )


# ============================================================
#                 MODIFIED MULTI-OBJECTIVE GA
# ============================================================

def run_ga():

    print("\n")
    print("=" * 70)
    print("GENETIC ALGORITHM")
    print("=" * 70)

    # Initial population
    population = create_population()

    results = evaluate_population(
        population
    )

    # Store every evaluated policy
    all_results = results.copy()

    # --------------------------------------------------------
    # 10 generations
    # --------------------------------------------------------

    for generation in range(
        ITERATIONS
    ):

        print(
            f"\nGA Generation "
            f"{generation + 1}/{ITERATIONS}"
        )

        children = []

        while len(children) < POPULATION_SIZE:

            parent1 = tournament_selection(
                population,
                results
            )

            parent2 = tournament_selection(
                population,
                results
            )

            child1, child2 = crossover(
                parent1,
                parent2
            )

            child1 = mutate(child1)
            child2 = mutate(child2)

            children.append(child1)

            if len(children) < POPULATION_SIZE:

                children.append(child2)

        children = np.array(
            children,
            dtype=int
        )

        # Evaluate children
        child_results = evaluate_population(
            children
        )

        # Combine parents and children
        combined_population = np.vstack(
            (
                population,
                children
            )
        )

        combined_results = np.vstack(
            (
                results,
                child_results
            )
        )

        # Save all evaluations
        all_results = np.vstack(
            (
                all_results,
                child_results
            )
        )

        # Select next generation
        (
            population,
            results
        ) = select_next_generation(
            combined_population,
            combined_results,
            POPULATION_SIZE
        )

    # Final Pareto set
    pareto_set = get_pareto_front(
        all_results
    )

    return pareto_set, all_results


# ============================================================
#                 MOPSO
# ============================================================

def mopso():

    print("\n")
    print("=" * 70)
    print("MULTI-OBJECTIVE PARTICLE SWARM OPTIMISATION")
    print("=" * 70)

    # --------------------------------------------------------
    # Initial particle positions
    # --------------------------------------------------------

    positions = create_population()

    # Continuous velocities
    velocities = np.random.uniform(
        -20,
        20,
        size=positions.shape
    )

    # Evaluate initial swarm
    results = evaluate_population(
        positions
    )

    # Store all evaluations
    all_results = results.copy()

    # Personal best positions/results
    personal_positions = positions.copy()
    personal_results = results.copy()

    # --------------------------------------------------------
    # Main MOPSO loop
    # --------------------------------------------------------

    for iteration in range(
        ITERATIONS
    ):

        print(
            f"\nMOPSO Iteration "
            f"{iteration + 1}/{ITERATIONS}"
        )

        # ====================================================
        # CURRENT PARETO FRONT
        # ====================================================

        current_pareto = get_pareto_front(
            personal_results
        )

        # ====================================================
        # UPDATE EACH PARTICLE
        # ====================================================

        for i in range(
            POPULATION_SIZE
        ):

            # ------------------------------------------------
            # Choose a leader randomly from Pareto front
            # ------------------------------------------------

            leader_index = np.random.randint(
                len(current_pareto)
            )

            leader = current_pareto[
                leader_index,
                :2
            ]

            # ------------------------------------------------
            # Random coefficients
            # ------------------------------------------------

            rand1 = np.random.rand(2)
            rand2 = np.random.rand(2)

            # ------------------------------------------------
            # MOPSO parameters
            # ------------------------------------------------

            w = 0.6
            c1 = 2.0
            c2 = 2.0

            # ------------------------------------------------
            # Velocity update
            # ------------------------------------------------

            velocities[i] = (
                w * velocities[i]
                +
                c1
                * rand1
                * (
                    personal_positions[i]
                    -
                    positions[i]
                )
                +
                c2
                * rand2
                * (
                    leader
                    -
                    positions[i]
                )
            )

            # ------------------------------------------------
            # Position update
            # ------------------------------------------------

            positions[i] = (
                positions[i]
                +
                velocities[i]
            )

            # Keep within bounds
            positions[i] = np.clip(
                positions[i],
                [R_MIN, Q_MIN],
                [R_MAX, Q_MAX]
            )

            # Integer decision variables
            positions[i] = np.rint(
                positions[i]
            ).astype(int)

        # ====================================================
        # EVALUATE NEW POSITIONS
        # ====================================================

        results = evaluate_population(
            positions
        )

        # Store all results
        all_results = np.vstack(
            (
                all_results,
                results
            )
        )

        # ====================================================
        # UPDATE PERSONAL BESTS
        # ====================================================

        for i in range(
            POPULATION_SIZE
        ):

            current = results[i]
            personal = personal_results[i]

            if dominates(
                current,
                personal
            ):

                personal_positions[i] = (
                    positions[i].copy()
                )

                personal_results[i] = (
                    current.copy()
                )

            elif not dominates(
                personal,
                current
            ):

                # Neither dominates the other.
                # Randomly retain one.
                if np.random.rand() < 0.5:

                    personal_positions[i] = (
                        positions[i].copy()
                    )

                    personal_results[i] = (
                        current.copy()
                    )

    # ========================================================
    # FINAL MOPSO PARETO SET
    # ========================================================

    pareto_set = get_pareto_front(
        all_results
    )

    return pareto_set, all_results


# ============================================================
#                 REMOVE DUPLICATES
# ============================================================

def clean_pareto_set(pareto_set):

    unique = {}

    for solution in pareto_set:

        r = int(solution[0])
        Q = int(solution[1])

        key = (r, Q)

        unique[key] = solution

    pareto_set = np.array(
        list(unique.values())
    )

    # Sort by cost
    pareto_set = pareto_set[
        np.argsort(pareto_set[:, 2])
    ]

    return pareto_set


# ============================================================
#                 PRINT PARETO SET
# ============================================================

def print_pareto_set(
        pareto_set,
        name):

    print("\n")
    print("=" * 70)
    print(name)
    print("=" * 70)

    print(
        f"{'r':>8}"
        f"{'Q':>8}"
        f"{'Cost':>15}"
        f"{'Service':>15}"
    )

    print("-" * 70)

    for solution in pareto_set:

        r = int(solution[0])
        Q = int(solution[1])
        cost = solution[2]
        service = solution[3]

        print(
            f"{r:8d}"
            f"{Q:8d}"
            f"{cost:15.2f}"
            f"{service*100:14.2f}%"
        )


# ============================================================
#                 RUN BOTH METHODS
# ============================================================

ga_pareto, ga_all = run_ga()

mopso_pareto, mopso_all = mopso()


# ============================================================
#                 CLEAN FINAL PARETO SETS
# ============================================================

ga_pareto = clean_pareto_set(
    ga_pareto
)

mopso_pareto = clean_pareto_set(
    mopso_pareto
)


# ============================================================
#       COMBINE GA AND MOPSO SOLUTIONS: FINAL PARETO SET
# ============================================================

combined_pareto_candidates = np.vstack(
    (ga_pareto, mopso_pareto)
)

# Remove duplicate (r, Q) policies.
combined_pareto_candidates = clean_pareto_set(
    combined_pareto_candidates
)

# Extract the non-dominated solutions from the combined candidates.
final_pareto_set = get_pareto_front(
    combined_pareto_candidates
)

# Clean and sort the final set by cost.
final_pareto_set = clean_pareto_set(
    final_pareto_set
)


# ============================================================
#                 PRINT RESULTS
# ============================================================

print_pareto_set(
    ga_pareto,
    "GA FINAL PARETO SET"
)

print_pareto_set(
    mopso_pareto,
    "MOPSO FINAL PARETO SET"
)

print_pareto_set(
    final_pareto_set,
    "COMBINED FINAL PARETO SET (GA + MOPSO)"
)


# ============================================================
#                 COMPARISON PLOT
# ============================================================

plt.figure(
    figsize=(10, 7)
)

# GA Pareto front
plt.scatter(
    ga_pareto[:, 2],
    ga_pareto[:, 3] * 100,
    s=80,
    label="GA Pareto Set"
)

plt.plot(
    ga_pareto[:, 2],
    ga_pareto[:, 3] * 100,
    linestyle="--"
)

# MOPSO Pareto front
plt.scatter(
    mopso_pareto[:, 2],
    mopso_pareto[:, 3] * 100,
    s=80,
    label="MOPSO Pareto Set"
)

plt.plot(
    mopso_pareto[:, 2],
    mopso_pareto[:, 3] * 100,
    linestyle="--"
)

plt.xlabel(
    "Average Inventory Cost (R/day)"
)

plt.ylabel(
    "Average Service Level (%)"
)

plt.title(
    "Comparison of GA and MOPSO Pareto Fronts"
)

plt.grid(
    alpha=0.3
)

plt.legend()

plt.show()


# ============================================================
#             FINAL COMBINED PARETO FRONT PLOT
# ============================================================

plt.figure(figsize=(10, 7))

plt.scatter(
    final_pareto_set[:, 2],
    final_pareto_set[:, 3] * 100,
    s=80,
    label="Combined Final Pareto Set"
)

plt.plot(
    final_pareto_set[:, 2],
    final_pareto_set[:, 3] * 100,
    linestyle="--"
)

plt.xlabel("Average Inventory Cost (R/day)")
plt.ylabel("Average Service Level (%)")
plt.title("Final Pareto Front from Combined GA and MOPSO Solutions")
plt.grid(alpha=0.3)
plt.legend()
plt.show()
