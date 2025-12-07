# Stochastic Lotka-Volterra Boids Simulation

| | |
|---|---|
| ![Population Dynamics](population_histories.png) | ![Boids Simulation](boids_simulation.gif) |

A discrete-time simulation of the stochastic Lotka-Volterra predator-prey system, visualized using a boids-based approach with spatial dynamics.

## About the Stochastic Lotka-Volterra System

The discrete-time stochastic Lotka-Volterra model simulates predator-prey dynamics with random events:

$$x_{t+1} = x_t + \alpha x_t - \beta x_t y_t + \sigma_x \xi_x$$

$$y_{t+1} = y_t + \delta x_t y_t - \gamma y_t + \sigma_y \xi_y$$

Where $x_t$ is prey population at time $t$, $y_t$ is predator population, $\alpha$ is prey growth rate, $\beta$ is predation rate, $\gamma$ is predator death rate, $\delta$ is predator reproduction efficiency, and $\xi_x, \xi_y$ are random noise terms with magnitude $\sigma_x, \sigma_y$.

In this implementation:
- **Prey (rabbits)** reproduce and consume resources, with population growth influenced by random events
- **Predators (wolves)** hunt prey for survival, with hunting success subject to probabilistic outcomes
- Stochasticity introduces realistic environmental variability and demographic noise, causing populations to fluctuate unpredictably rather than following deterministic cycles

## Features

- Discrete-time population dynamics with spatial movement
- Boids-based visualization showing individual agents
- Environmental factors (weather, terrain types)
- Real-time population tracking and visualization

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Run the standalone simulation:

```bash
python simulation.py
```

This generates an animated visualization of the predator-prey dynamics.

- `boids_simulation.gif` - Animated visualization of the simulation
- `population_histories.png` - Population trends over time
