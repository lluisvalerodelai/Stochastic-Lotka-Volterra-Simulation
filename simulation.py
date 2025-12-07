"""
Core simulation engine
You can also run this file as a standalone script and see a matplotlib gif of the simulation running
"""

from typing import List, Tuple, Set, Dict, cast
from enum import Enum

import matplotlib.animation as animation
from dataclasses import dataclass
import matplotlib.pyplot as plt
from noise import pnoise2
import numpy as np
import random
import logging
from colorama import Fore

# depending on the execution style one or the other is needed
try:
    from backend.simulation.weather import SimpleWeather, get_weather_multiplier
except ModuleNotFoundError:
    from weather import SimpleWeather, get_weather_multiplier


class TileType(Enum):
    """
    - GRASS: Default tile, food can spawn, agents can move
    - WATER: Blocked tile, no food spawning, agents cannot move onto it
    - ROCK: No food spawning, but agents can move freely
    """

    GRASS = "grass"
    WATER = "water"
    ROCK = "rock"


@dataclass
class Agent:
    """Base class for simulation agents (rabbits and wolves)"""

    x: float  # X position
    y: float  # Y position
    vx: float  # X velocity
    vy: float  # Y velocity

    # Note: we dont actually need this field, but it may be useful in the future for logging so ill keep it.
    agent_type: str  # 'rabbit' or 'wolf'


@dataclass
class Food:
    x: float  # X position
    y: float  # Y position


class SimulationState:
    """
    The state of the simulation. Whenever you intialize it it auto initializes to time 0, afterwards it increases at each timestep.
    """

    def sim_ended(self) -> bool:
        return len(self.wolves) <= 0 or len(self.rabbits) <= 0

    @staticmethod
    def get_default_params() -> dict:
        """
        Get default simulation parameters as a dictionary.
        """
        return {
            # Map/Grid parameters
            "width": 100,
            "height": 100,
            "water_probability": 0.15,
            "rock_probability": 0.10,

            # Initial population
            "num_rabbits": 50,
            "num_wolves": 10,

            # Food parameters
            "food_spawn_probability": 0.10,

            # Weather parameters
            "weather_city": "",
            "use_random_weather": False,

            # General behavior parameters (apply to all agents)
            "separation_weight": 1.5,
            "alignment_weight": 1.0,
            "cohesion_weight": 1.0,
            "boundary_avoid_margin": 10.0,
            "boundary_avoid_weight": 5,
            "water_avoid_radius": 5.0,
            "water_avoid_weight": 2.0,

            # Rabbit-specific parameters
            "rabbit_perception_radius": 10.0,
            "rabbit_separation_radius": 3.0,
            "rabbit_max_speed": 2.0,
            "rabbit_predator_avoid_radius": 25.0,
            "rabbit_predator_avoid_weight": 3.0,
            "rabbit_food_seek_radius": 20.0,
            "rabbit_food_seek_weight": 2.0,
            "rabbit_food_eat_radius": 1.0,

            # Wolf-specific parameters
            "wolf_perception_radius": 20.0,
            "wolf_separation_radius": 5.0,
            "wolf_max_speed": 2.5,
            "wolf_prey_chase_radius": 20.0,
            "wolf_prey_chase_weight": 2.5,
        }

    def __init__(
        self,
        params: dict = {},
        enable_logging: bool = False,
        log_file: str = "simulation.log",
    ):
        """
        Initialize the simulation.

        Args:
            params: Dictionary of simulation parameters. If None, uses default parameters.
                   Use get_default_params() to see available parameters.
            enable_logging: Whether to enable logging for the simulation
            log_file: Path to the log file (default: "simulation.log")
        """

        # add any new params onto the defaults
        self.params = self.get_default_params()
        self.params.update(params)

        # set them (use merged params, not the original partial params)
        self.apply_params(self.params)


        # Setup logging
        self.LOGGING = enable_logging
        self.logger = logging.getLogger(f"SimulationState.{id(self)}")
        self.logger.setLevel(logging.DEBUG if self.LOGGING else logging.WARNING)

        # Remove any existing handlers
        self.logger.handlers.clear()

        if self.LOGGING:
            # File handler
            file_handler = logging.FileHandler(log_file, mode="w")
            file_handler.setLevel(logging.DEBUG)

            # Console handler
            console_handler = logging.StreamHandler()
            console_handler.setLevel(logging.INFO)

            # Formatter
            formatter = logging.Formatter(
                "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
            )
            file_handler.setFormatter(formatter)
            console_handler.setFormatter(formatter)

            self.logger.addHandler(file_handler)
            self.logger.addHandler(console_handler)

            self.logger.info("Simulation logging initialized")



        self.current_timestep = 0

        # Generate tile map (maps grid position to tile type)
        self.tile_map: Dict[Tuple[int, int], TileType] = self._generate_tile_map()

        self.rabbits = self._create_agents("rabbit", self.params["num_rabbits"])
        self.wolves = self._create_agents("wolf", self.params["num_wolves"])

        if self.LOGGING:
            self.logger.info(
                f"Created {len(self.rabbits)} rabbits and {len(self.wolves)} wolves"
            )

        # to keep track of food positions
        self.food: List[Food] = []

        # We only need to store the population counts & we can
        # do a DP-style update to get the changes in populations
        # see update_populations
        #
        # no np arrays because
        # a. we dont need them (no array ops on populations)
        # and b. we are appending often
        self.population_histories: Dict[str, list[int]] = {
            "wolf": [len(self.wolves)],
            "rabbit": [len(self.rabbits)],
        }


    def load_params(self, params: dict):
        """
        Load new simulation parameters.
        """
        self.params = params

    def apply_params(self, params: Dict[str, float | bool]):

        """
        Reset all (necessary) attributes given a new set of parameters
        """

        self.params = params

        # map-specific params
        self.width = cast(int, self.params["width"])
        self.height = cast(int, self.params["height"])
        self.food_spawn_probability = self.params["food_spawn_probability"]

        # Weather system
        self.weather = SimpleWeather(
            city=cast(str | None, self.params["weather_city"]),
            use_random=cast(bool, self.params["use_random_weather"]),
        )

        # ======================================================================================================
        # Setting attributes to more easily access parameter values, otherwise its really messy & initialization
        # ======================================================================================================
        # This way we dont have to do self.params["item"] every single time

        self.general_params = {
            "separation_weight": self.params["separation_weight"],
            "alignment_weight": self.params["alignment_weight"],
            "cohesion_weight": self.params["cohesion_weight"],
            "boundary_avoid_margin": self.params["boundary_avoid_margin"],
            "boundary_avoid_weight": self.params["boundary_avoid_weight"],
            "water_avoid_radius": self.params["water_avoid_radius"],
            "water_avoid_weight": self.params["water_avoid_weight"],
        }

        # Behavior parameters for rabbits
        self.rabbit_params = {
            "perception_radius": self.params["rabbit_perception_radius"],
            "separation_radius": self.params["rabbit_separation_radius"],
            "max_speed": self.params["rabbit_max_speed"],
            "predator_avoid_radius": self.params["rabbit_predator_avoid_radius"],
            "predator_avoid_weight": self.params["rabbit_predator_avoid_weight"],
            "food_seek_radius": self.params["rabbit_food_seek_radius"],
            "food_seek_weight": self.params["rabbit_food_seek_weight"],
            "food_eat_radius": self.params["rabbit_food_eat_radius"],
        }

        # Behavior parameters for wolves
        self.wolf_params = {
            "perception_radius": self.params["wolf_perception_radius"],
            "separation_radius": self.params["wolf_separation_radius"],
            "max_speed": self.params["wolf_max_speed"],
            "prey_chase_radius": self.params["wolf_prey_chase_radius"],
            "prey_chase_weight": self.params["wolf_prey_chase_weight"],
        }


    def _generate_tile_map(self) -> Dict[Tuple[int, int], TileType]:
        """
        Generate a tile map using Perlin noise for natural-looking terrain.

        Uses noise thresholds to create contiguous regions:
        - Water: lowest 1/6th of noise range
        - Grass: middle 4/6ths of noise range
        - Rock: highest 1/6th of noise range

        Returns:
            Dictionary mapping (x, y) grid positions to TileType
        """
        if self.LOGGING:
            self.logger.debug(
                f"Generating tile map for {self.width}x{self.height} grid"
            )

        tile_map = {}

        # Scale factor for noise - larger values create smoother, larger terrain features
        # We can keep them constant for now since these dont affect the simulation at all, only the looks of it.
        scale = 20.0
        octaves = 10  # Number of noise layers for detail

        # Generate noise values for all positions
        noise_values = []
        for x in range(int(self.width)):
            for y in range(int(self.height)):
                # Generate Perlin noise at this position
                noise_val = pnoise2(
                    x / scale,
                    y / scale,
                    octaves=octaves,
                    persistence=0.5,  # How much each octave contributes
                    lacunarity=2.0,  # Frequency multiplier between octaves
                    repeatx=self.width,
                    repeaty=self.height,
                    base=0,  # Seed for randomization
                )
                noise_values.append(noise_val)

        # Normalize noise values to [0, 1] range based on actual min/max
        min_noise = min(noise_values)
        max_noise = max(noise_values)
        noise_range = max_noise - min_noise
        
        # Assign tile types based on normalized noise thresholds
        idx = 0
        for x in range(int(self.width)):
            for y in range(int(self.height)):
                # Normalize noise value to [0, 1]
                noise_val = (noise_values[idx] - min_noise) / noise_range
                idx += 1

                # Apply thresholds to determine tile type
                # Water: [0.0, 1/6) = lowest terrain (valleys, lakes)
                # Grass: [1/6, 5/6) = middle terrain (plains, lowlands)
                # Rock:  [5/6, 1.0] = highest terrain (mountains)

                if noise_val < 1.0 / 6.0:
                    tile_map[(x, y)] = TileType.WATER
                elif noise_val >= 5.0 / 6.0:
                    tile_map[(x, y)] = TileType.ROCK
                else:
                    tile_map[(x, y)] = TileType.GRASS

        if self.LOGGING:
            water_count = sum(1 for t in tile_map.values() if t == TileType.WATER)
            rock_count = sum(1 for t in tile_map.values() if t == TileType.ROCK)
            grass_count = sum(1 for t in tile_map.values() if t == TileType.GRASS)
            self.logger.info(
                f"Generated tile map: {grass_count} grass, {water_count} water, {rock_count} rock tiles"
            )

        return tile_map

    def _get_tile_type(self, x: float, y: float) -> TileType:
        """
        Get the tile type at a given continuous position.

        Args:
            x: X coordinate (continuous)
            y: Y coordinate (continuous)

        Returns:
            TileType at that position
        """
        # Convert continuous coordinates to grid coordinates
        grid_x = int(x) % self.width
        grid_y = int(y) % self.height

        return self.tile_map.get((grid_x, grid_y), TileType.GRASS)

    def _is_position_walkable(self, x: float, y: float) -> bool:
        """
        Check if a position is walkable (not water).

        Args:
            x: X coordinate
            y: Y coordinate

        Returns:
            True if agents can move to this position, False otherwise
        """
        return self._get_tile_type(x, y) != TileType.WATER

    def _can_spawn_food(self, x: float, y: float) -> bool:
        """
        Check if food can spawn at a given position (only on grass).

        Args:
            x: X coordinate
            y: Y coordinate

        Returns:
            True if food can spawn here, False otherwise
        """
        return self._get_tile_type(x, y) == TileType.GRASS

    def _create_agents(self, agent_type: str, count: int) -> List[Agent]:
        """
        Create a list of agents with random initial positions on walkable tiles.

        Args:
            agent_type: Type of agent ('rabbit' or 'wolf')
            count: Number of agents to create

        Returns:
            List of Agent objects
        """
        agents = []
        attempts = 0
        max_attempts = (
            count * 100
        )  # Thanks to gergo for inspiring me to do "try enough times and ittl work"

        while len(agents) < count and attempts < max_attempts:
            attempts += 1

            # Random position within bounds
            x = np.random.uniform(0, self.width)
            y = np.random.uniform(0, self.height)

            # Only place agent if position is walkable (not water)
            if self._is_position_walkable(x, y):
                # Random initial velocity (small magnitude)
                angle = np.random.uniform(0, 2 * np.pi)
                speed = np.random.uniform(0.5, 1.5)
                vx = speed * np.cos(angle)
                vy = speed * np.sin(angle)

                agents.append(Agent(x, y, vx, vy, agent_type))

        if self.LOGGING:
            self.logger.debug(
                f"Created {len(agents)} {agent_type}(s) in {attempts} attempts"
            )

        return agents

    def _get_distance(self, agent1: Agent, agent2: Agent) -> float:
        """Calculate Euclidean distance between two agents."""
        dx = agent1.x - agent2.x
        dy = agent1.y - agent2.y
        return np.sqrt(dx**2 + dy**2)

    def _get_distance_to_food(self, agent: Agent, food: Food) -> float:
        """Calculate Euclidean distance between an agent and food."""
        dx = agent.x - food.x
        dy = agent.y - food.y
        return np.sqrt(dx**2 + dy**2)

    def _apply_separation(
        self, agent: Agent, neighbors: List[Agent], separation_radius: float
    ) -> Tuple[float, float]:
        """
        Separation rule: Steer to avoid crowding local neighbors.

        Returns:
            Tuple of (steering_x, steering_y) forces
        """
        steer_x, steer_y = 0.0, 0.0

        for neighbor in neighbors:
            distance = self._get_distance(agent, neighbor)

            # If too close, move away
            if 0 < distance < separation_radius:
                # Direction away from neighbor
                diff_x = agent.x - neighbor.x
                diff_y = agent.y - neighbor.y

                # Weight by inverse distance (closer = stronger repulsion)
                weight = 1.0 / distance
                steer_x += diff_x * weight
                steer_y += diff_y * weight

        return steer_x, steer_y

    def _apply_alignment(
        self, agent: Agent, neighbors: List[Agent]
    ) -> Tuple[float, float]:
        """
        Alignment rule: Steer towards the average heading of local neighbors.

        Returns:
            Tuple of (steering_x, steering_y) forces
        """
        if not neighbors:
            return 0.0, 0.0

        # Calculate average velocity of neighbors
        avg_vx: float = float(np.mean([n.vx for n in neighbors]))
        avg_vy: float = float(np.mean([n.vy for n in neighbors]))

        # Steer towards average velocity
        steer_x = avg_vx - agent.vx
        steer_y = avg_vy - agent.vy

        return steer_x, steer_y

    def _apply_cohesion(
        self, agent: Agent, neighbors: List[Agent]
    ) -> Tuple[float, float]:
        """
        Cohesion rule: Steer towards the average position of local neighbors.

        Returns:
            Tuple of (steering_x, steering_y) forces
        """
        if not neighbors:
            return 0.0, 0.0

        # Calculate center of mass of neighbors
        center_x: float = float(np.mean([n.x for n in neighbors]))
        center_y: float = float(np.mean([n.y for n in neighbors]))

        # Steer towards center
        steer_x: float = center_x - agent.x
        steer_y: float = center_y - agent.y

        return steer_x, steer_y

    def _apply_predator_avoidance(
        self, rabbit: Agent, wolves: List[Agent], avoid_radius: float
    ) -> Tuple[float, float]:
        """
        Predator avoidance: Rabbits flee from nearby wolves.

        Returns:
            Tuple of (steering_x, steering_y) forces
        """
        steer_x, steer_y = 0.0, 0.0

        for wolf in wolves:
            distance = self._get_distance(rabbit, wolf)

            # If wolf is nearby, flee
            if distance < avoid_radius:

                # Direction away from wolf
                diff_x = rabbit.x - wolf.x
                diff_y = rabbit.y - wolf.y

                # Weight by inverse distance (closer = stronger flee response)
                weight = 1.0 / max(distance, 0.1)  # Avoid division by zero
                steer_x += diff_x * weight
                steer_y += diff_y * weight

        return steer_x, steer_y

    def _apply_prey_chasing(
        self, wolf: Agent, rabbits: List[Agent], chase_radius: float
    ) -> Tuple[float, float]:
        """
        Prey chasing: Wolves chase nearby rabbits.

        Returns:
            Tuple of (steering_x, steering_y) forces
        """
        steer_x, steer_y = 0.0, 0.0
        closest_distance = float("inf")
        closest_rabbit = None

        # Find the closest rabbit within chase radius
        for rabbit in rabbits:
            distance = self._get_distance(wolf, rabbit)
            if distance < chase_radius and distance < closest_distance:
                closest_distance = distance
                closest_rabbit = rabbit

        # Chase the closest rabbit
        if closest_rabbit:

            # Direction towards rabbit
            diff_x = closest_rabbit.x - wolf.x
            diff_y = closest_rabbit.y - wolf.y

            # Weight by inverse distance (closer = stronger chase)
            weight = 1.0 / max(closest_distance, 0.1)
            steer_x = diff_x * weight
            steer_y = diff_y * weight

        return steer_x, steer_y

    def _apply_food_seeking(
        self, rabbit: Agent, food_list: List[Food], seek_radius: float
    ) -> Tuple[float, float]:
        """
        Food seeking: Rabbits move towards nearby food.

        Returns:
            Tuple of (steering_x, steering_y) forces
        """
        steer_x, steer_y = 0.0, 0.0
        closest_distance = float("inf")
        closest_food = None

        # Find the closest food within seek radius
        for food in food_list:
            distance = self._get_distance_to_food(rabbit, food)
            if distance < seek_radius and distance < closest_distance:
                closest_distance = distance
                closest_food = food

        # Move towards the closest food
        if closest_food:
            # Direction towards food
            diff_x = closest_food.x - rabbit.x
            diff_y = closest_food.y - rabbit.y

            # Weight by inverse distance (closer = stronger attraction)
            weight = 1.0 / max(closest_distance, 0.1)
            steer_x = diff_x * weight
            steer_y = diff_y * weight

        return steer_x, steer_y

    def _limit_speed(
        self, vx: float, vy: float, max_speed: float
    ) -> Tuple[float, float]:
        """
        Limit velocity to maximum speed.

        Returns:
            Tuple of (limited_vx, limited_vy)
        """
        speed = np.sqrt(vx**2 + vy**2)

        if speed > max_speed:
            # Normalize and scale to max speed
            vx = (vx / speed) * max_speed
            vy = (vy / speed) * max_speed

        return vx, vy

    def _apply_boundary_avoidance(
        self, agent: Agent, margin: float = 10.0
    ) -> Tuple[float, float]:
        """
        Boundary avoidance: Steer away from edges of the map.

        Args:
            agent: The agent to check
            margin: Distance from boundary at which to start avoiding

        Returns:
            Tuple of (steering_x, steering_y) forces
        """
        steer_x, steer_y = 0.0, 0.0

        # Avoid left boundary
        if agent.x < margin:
            steer_x += (margin - agent.x) / margin

        # Avoid right boundary
        if agent.x > self.width - margin:
            steer_x -= (agent.x - (self.width - margin)) / margin

        # Avoid bottom boundary
        if agent.y < margin:
            steer_y += (margin - agent.y) / margin

        # Avoid top boundary
        if agent.y > self.height - margin:
            steer_y -= (agent.y - (self.height - margin)) / margin

        return steer_x, steer_y

    def _apply_water_avoidance(
        self, agent: Agent, avoid_radius: float = 5.0
    ) -> Tuple[float, float]:
        """
        Water avoidance: Steer away from nearby water tiles.

        Args:
            agent: The agent to check
            avoid_radius: How far to check for water tiles

        Returns:
            Tuple of (steering_x, steering_y) forces
        """
        steer_x, steer_y = 0.0, 0.0

        # Get agent's grid position
        agent_grid_x = int(agent.x)
        agent_grid_y = int(agent.y)

        # Check tiles within avoidance radius
        check_range = int(avoid_radius) + 1
        for dx in range(-check_range, check_range + 1):
            for dy in range(-check_range, check_range + 1):
                check_x = agent_grid_x + dx
                check_y = agent_grid_y + dy

                # Skip if out of bounds
                if (
                    check_x < 0
                    or check_x >= self.width
                    or check_y < 0
                    or check_y >= self.height
                ):
                    continue

                # Check if this tile is water
                if (
                    self.tile_map.get((check_x, check_y), TileType.GRASS)
                    == TileType.WATER
                ):
                    # Calculate distance from agent to center of water tile
                    tile_center_x = check_x + 0.5
                    tile_center_y = check_y + 0.5
                    dist_x = agent.x - tile_center_x
                    dist_y = agent.y - tile_center_y
                    distance = np.sqrt(dist_x**2 + dist_y**2)

                    # Only avoid if within radius
                    if distance < avoid_radius and distance > 0:
                        # Steer away from water, weighted by inverse distance
                        weight = (avoid_radius - distance) / (avoid_radius * distance)
                        steer_x += dist_x * weight
                        steer_y += dist_y * weight

        return steer_x, steer_y

    def spawn_food(self):
        """
        Randomly spawn food on grass tiles based on spawn probability.
        Each step, there's a chance for new food to appear at a random location.
        Only spawns on grass tiles.
        """
        # Check if we should spawn food this step
        if np.random.random() < self.food_spawn_probability:
            # Try to find a valid grass tile for food (with limited attempts)
            max_attempts = 50
            for _ in range(max_attempts):
                x = np.random.uniform(0, self.width)
                y = np.random.uniform(0, self.height)

                # Only spawn food on grass tiles
                if self._can_spawn_food(x, y):
                    self.food.append(Food(x, y))
                    if self.LOGGING:
                        self.logger.debug(
                            f"Spawned food at ({x:.2f}, {y:.2f}), total food: {len(self.food)}"
                        )
                    break  # Successfully spawned food

    def consume_food(self):
        """
        Remove food that has been eaten by rabbits.
        Food is consumed when a rabbit is within eating distance.
        """
        # Track which food items to remove (indices that will be eaten)
        food_to_remove: Set[int] = set()

        # Check each food item
        for food_idx, food in enumerate(self.food):
            # Check if any rabbit is close enough to eat this food
            for rabbit in self.rabbits:
                distance = self._get_distance_to_food(rabbit, food)

                # If rabbit is within eating distance, mark food for removal
                if distance < self.rabbit_params["food_eat_radius"]:
                    food_to_remove.add(food_idx)
                    break  # This food is eaten, no need to check more rabbits

        # Remove eaten food (iterate in reverse to avoid index issues)
        if self.LOGGING and food_to_remove:
            self.logger.debug(
                f"Consumed {len(food_to_remove)} food items, remaining: {len(self.food) - len(food_to_remove)}"
            )

        for idx in sorted(food_to_remove, reverse=True):
            del self.food[idx]

    def _apply_common_boids_forces(
        self,
        agent: Agent,
        all_agents: List[Agent],
        a_params: dict,
        params: dict,
    ) -> Tuple[float, float]:
        """
        Apply common boids forces (separation, alignment, cohesion, boundary, water).

        Args:
            agent: The agent to update
            all_agents: List of all agents of the same type
            params: Parameter dictionary for this agent type

        Returns:
            Tuple of (total_vx, total_vy) from common forces
        """
        # Find nearby neighbors
        neighbors = [
            other
            for other in all_agents
            if other != agent
            and self._get_distance(agent, other) < a_params["perception_radius"]
        ]

        # Apply core boids rules
        sep_x, sep_y = self._apply_separation(
            agent, neighbors, a_params["separation_radius"]
        )
        align_x, align_y = self._apply_alignment(agent, neighbors)
        coh_x, coh_y = self._apply_cohesion(agent, neighbors)

        # Apply map avoidance
        boundary_x, boundary_y = self._apply_boundary_avoidance(
            agent, params["boundary_avoid_margin"]
        )
        water_x, water_y = self._apply_water_avoidance(
            agent, params["water_avoid_radius"]
        )

        # Combine forces with weights
        total_vx = (
            agent.vx
            + sep_x * params["separation_weight"]
            + align_x * params["alignment_weight"]
            + coh_x * params["cohesion_weight"]
            + boundary_x * params["boundary_avoid_weight"]
            + water_x * params["water_avoid_weight"]
        )
        total_vy = (
            agent.vy
            + sep_y * params["separation_weight"]
            + align_y * params["alignment_weight"]
            + coh_y * params["cohesion_weight"]
            + boundary_y * params["boundary_avoid_weight"]
            + water_y * params["water_avoid_weight"]
        )

        return total_vx, total_vy

    def _update_agent_position(self, agent: Agent, vx: float, vy: float) -> None:
        """
        Update agent position with collision detection.

        Args:
            agent: The agent to update
            vx: New x velocity
            vy: New y velocity
        """
        # Update velocity
        agent.vx = vx
        agent.vy = vy

        # Calculate potential new position
        new_x = agent.x + agent.vx
        new_y = agent.y + agent.vy

        # Clamp position to boundaries
        new_x = max(0, min(self.width - 0.01, new_x))
        new_y = max(0, min(self.height - 0.01, new_y))

        # Water collision detection: check before moving
        if self._is_position_walkable(new_x, new_y):
            # Safe to move - update position
            agent.x = new_x
            agent.y = new_y
        else:
            # Collision with water detected!
            # Reverse and dampen velocity to create a "bounce" effect
            agent.vx *= -0.5
            agent.vy *= -0.5

    def update_rabbits(self):
        """Update all rabbit positions and velocities based on boids rules."""
        if self.LOGGING:
            self.logger.debug(f"Updating {len(self.rabbits)} rabbits")

        r_params = self.rabbit_params

        for rabbit in self.rabbits:
            # Apply common boids forces (separation, alignment, cohesion, boundary, water)
            total_vx, total_vy = self._apply_common_boids_forces(
                rabbit, self.rabbits, r_params, self.general_params
            )

            # Apply rabbit-specific forces
            # Predator avoidance
            avoid_x, avoid_y = self._apply_predator_avoidance(
                rabbit, self.wolves, r_params["predator_avoid_radius"]
            )

            # Food seeking
            food_x, food_y = self._apply_food_seeking(
                rabbit, self.food, r_params["food_seek_radius"]
            )

            # Add rabbit-specific forces to total
            total_vx += avoid_x * r_params["predator_avoid_weight"]
            total_vy += avoid_y * r_params["predator_avoid_weight"]
            total_vx += food_x * r_params["food_seek_weight"]
            total_vy += food_y * r_params["food_seek_weight"]

            # Limit to maximum speed
            limited_vx, limited_vy = self._limit_speed(
                total_vx, total_vy, r_params["max_speed"]
            )

            # Update position with collision detection
            self._update_agent_position(rabbit, limited_vx, limited_vy)

    def update_wolves(self):
        """Update all wolf positions and velocities based on boids rules."""
        if self.LOGGING:
            self.logger.debug(f"Updating {len(self.wolves)} wolves")

        params = self.wolf_params

        for wolf in self.wolves:
            # Apply common boids forces (separation, alignment, cohesion, boundary, water)
            total_vx, total_vy = self._apply_common_boids_forces(
                wolf, self.wolves, params, self.general_params
            )

            # Apply wolf-specific forces
            # Prey chasing
            chase_x, chase_y = self._apply_prey_chasing(
                wolf, self.rabbits, params["prey_chase_radius"]
            )

            # Add wolf-specific forces to total
            total_vx += chase_x * params["prey_chase_weight"]
            total_vy += chase_y * params["prey_chase_weight"]

            # Limit to maximum speed
            limited_vx, limited_vy = self._limit_speed(
                total_vx, total_vy, params["max_speed"]
            )

            # Update position with collision detection
            self._update_agent_position(wolf, limited_vx, limited_vy)

    def _update_populations(self):
        """
        Stochastic Discrete-time Lotka-Volterra update using integer populations.
        Births, deaths, and predation are treated as integer events probabilistically.
        It wasnt working with the regular Lotka-Volterra system because that assumes continuous time,
            -> it wasnt stable enough to use an approximator
            (at least with the euler method, maybe scipy or something has a faster better one, but is it really worth it do change?)
            -> it also want stable enough to just round to int populations each time
            -> with discrete time and non-stochastic it wanst interesting at all
        """

        # An important implementation note:
        # instead of just going agent by agent and deciding wether or not they should reproduce,
        # it was much more stable to just follow the equations to tell us
        # how many agents needed to die, and how many agents needed to spawn.
        #
        # Then its not really noticeable to instead do:
        # given the number of agents we need to kill, pick the ones closest to wolves and kill those,
        # and pick the most isolated wolves and kill those

        # Get current weather and stochasticity multiplier
        current_weather = self.weather.get_weather(self.current_timestep)
        weather_mult = get_weather_multiplier(current_weather)

        num_rabbits = self.population_histories["rabbit"][-1]
        num_wolves = self.population_histories["wolf"][-1]

        # All the explanatory variables for population counts
        food_spawn_prob = self.food_spawn_probability
        rabbit_seek_radius = self.rabbit_params["food_seek_radius"]
        wolf_max_speed = self.wolf_params["max_speed"]
        rabbit_max_speed = self.rabbit_params["max_speed"]
        wolfchase_radius = self.wolf_params["prey_chase_radius"]
        rabbitavoid_radius = self.rabbit_params["predator_avoid_radius"]

        # Parameters
        # The values 0.007, 0.032, and 0.00225 are to scale the default values into the valeus which I found that so far gave the most stability
        # The larger the values were the more unpredicable the simulation was, so its better to just scale the user stats down
        # rather than have them give tiny numbers. It doesnt make sense for example for wolf speed to be 200 or something
        # I pulled the relationships kind of out of nowwhere, they just seem to make sense

        # the growth of rabbits is directly proportional to how much food there is, weighted very little by their view radius
        rabbit_growth_rate = food_spawn_prob * (
            1 + (rabbit_seek_radius / 100)
        ) # 0.12 = α (ideal value found so far)


        # the wolf predation rate is proportional to the ratios of the agents max speeds and their chase/avoid radii
        wolf_predation_rate = 0.007 * (
            (wolf_max_speed / rabbit_max_speed)
            * (wolfchase_radius / rabbitavoid_radius)
        ) # 0.007 = β (ideal value found so far)

        # the rate of death of wolfs is proportional to their max speed
        wolf_death_rate = 0.032 * wolf_max_speed # 0.08 = γ (best value found so far)

        # the caloric value of a rabbit is inversely proportional to how much energy they burn trying to catch them
        rabbit_caloric_value = (
            0.00200 / wolf_max_speed
        )  # 0.0009 = δ (best value found so far)
        

        # Rabbit births
        rabbit_births = sum(
            1
            for _ in range(num_rabbits)
            if random.random() < rabbit_growth_rate * weather_mult
        )

        # Rabbit deaths
        rabbit_deaths = sum(
            1
            for _ in range(num_rabbits)
            if random.random() < wolf_predation_rate * num_wolves * weather_mult
        )

        # Wolf deaths
        wolf_deaths = sum(
            1
            for _ in range(num_wolves)
            if random.random() < wolf_death_rate * weather_mult
        )

        # Wolf births (depends also on how much energy they get from rabbits)
        wolf_births = sum(
            1
            for _ in range(num_rabbits)
            if random.random() < rabbit_caloric_value * num_wolves * weather_mult
        )

        # Update populations
        new_rabbits = max(num_rabbits + rabbit_births - rabbit_deaths, 0)
        new_wolves = max(num_wolves + wolf_births - wolf_deaths, 0)

        # Kill & spawn the needed rabbits & wolfs
        # TODO/Idea: instead of only adding or removing, instead remove rabbits, then add new rabbits, and same for wolfs
        self._update_agent_counts(new_rabbits, new_wolves)

        if self.LOGGING:
            self.logger.info(
                f"[{current_weather.upper()}] Rabbits: {num_rabbits} -> {new_rabbits} (+{rabbit_births}, -{rabbit_deaths}), "
                f"Wolves: {num_wolves} -> {new_wolves} (+{wolf_births}, -{wolf_deaths}), weather mult: {weather_mult:.2f}"
            )

        self.population_histories["rabbit"].append(new_rabbits)
        self.population_histories["wolf"].append(new_wolves)

    def _update_agent_counts(self, new_rabbits: int, new_wolves: int):
        """
        Update agent populations based on new counts.

        Removal strategy:
        - Rabbits: Remove those closest to wolves (caught by predators)
        - Wolves: Remove those furthest from all rabbits (starved)

        Args:
            new_rabbits: Target number of rabbits
            new_wolves: Target number of wolves
        """
        if self.LOGGING:
            self.logger.debug(
                f"Updating agent counts: rabbits {len(self.rabbits)} -> {new_rabbits}, wolves {len(self.wolves)} -> {new_wolves}"
            )

        # Handle rabbit population changes
        current_rabbits = len(self.rabbits)
        delta_rabbits = new_rabbits - current_rabbits

        if delta_rabbits < 0:
            # Kill rabbits closest to wolves
            num_to_remove = min(-delta_rabbits, current_rabbits)

            # Calculate minimum distance to any wolf for each rabbit
            rabbit_danger_scores = [
                (
                    idx,
                    min(
                        (self._get_distance(rabbit, wolf) for wolf in self.wolves),
                        default=float("inf"),
                    ),
                )
                for idx, rabbit in enumerate(self.rabbits)
            ]

            # Sort by distance (ascending) - closest to wolves die first
            rabbit_danger_scores.sort(key=lambda x: x[1])

            # Get indices of rabbits to remove
            dead_rabbit_indices = set(
                idx for idx, _ in rabbit_danger_scores[:num_to_remove]
            )
            self.rabbits = [
                rabbit
                for idx, rabbit in enumerate(self.rabbits)
                if idx not in dead_rabbit_indices
            ]
        elif delta_rabbits > 0:
            # Spawn new rabbits adjacent to existing rabbits
            for _ in range(delta_rabbits):
                if self.rabbits:
                    # Pick a random existing rabbit as the parent
                    parent = random.choice(self.rabbits)

                    # Try to spawn adjacent to parent (within a small radius)
                    max_attempts = 20
                    for _ in range(max_attempts):
                        # Random offset within small radius (1-3 units)
                        angle = np.random.uniform(0, 2 * np.pi)
                        distance = np.random.uniform(1, 3)
                        new_x = parent.x + distance * np.cos(angle)
                        new_y = parent.y + distance * np.sin(angle)

                        # Clamp to boundaries
                        new_x = max(0, min(self.width - 0.01, new_x))
                        new_y = max(0, min(self.height - 0.01, new_y))

                        # Check if position is walkable
                        if self._is_position_walkable(new_x, new_y):
                            # Create rabbit with small random velocity
                            vel_angle = np.random.uniform(0, 2 * np.pi)
                            speed = np.random.uniform(0.5, 1.5)
                            vx = speed * np.cos(vel_angle)
                            vy = speed * np.sin(vel_angle)
                            self.rabbits.append(Agent(new_x, new_y, vx, vy, "rabbit"))
                            break
                else:
                    # Fallback: if no rabbits exist, spawn randomly
                    new_rabbit = self._create_agents("rabbit", 1)
                    if new_rabbit:
                        self.rabbits.extend(new_rabbit)

        # Handle wolf population changes
        current_wolves = len(self.wolves)
        delta_wolves = new_wolves - current_wolves

        if delta_wolves < 0:
            # Kill wolves furthest from all rabbits (starvation)
            num_to_remove = min(-delta_wolves, current_wolves)

            # Calculate minimum distance to any rabbit for each wolf
            wolf_starvation_scores = [
                (
                    idx,
                    min(
                        (self._get_distance(wolf, rabbit) for rabbit in self.rabbits),
                        default=float("inf"),
                    ),
                )
                for idx, wolf in enumerate(self.wolves)
            ]

            # Sort by distance (descending) - furthest from rabbits die first
            wolf_starvation_scores.sort(key=lambda x: x[1], reverse=True)

            # Get indices of wolves to remove
            dead_wolf_indices = set(
                idx for idx, _ in wolf_starvation_scores[:num_to_remove]
            )
            self.wolves = [
                wolf
                for idx, wolf in enumerate(self.wolves)
                if idx not in dead_wolf_indices
            ]
        elif delta_wolves > 0:
            # Spawn new wolves adjacent to existing wolves
            for _ in range(delta_wolves):
                if self.wolves:
                    # Pick a random existing wolf as the parent
                    parent = random.choice(self.wolves)

                    # Try to spawn adjacent to parent (within a small radius)
                    max_attempts = 20
                    for _ in range(max_attempts):
                        # Random offset within small radius (1-3 units)
                        angle = np.random.uniform(0, 2 * np.pi)
                        distance = np.random.uniform(1, 3)
                        new_x = parent.x + distance * np.cos(angle)
                        new_y = parent.y + distance * np.sin(angle)

                        # Clamp to boundaries
                        new_x = max(0, min(self.width - 0.01, new_x))
                        new_y = max(0, min(self.height - 0.01, new_y))

                        # Check if position is walkable
                        if self._is_position_walkable(new_x, new_y):
                            # Create wolf with small random velocity
                            vel_angle = np.random.uniform(0, 2 * np.pi)
                            speed = np.random.uniform(0.5, 1.5)
                            vx = speed * np.cos(vel_angle)
                            vy = speed * np.sin(vel_angle)
                            self.wolves.append(Agent(new_x, new_y, vx, vy, "wolf"))
                            break
                else:
                    # Fallback: if no wolves exist, spawn randomly
                    new_wolf = self._create_agents("wolf", 1)
                    if new_wolf:
                        self.wolves.extend(new_wolf)

    def step(self):
        """
        Execute one simulation step.
        Updates all agents, spawns food, and handles food consumption.
        """
        if self.LOGGING:
            self.logger.info(f"=== Step {self.current_timestep} ===")

        # Spawn new food (random chance)
        self.spawn_food()

        # update population dynamics (which happens as a result of the movements from last timestep)
        self._update_populations()

        # Update all agents
        self.update_rabbits()
        self.update_wolves()

        # Remove food that has been eaten by rabbits
        self.consume_food()

        # Increment timestep for weather tracking
        self.current_timestep += 1

        if self.LOGGING:
            self.logger.info(
                f"Step {self.current_timestep - 1} complete: {Fore.GREEN}{len(self.rabbits)}{Fore.RESET} rabbits, {Fore.RED}{len(self.wolves)}{Fore.RESET} wolves, {len(self.food)} food"
            )

    def get_positions(
        self,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Get current positions of all agents and food.

        Returns:
            Tuple of (rabbit_x, rabbit_y, wolf_x, wolf_y, food_x, food_y) as numpy arrays
        """
        rabbit_x = np.array([r.x for r in self.rabbits])
        rabbit_y = np.array([r.y for r in self.rabbits])
        wolf_x = np.array([w.x for w in self.wolves])
        wolf_y = np.array([w.y for w in self.wolves])
        food_x = np.array([f.x for f in self.food])
        food_y = np.array([f.y for f in self.food])

        return rabbit_x, rabbit_y, wolf_x, wolf_y, food_x, food_y

    def get_tile_positions(
        self,
    ) -> Tuple[
        Tuple[np.ndarray, np.ndarray],
        Tuple[np.ndarray, np.ndarray],
        Tuple[np.ndarray, np.ndarray],
    ]:
        """
        Get positions of all tiles by type for visualization.

        Returns:
            Tuple of ((grass_x, grass_y), (water_x, water_y), (rock_x, rock_y))
        """
        grass_positions = []
        water_positions = []
        rock_positions = []

        for (x, y), tile_type in self.tile_map.items():
            if tile_type == TileType.GRASS:
                grass_positions.append((x + 0.5, y + 0.5))  # Center of tile
            elif tile_type == TileType.WATER:
                water_positions.append((x + 0.5, y + 0.5))
            elif tile_type == TileType.ROCK:
                rock_positions.append((x + 0.5, y + 0.5))

        # Convert to numpy arrays
        grass_x, grass_y = (
            (
                np.array([p[0] for p in grass_positions]),
                np.array([p[1] for p in grass_positions]),
            )
            if grass_positions
            else (np.array([]), np.array([]))
        )
        water_x, water_y = (
            (
                np.array([p[0] for p in water_positions]),
                np.array([p[1] for p in water_positions]),
            )
            if water_positions
            else (np.array([]), np.array([]))
        )
        rock_x, rock_y = (
            (
                np.array([p[0] for p in rock_positions]),
                np.array([p[1] for p in rock_positions]),
            )
            if rock_positions
            else (np.array([]), np.array([]))
        )

        return (grass_x, grass_y), (water_x, water_y), (rock_x, rock_y)


def create_animation(
    simulation: SimulationState,
    num_frames: int = 200,
    interval: int = 50,
    filename: str = "boids_simulation.gif",
):
    """
    Create an animated visualization of the simulation.

    Args:
        simulation: BoidsSimulation instance
        num_frames: Number of frames to generate
        interval: Milliseconds between frames
        filename: Output filename for the animation
    """
    fig, ax = plt.subplots(figsize=(12, 12))
    ax.set_xlim(0, simulation.width)
    ax.set_ylim(0, simulation.height)
    ax.set_aspect("equal")
    ax.set_title("Boids Simulation: Rabbits | Wolves | Food | Tiles", fontsize=14)
    ax.set_xlabel("X Position")
    ax.set_ylabel("Y Position")

    # Draw tile background first (so agents appear on top)
    (grass_x, grass_y), (water_x, water_y), (rock_x, rock_y) = (
        simulation.get_tile_positions()
    )

    # Draw tiles as background squares
    ax.scatter(
        grass_x, grass_y, c="lightgreen", s=100, marker="s", alpha=0.3, label="Grass"
    )
    ax.scatter(water_x, water_y, c="blue", s=100, marker="s", alpha=0.4, label="Water")
    ax.scatter(rock_x, rock_y, c="gray", s=100, marker="s", alpha=0.4, label="Rock")

    # Initialize scatter plots for rabbits, wolves, and food
    rabbit_x, rabbit_y, wolf_x, wolf_y, food_x, food_y = simulation.get_positions()

    rabbit_scatter = ax.scatter(
        rabbit_x,
        rabbit_y,
        c="green",
        s=40,
        alpha=0.9,
        label="Rabbits",
        edgecolors="darkgreen",
    )
    wolf_scatter = ax.scatter(
        wolf_x, wolf_y, c="red", s=60, alpha=0.9, label="Wolves", edgecolors="darkred"
    )
    food_scatter = ax.scatter(
        food_x,
        food_y,
        c="orange",
        s=50,
        alpha=0.8,
        marker="*",
        label="Food",
        edgecolors="darkorange",
    )

    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.2)

    def update(frame):
        """Update function called for each animation frame."""

        # Try to save whatever is salvageable 🙏🌹
        if simulation.sim_ended():
            return rabbit_scatter, wolf_scatter, food_scatter

        # Step the simulation
        simulation.step()

        # Get new positions
        rabbit_x, rabbit_y, wolf_x, wolf_y, food_x, food_y = simulation.get_positions()

        # Update scatter plots
        rabbit_scatter.set_offsets(np.c_[rabbit_x, rabbit_y])
        wolf_scatter.set_offsets(np.c_[wolf_x, wolf_y])
        food_scatter.set_offsets(np.c_[food_x, food_y])

        return rabbit_scatter, wolf_scatter, food_scatter

    # Create animation
    anim = animation.FuncAnimation(
        fig, update, frames=num_frames, interval=interval, blit=True
    )

    # Save as GIF
    print("Generating animation... This may take a moment.")
    import time
    s = time.time()
    anim.save(filename, writer="pillow", fps=20)
    e = time.time()
    print(f" time take - {e - s}")
    print(f"Animation saved to {filename}")

    plt.close()


def plot_population_history(rabbits, wolves):
    """
    Plots the population histories of rabbits and wolves over time.

    Parameters:
    - rabbits: list of int, rabbit population over time
    - wolves: list of int, wolf population over time
    """
    # Time axis
    time = list(range(len(rabbits)))

    plt.figure(figsize=(10, 6))
    plt.plot(time, rabbits, label="Rabbits", color="orange", linewidth=2)
    plt.plot(time, wolves, label="Wolves", color="gray", linewidth=2)

    plt.xlabel("Time Steps")
    plt.ylabel("Population")
    plt.title("Predator-Prey Population Dynamics")
    plt.legend()
    plt.grid(True)
    plt.savefig("population_histories.png")


def main():
    """Run the simulation and create visualization."""
    # Create simulation instance
    print("Initializing simulation...")

    # Get default params and customize as needed
    params = SimulationState.get_default_params()

    sim = SimulationState(params, enable_logging=True)

    print(
        f"Weather system initialized: City={sim.weather.city}, Random={sim.weather.use_random}"
    )

    # Create animated visualization
    create_animation(
        simulation=sim,
        num_frames=150,  # 150 frames
        interval=50,  # 50ms between frames (20 fps)
        filename="boids_simulation.gif",
    )

    plot_population_history(
        sim.population_histories["rabbit"], sim.population_histories["wolf"]
    )

    print("Simulation complete!")


if __name__ == "__main__":
    main()
