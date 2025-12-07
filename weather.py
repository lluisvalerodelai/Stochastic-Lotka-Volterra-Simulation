"""
Simple Weather System for Population Dynamics
Provides weather states that affect rabbit and wolf population parameters.
"""

import random
import requests
from enum import StrEnum
from typing import Optional


# City coordinates for weather data
CITY_COORDINATES = {
    "Madrid": (40.42, -3.70),
    "Budapest": (47.50, 19.04),
    "Berlin": (52.52, 13.41),
    "Amsterdam": (52.37, 4.90),
    "Ankara": (39.93, 32.86),
}


class WeatherState(StrEnum):
    """Different weather conditions that affect the simulation."""

    # Default weather, no special effects
    DEFAULT = "default"

    # Sunny: Increases rabbit birth rate (more food growth)
    SUNNY = "sunny"

    # Rainy: Decreases both rabbit and wolf birth rates
    RAINING = "raining"

    # Foggy: Decreases wolf hunting success (lower predation)
    FOGGY = "foggy"

    # Storming: Decreases rabbit birth rate, increases wolf death rate
    STORMING = "storming"


class SimpleWeather:
    """
    Simplified weather system for the simulation.
    Can use real weather data from API or random weather for testing.
    """

    # Mapping from Open-Meteo weather codes to our weather states
    WEATHER_CODE_MAP = {
        # Clear/Sunny (codes 0-3)
        0: WeatherState.SUNNY,
        1: WeatherState.SUNNY,
        2: WeatherState.SUNNY,
        3: WeatherState.SUNNY,
        # Foggy (codes 45, 48)
        45: WeatherState.FOGGY,
        48: WeatherState.FOGGY,
        # Rainy (codes 51-67)
        51: WeatherState.RAINING,
        53: WeatherState.RAINING,
        55: WeatherState.RAINING,
        56: WeatherState.RAINING,
        57: WeatherState.RAINING,
        61: WeatherState.RAINING,
        63: WeatherState.RAINING,
        65: WeatherState.RAINING,
        66: WeatherState.RAINING,
        67: WeatherState.RAINING,
        # Stormy (codes 80-99 - thunderstorms, etc)
        80: WeatherState.STORMING,
        81: WeatherState.STORMING,
        82: WeatherState.STORMING,
        85: WeatherState.STORMING,
        86: WeatherState.STORMING,
        95: WeatherState.STORMING,
        96: WeatherState.STORMING,
        99: WeatherState.STORMING,
    }

    def __init__(self, city: Optional[str] = None, use_random: bool = True):
        """
        Initialize weather system.

        Args:
            city: City name for weather data (must be in CITY_COORDINATES)
            use_random: If True, generate random weather instead of using API
        """
        self.city = city
        self.use_random = use_random
        self._weather_data: list[int] = []
        self._current_state: WeatherState = WeatherState.DEFAULT

        # Get coordinates from city name
        if city and city in CITY_COORDINATES:
            self.latitude, self.longitude = CITY_COORDINATES[city]
        else:
            self.latitude, self.longitude = None, None

        # Fetch API data if not using random weather
        if not use_random and self.latitude is not None:
            self._fetch_weather_data()

    def _fetch_weather_data(self) -> None:
        """Fetch weather data from Open-Meteo API."""
        try:
            response = requests.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": self.latitude,
                    "longitude": self.longitude,
                    "hourly": "weather_code",
                },
            )
            response.raise_for_status()
            data = response.json()
            self._weather_data = data["hourly"]["weather_code"]
            print(f"Fetched {len(self._weather_data)} hours of weather data")
        except Exception as e:
            print(f"Failed to fetch weather data: {e}. Using random weather.")
            self.use_random = True

    def get_weather(self, timestep: int) -> WeatherState:
        """
        Get weather state for a given timestep.

        Args:
            timestep: Current simulation timestep

        Returns:
            WeatherState for this timestep
        """
        if self.use_random:
            # Generate random weather
            self._current_state = random.choice(list(WeatherState))
        else:
            # Use API data (cycle through if we exceed the data length)
            if not self._weather_data:
                self._current_state = WeatherState.DEFAULT
            else:
                idx = timestep % len(self._weather_data)
                weather_code = self._weather_data[idx]
                self._current_state = self.WEATHER_CODE_MAP.get(
                    weather_code, WeatherState.DEFAULT
                )

        return self._current_state

    @property
    def current_state(self) -> WeatherState:
        """Get the current weather state."""
        return self._current_state


def get_weather_multiplier(weather: WeatherState) -> float:
    """
    Get a small multiplier based on weather.

    The effects are tiny because of how insanely sensitive the simulations stability 
    is to changes in parameters. They dont need to be bigger because even with just this its already a huge effect

    A value > 1.0 increases the probability of events occurring.
    A value < 1.0 decreases the probability of events occurring.

    Args:
        weather: Current weather state

    Returns:
        Multiplier value (typically between 0.85 and 1.15)
    """
    if weather == WeatherState.SUNNY:
        # Sunny: Slightly better conditions for rabbits
        return 1.10  # 10% increase in probabilities

    elif weather == WeatherState.RAINING:
        # Rainy: Slightly worse conditions overall
        return 0.95  # 5% decrease in probabilities

    elif weather == WeatherState.FOGGY:
        # Foggy: Slightly reduced hunting success
        return 0.92  # 8% decrease in probabilities

    elif weather == WeatherState.STORMING:
        # Storming: Harsher conditions
        return 0.85  # 15% decrease in probabilities

    else:  # DEFAULT
        # Normal weather, no modifier
        return 1.0
