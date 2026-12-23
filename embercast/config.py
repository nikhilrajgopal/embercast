from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"

# Reporting coverage grew about sixfold from 2014 to 2025, so earlier years
# would teach a model about paperwork rather than fire.
FIRST_YEAR = 2021

# Split by time, never at random: neighbouring days and cells look alike, so a
# random split would leak the answers.
TRAIN_YEARS = (2021, 2022, 2023)
VALIDATION_YEARS = (2024,)
TEST_YEARS = (2025,)  # look at this once, at the end

# gridMET's grid is 1/24 degree. Every 6th point gives cells of 0.25 degrees,
# roughly 28 km north to south.
STRIDE = 6
BOUNDS = {"north": 42.1, "south": 32.4, "west": -124.6, "east": -114.0}

# our name -> (gridMET dataset, variable inside it)
WEATHER = {
    "energy_release": ("erc", "daily_mean_energy_release_component-g"),
    "vapor_deficit": ("vpd", "daily_mean_vapor_pressure_deficit"),
    "wind_speed": ("vs", "daily_mean_wind_speed"),
    "fuel_moisture": ("fm100", "dead_fuel_moisture_100hr"),
    "max_temp": ("tmmx", "daily_maximum_temperature"),
    "min_humidity": ("rmin", "daily_minimum_relative_humidity"),
    "rain": ("pr", "precipitation_amount"),
}
