"""Central configuration, paths, and constants for the Weather Trend Forecasting project."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "GlobalWeatherRepository.csv"
CLEAN_DATA_PATH = DATA_DIR / "cleaned_weather.csv"

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

PM_ACCELERATOR_TITLE = "Product Manager Accelerator (PM Accelerator)"
PM_ACCELERATOR_URL = "https://www.pmaccelerator.io"
PM_ACCELERATOR_MISSION = (
    "The Product Manager Accelerator Program is designed to support PM professionals "
    "through every stage of their careers—from aspiring product managers and career switchers "
    "to experienced leaders—by helping them master product management, build real-world AI "
    "and technical product portfolios, and land top-tier product roles."
)

REDUNDANT_IMPERIAL_COLS = [
    "temperature_fahrenheit",
    "feels_like_fahrenheit",
    "wind_mph",
    "gust_mph",
    "pressure_in",
    "precip_in",
    "visibility_miles",
]

AIR_QUALITY_COLS = [
    "air_quality_Carbon_Monoxide",
    "air_quality_Ozone",
    "air_quality_Nitrogen_dioxide",
    "air_quality_Sulphur_dioxide",
    "air_quality_PM2.5",
    "air_quality_PM10",
    "air_quality_us-epa-index",
    "air_quality_gb-defra-index",
]

AIR_QUALITY_CONCENTRATION_COLS = [
    "air_quality_Carbon_Monoxide",
    "air_quality_Ozone",
    "air_quality_Nitrogen_dioxide",
    "air_quality_Sulphur_dioxide",
    "air_quality_PM2.5",
    "air_quality_PM10",
]

# Physical bounds used to detect extreme sensor glitches before anomaly analysis
PHYSICAL_BOUNDS = {
    "temperature_celsius": (-60.0, 60.0),
    "feels_like_celsius": (-70.0, 70.0),
    "wind_kph": (0.0, 250.0),
    "gust_kph": (0.0, 320.0),
    "pressure_mb": (870.0, 1085.0),
    "precip_mm": (0.0, 500.0),
    "humidity": (0.0, 100.0),
    "cloud": (0.0, 100.0),
    "visibility_km": (0.0, 100.0),
    "uv_index": (0.0, 20.0),
}

SOUTH_AMERICA_COUNTRIES = {
    "Argentina", "Bolivia", "Brazil", "Chile", "Colombia", "Ecuador",
    "Guyana", "Paraguay", "Peru", "Suriname", "Uruguay", "Venezuela",
}

RANDOM_SEED = 42
