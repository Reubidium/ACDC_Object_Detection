

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(config_path):
    """Load a JSON object, explaining errors before falling back to defaults."""
    config_path = Path(config_path)
    print(f"Attempting to read configuration from {config_path}")
    try:
        with config_path.open("r", encoding="utf-8") as file:
            config = json.load(file)

        if not isinstance(config, dict):
            raise ValueError("The JSON must contain an object.")

        print("Configuration loaded successfully.")
    except (OSError, ValueError) as error:
        print(f"Could not load configuration. Reason: {error}")
        config = {}

    return config