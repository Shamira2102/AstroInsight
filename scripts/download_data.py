import requests
import json
from pathlib import Path

URL = "https://ssd-api.jpl.nasa.gov/cad.api?body=Earth&neo=true&diameter=true&dist-max=0.05"

OUTPUT = Path("data/raw/nasa_neo_raw.json")

print("Downloading NASA/JPL asteroid data...")

response = requests.get(URL, timeout=60)
response.raise_for_status()

data = response.json()

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT, "w", encoding="utf-8") as file:
    json.dump(data, file, indent=2)

print("Download completed successfully.")
print(f"Saved to: {OUTPUT}")