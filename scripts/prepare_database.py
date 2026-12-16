import pandas as pd
from pathlib import Path

INPUT = Path("data/cleaned/nasa_neo_cleaned.csv")

ASTEROIDS_OUTPUT = Path("data/cleaned/asteroids.csv")
APPROACHES_OUTPUT = Path("data/cleaned/close_approaches.csv")

print("Loading cleaned data...")

df = pd.read_csv(INPUT)

# Create unique asteroid records
asteroids = (
    df[
        [
            "neo_id",
            "name",
            "absolute_magnitude",
            "diameter_min_km",
            "diameter_max_km",
            "orbiting_body",
            "is_hazardous",
        ]
    ]
    .drop_duplicates(subset=["neo_id"])
    .rename(
        columns={
            "neo_id": "asteroid_id",
            "name": "asteroid_name",
            "is_hazardous": "is_potentially_hazardous",
        }
    )
)

# Create close-approach records
approaches = df[
    [
        "neo_id",
        "relative_velocity_kmh",
        "miss_distance_km",
    ]
].rename(columns={"neo_id": "asteroid_id"})

# Save files
asteroids.to_csv(ASTEROIDS_OUTPUT, index=False)
approaches.to_csv(APPROACHES_OUTPUT, index=False)

print("Database files created successfully.")
print(f"Unique asteroids: {len(asteroids)}")
print(f"Close approaches: {len(approaches)}")
print(f"Asteroids file: {ASTEROIDS_OUTPUT}")
print(f"Approaches file: {APPROACHES_OUTPUT}")