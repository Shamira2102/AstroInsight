import pandas as pd
from pathlib import Path

INPUT = Path("data/raw/nasa_neo_1910_2024.csv")
OUTPUT = Path("data/cleaned/nasa_neo_cleaned.csv")

print("Loading raw NASA NEO data...")

df = pd.read_csv(INPUT)

# Standardize column names
df.columns = [
    "neo_id",
    "name",
    "absolute_magnitude",
    "diameter_min_km",
    "diameter_max_km",
    "orbiting_body",
    "relative_velocity_kmh",
    "miss_distance_km",
    "is_hazardous"
]

# Clean text fields
df["name"] = df["name"].astype(str).str.strip()
df["orbiting_body"] = df["orbiting_body"].astype(str).str.strip()

# Ensure boolean consistency
df["is_hazardous"] = df["is_hazardous"].astype(bool)

# Remove duplicate rows
df = df.drop_duplicates()

# Save cleaned dataset
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT, index=False)

print("Cleaning completed successfully.")
print(f"Rows: {len(df)}")
print(f"Columns: {len(df.columns)}")
print(f"Saved to: {OUTPUT}")
print(f"Missing values: {df.isnull().sum().sum()}")