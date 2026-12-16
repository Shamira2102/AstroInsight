import csv
import math
import time
from pathlib import Path

import requests


# ---------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------

JPL_URL = "https://ssd-api.jpl.nasa.gov/cad.api"

# Your existing dataset covers 1910-2024.
DATE_MIN = "1910-01-01"
DATE_MAX = "2024-12-31"

# JPL returns velocity in km/s.
# Your database stores velocity in km/h.
KM_S_TO_KM_H = 3600.0

# JPL returns distance in AU.
# Your database stores distance in km.
AU_TO_KM = 149597870.7

PAGE_SIZE = 5000

BASE_DIR = Path(__file__).resolve().parent.parent

ASTEROIDS_FILE = (
    BASE_DIR
    / "data"
    / "cleaned"
    / "asteroids.csv"
)

APPROACHES_FILE = (
    BASE_DIR
    / "data"
    / "cleaned"
    / "close_approaches.csv"
)

OUTPUT_FILE = (
    BASE_DIR
    / "data"
    / "cleaned"
    / "close_approaches_with_dates.csv"
)


# ---------------------------------------------------------
# HELPERS
# ---------------------------------------------------------

def normalize_name(name):
    """
    Convert:

        (2024 AV2)

    into:

        2024 AV2

    This matches the JPL 'des' field.
    """

    if not name:
        return ""

    return (
        str(name)
        .strip()
        .replace("(", "")
        .replace(")", "")
        .strip()
    )


def fetch_jpl_page(offset):
    params = {
        "date-min": DATE_MIN,
        "date-max": DATE_MAX,
        "body": "Earth",
        "neo": "true",
        "dist-max": "1",
        "sort": "date",
        "limit": PAGE_SIZE,
        "limit-from": offset,
    }

    response = requests.get(
        JPL_URL,
        params=params,
        timeout=60,
    )

    response.raise_for_status()

    payload = response.json()

    signature = payload.get("signature", {})
    version = signature.get("version")

    if version != "1.5":
        raise RuntimeError(
            f"Unexpected JPL API version: {version}"
        )

    return payload


# ---------------------------------------------------------
# LOAD ASTEROID DATA
# ---------------------------------------------------------

print("Loading local asteroid data...")

asteroids = {}

with open(
    ASTEROIDS_FILE,
    "r",
    encoding="utf-8-sig",
    newline=""
) as f:

    reader = csv.DictReader(f)

    for row in reader:

        name = normalize_name(
            row["asteroid_name"]
        )

        asteroids[name] = row


print(
    f"Asteroids loaded: {len(asteroids):,}"
)


# ---------------------------------------------------------
# BUILD ASTEROID ID -> NAME MAP
# ---------------------------------------------------------

asteroid_id_to_name = {}

for name, row in asteroids.items():

    asteroid_id = str(
        row["asteroid_id"]
    )

    asteroid_id_to_name[asteroid_id] = name


# ---------------------------------------------------------
# LOAD LOCAL CLOSE APPROACHES
# ---------------------------------------------------------

print("Loading local close-approach data...")

approaches = []

with open(
    APPROACHES_FILE,
    "r",
    encoding="utf-8-sig",
    newline=""
) as f:

    reader = csv.DictReader(f)

    for row_number, row in enumerate(
        reader,
        start=1
    ):

        asteroid_id = str(
            row["asteroid_id"]
        )

        row["_approach_id"] = row_number

        row["_name"] = asteroid_id_to_name.get(
            asteroid_id,
            ""
        )

        row["_velocity"] = float(
            row["relative_velocity_kmh"]
        )

        row["_distance"] = float(
            row["miss_distance_km"]
        )

        approaches.append(row)


print(
    f"Close approaches loaded: "
    f"{len(approaches):,}"
)


# ---------------------------------------------------------
# VERIFY LOCAL APPROACH IDs
# ---------------------------------------------------------

if len(approaches) != 338199:

    print()
    print(
        "WARNING: Expected 338,199 local approach rows "
        f"but found {len(approaches):,}."
    )

    print(
        "The script will continue, but the local row "
        "count differs from the Supabase table."
    )

    print()


# ---------------------------------------------------------
# GROUP LOCAL APPROACHES BY ASTEROID
# ---------------------------------------------------------

local_by_name = {}

for index, row in enumerate(approaches):

    name = row["_name"]

    if not name:
        continue

    local_by_name.setdefault(
        name,
        []
    ).append(index)


print(
    f"Asteroids with approach records: "
    f"{len(local_by_name):,}"
)


# ---------------------------------------------------------
# FETCH JPL DATA
# ---------------------------------------------------------

print()
print(
    "Fetching JPL close-approach data..."
)

print(
    f"Date range: "
    f"{DATE_MIN} -> {DATE_MAX}"
)

print()

jpl_records = []

offset = 0

while True:

    print(
        f"Requesting JPL records "
        f"{offset:,} -> ..."
    )

    payload = fetch_jpl_page(
        offset
    )

    rows = payload.get(
        "data",
        []
    )

    total = payload.get(
        "total",
        0
    )

    if not rows:
        break

    for row in rows:

        # JPL CAD fields:
        #
        # 0  des
        # 1  orbit_id
        # 2  jd
        # 3  cd
        # 4  dist
        # 5  dist_min
        # 6  dist_max
        # 7  v_rel
        # 8  v_inf
        # 9  t_sigma_f
        # 10 h

        designation = normalize_name(
            row[0]
        )

        approach_date = row[3]

        dist_au = float(
            row[4]
        )

        velocity_kms = float(
            row[7]
        )

        # Convert JPL units to database units.
        distance_km = (
            dist_au
            * AU_TO_KM
        )

        velocity_kmh = (
            velocity_kms
            * KM_S_TO_KM_H
        )

        jpl_records.append({
            "name": designation,
            "date": approach_date,
            "velocity": velocity_kmh,
            "distance": distance_km,
        })

    offset += len(rows)

    print(
        f"  downloaded: "
        f"{offset:,} / {total:,}"
    )

    if offset >= total:
        break

    time.sleep(0.2)


print()

print(
    f"JPL records downloaded: "
    f"{len(jpl_records):,}"
)


# ---------------------------------------------------------
# MATCH JPL RECORDS TO LOCAL RECORDS
# ---------------------------------------------------------

print()
print(
    "Matching JPL records to local records..."
)
print()

matched = 0
ambiguous = 0
unmatched = 0

# Prevent one local database record from receiving
# multiple JPL dates.
used_local_rows = set()


for number, jpl in enumerate(
    jpl_records,
    start=1
):

    name = jpl["name"]

    candidate_indices = local_by_name.get(
        name,
        []
    )

    if not candidate_indices:

        unmatched += 1

        continue


    # -----------------------------------------------------
    # Find the closest local record.
    # -----------------------------------------------------

    best_index = None
    best_score = math.inf

    for index in candidate_indices:

        # Do not reuse a local approach record.
        if index in used_local_rows:
            continue

        local = approaches[index]

        velocity_diff = abs(
            local["_velocity"]
            - jpl["velocity"]
        )

        distance_diff = abs(
            local["_distance"]
            - jpl["distance"]
        )

        # Relative errors make the two measurements
        # comparable even though their scales differ.

        velocity_error = (
            velocity_diff
            / max(
                abs(jpl["velocity"]),
                1.0
            )
        )

        distance_error = (
            distance_diff
            / max(
                abs(jpl["distance"]),
                1.0
            )
        )

        score = (
            velocity_error
            + distance_error
        )

        if score < best_score:

            best_score = score
            best_index = index


    # No unused candidate found.
    if best_index is None:

        ambiguous += 1

        continue


    # -----------------------------------------------------
    # Verify the candidate is actually close enough.
    # -----------------------------------------------------

    local = approaches[best_index]

    velocity_diff = abs(
        local["_velocity"]
        - jpl["velocity"]
    )

    distance_diff = abs(
        local["_distance"]
        - jpl["distance"]
    )

    velocity_relative_error = (
        velocity_diff
        / max(
            abs(jpl["velocity"]),
            1.0
        )
    )

    distance_relative_error = (
        distance_diff
        / max(
            abs(jpl["distance"]),
            1.0
        )
    )


    # Conservative threshold:
    #
    # velocity difference <= 1%
    # distance difference <= 1%

    if (
        velocity_relative_error <= 0.01
        and distance_relative_error <= 0.01
    ):

        approaches[best_index][
            "approach_date"
        ] = jpl["date"]

        used_local_rows.add(
            best_index
        )

        matched += 1

    else:

        unmatched += 1


    # Progress message every 10,000 records.

    if number % 10000 == 0:

        print(
            f"Processed {number:,} JPL records | "
            f"matched={matched:,} | "
            f"unmatched={unmatched:,} | "
            f"ambiguous={ambiguous:,}"
        )


# ---------------------------------------------------------
# WRITE OUTPUT CSV
# ---------------------------------------------------------

print()
print(
    "Writing output CSV..."
)

fieldnames = [
    "approach_id",
    "asteroid_id",
    "relative_velocity_kmh",
    "miss_distance_km",
    "approach_date",
]


with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=fieldnames
    )

    writer.writeheader()

    for row in approaches:

        writer.writerow({
            "approach_id": row[
                "_approach_id"
            ],

            "asteroid_id": row[
                "asteroid_id"
            ],

            "relative_velocity_kmh": row[
                "relative_velocity_kmh"
            ],

            "miss_distance_km": row[
                "miss_distance_km"
            ],

            "approach_date": row.get(
                "approach_date",
                ""
            ),
        })


# ---------------------------------------------------------
# SUMMARY
# ---------------------------------------------------------

print()

print(
    "=" * 60
)

print(
    "DONE"
)

print(
    "=" * 60
)

print(
    f"Local approach rows : "
    f"{len(approaches):,}"
)

print(
    f"JPL records         : "
    f"{len(jpl_records):,}"
)

print(
    f"Matched             : "
    f"{matched:,}"
)

print(
    f"Unmatched           : "
    f"{unmatched:,}"
)

print(
    f"Ambiguous           : "
    f"{ambiguous:,}"
)

print()

print(
    "Output:"
)

print(
    OUTPUT_FILE
)