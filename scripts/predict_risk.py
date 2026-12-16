"""
AstroInsight — AI Asteroid Risk Predictor (Inference Engine)
Provides real-time risk predictions for Near-Earth Asteroids based on the trained model.
"""

import json
import math
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_FILE = BASE_DIR / "data" / "risk_model_weights.json"

class AsteroidRiskPredictor:
    def __init__(self, model_file=MODEL_FILE):
        with open(model_file, "r", encoding="utf-8") as f:
            self.model = json.load(f)
            
        self.classes = self.model["classes"]
        self.features = self.model["features"]
        self.means = self.model["means"]
        self.stds = self.model["stds"]
        self.weights = self.model["weights"]
        self.biases = self.model["biases"]
        self.metrics = self.model["metrics"]
        
    def extract_features(self, diameter_km, velocity_kmh, miss_distance_km, is_hazardous=False, absolute_magnitude=None):
        vel_kms = velocity_kmh / 3600.0
        dist_au = miss_distance_km / 149597870.7
        
        # Estimate magnitude if not provided using standard IAU formula:
        # H ~ 5 * log10(1329 / (D * sqrt(p_v))) with geometric albedo p_v ~ 0.14
        if absolute_magnitude is None or absolute_magnitude == 0:
            h = 5.0 * math.log10(1329.0 / max(0.001, diameter_km * math.sqrt(0.14)))
        else:
            h = float(absolute_magnitude)
            
        mass_kg = 1.309e12 * max(1e-6, diameter_km ** 3)
        energy_joules = 0.5 * mass_kg * ((vel_kms * 1000.0) ** 2)
        megatons = max(1e-6, energy_joules / 4.184e15)
        log_ke = math.log10(megatons)
        proximity = 1.0 / (dist_au + 0.002)
        haz_val = 1.0 if is_hazardous else 0.0
        
        raw_vec = [
            diameter_km,
            vel_kms,
            dist_au,
            h,
            log_ke,
            proximity,
            haz_val
        ]
        
        # Standardize features
        scaled_vec = [(raw_vec[i] - self.means[i]) / self.stds[i] for i in range(len(raw_vec))]
        return raw_vec, scaled_vec, megatons, dist_au, vel_kms
        
    def predict(self, diameter_km, velocity_kmh, miss_distance_km, is_hazardous=False, absolute_magnitude=None):
        raw_vec, scaled_vec, megatons, dist_au, vel_kms = self.extract_features(
            diameter_km, velocity_kmh, miss_distance_km, is_hazardous, absolute_magnitude
        )
        
        n_classes = len(self.classes)
        n_features = len(self.features)
        
        # Softmax forward pass
        z = [sum(scaled_vec[i] * self.weights[i][c] for i in range(n_features)) + self.biases[c] for c in range(n_classes)]
        max_z = max(z)
        exp_z = [math.exp(val - max_z) for val in z]
        sum_exp = sum(exp_z)
        probabilities = [e / sum_exp for e in exp_z]
        
        pred_idx = probabilities.index(max(probabilities))
        pred_class = self.classes[pred_idx]
        
        # Domain Gate: Small objects (<40m) that are non-hazardous burn up in mesosphere
        if diameter_km < 0.04 and not is_hazardous:
            pred_class = "Low"
            probabilities = [0.92, 0.07, 0.01, 0.00]
            pred_idx = 0

        # Calculate human-readable 0-100 risk score
        risk_score = round(
            (probabilities[0] * 12 + probabilities[1] * 42 + probabilities[2] * 76 + probabilities[3] * 98), 
            1
        )
        
        # Recommendation based on Planetary Defense criteria
        if pred_class == "Critical":
            recommendation = "CRITICAL PLANETARY THREAT: Mandatory priority target for optical/radar astrometry, deflection mission readiness (DART-heritage), and civil protection coordination."
        elif pred_class == "High":
            recommendation = "HIGH VIGILANCE: Active radar imaging (Goldstone DSN), orbital precision refinement, and MOID monitoring."
        elif pred_class == "Medium":
            recommendation = "ELEVATED AWARENESS: Scheduled catalog tracking and next close-approach ephemeris forecasting via automated sky surveys."
        else:
            recommendation = "MINIMAL RISK: Negligible ground hazard; standard astronomical survey observation."

        return {
            "predicted_risk_level": pred_class,
            "risk_score_100": risk_score,
            "confidence": round(probabilities[pred_idx] * 100, 1),
            "class_probabilities": {
                self.classes[i]: round(probabilities[i] * 100, 2) for i in range(n_classes)
            },
            "parameters": {
                "diameter_km": round(diameter_km, 3),
                "relative_velocity_kms": round(vel_kms, 2),
                "miss_distance_au": round(dist_au, 6),
                "miss_distance_km": round(miss_distance_km, 0),
                "estimated_energy_megatons": round(megatons, 2),
                "is_potentially_hazardous": is_hazardous
            },
            "planetary_defense_recommendation": recommendation
        }

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Predict Near-Earth Asteroid Collision Risk using NASA-trained AI model")
    parser.add_argument("--name", type=str, default="", help="Asteroid name (optional)")
    parser.add_argument("--diameter", type=float, help="Estimated diameter in meters or km")
    parser.add_argument("--diameter_km", type=float, help="Estimated diameter in km")
    parser.add_argument("--velocity", type=float, help="Relative velocity in km/s")
    parser.add_argument("--velocity_kmh", type=float, help="Relative velocity in km/h")
    parser.add_argument("--miss_distance", type=float, help="Miss distance in km")
    parser.add_argument("--pha", action="store_true", help="Flag if classified as Potentially Hazardous Asteroid (PHA)")
    args = parser.parse_args()

    predictor = AsteroidRiskPredictor()

    if args.diameter is not None or args.diameter_km is not None or args.velocity is not None or args.miss_distance is not None:
        d_km = args.diameter_km if args.diameter_km is not None else ((args.diameter / 1000.0) if args.diameter > 5.0 else args.diameter)
        v_kmh = args.velocity_kmh if args.velocity_kmh is not None else (args.velocity * 3600.0 if args.velocity else 70000.0)
        dist_km = args.miss_distance if args.miss_distance is not None else 1000000.0
        
        result = predictor.predict(
            diameter_km=d_km,
            velocity_kmh=v_kmh,
            miss_distance_km=dist_km,
            is_hazardous=args.pha
        )
        if args.name:
            result["asteroid_name"] = args.name
        print(json.dumps(result, indent=2))
    else:
        # Default test cases
        print("--- Test 1: Small asteroid (2020 VT4) ---")
        res1 = predictor.predict(diameter_km=0.008, velocity_kmh=48.33 * 3600, miss_distance_km=6750, is_hazardous=False)
        print(json.dumps(res1, indent=2))
        
        print("\n--- Test 2: Dangerous PHA (Apophis scenario: D=0.37 km, close distance) ---")
        res2 = predictor.predict(diameter_km=0.370, velocity_kmh=30.0 * 3600, miss_distance_km=32000, is_hazardous=True)
        print(json.dumps(res2, indent=2))
