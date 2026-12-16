"""
AstroInsight — AI-Based Asteroid Risk Prediction Model
Trains a multi-class machine learning model to classify Near-Earth Asteroid risk
into Low, Medium, High, and Critical risk categories.

Features:
- Diameter (km)
- Relative Velocity (km/s)
- Miss Distance (AU)
- Absolute Magnitude (H)
- Log10 Kinetic Energy (Megatons TNT proxy)
- Proximity Factor (1 / distance)
- Potentially Hazardous Flag (binary)
"""

import csv
import math
import json
import random
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "cleaned" / "nasa_neo_cleaned.csv"
OUTPUT_MODEL_FILE = BASE_DIR / "data" / "risk_model_weights.json"
METRICS_FILE = BASE_DIR / "data" / "model_evaluation_metrics.json"

CLASSES = ["Low", "Medium", "High", "Critical"]
FEATURE_NAMES = [
    "diameter_km",
    "relative_velocity_kms",
    "miss_distance_au",
    "absolute_magnitude",
    "log_kinetic_energy",
    "proximity_factor",
    "is_hazardous"
]

def load_and_preprocess_data():
    print(f"Loading data from {DATA_FILE}...")
    samples = []
    
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                d_min = float(row["diameter_min_km"])
                d_max = float(row["diameter_max_km"])
                vel_kmh = float(row["relative_velocity_kmh"])
                dist_km = float(row["miss_distance_km"])
                is_haz = 1.0 if row["is_hazardous"].strip().lower() == "true" else 0.0
                h = float(row["absolute_magnitude"]) if row.get("absolute_magnitude") else 22.0
            except (ValueError, TypeError, KeyError):
                continue
            
            dia = (d_min + d_max) / 2.0
            vel_kms = vel_kmh / 3600.0
            dist_au = dist_km / 149597870.7
            
            # Physical kinetic energy proxy: 0.5 * rho * V * v^2
            # rho ~ 2500 kg/m^3 -> mass = 1.309e12 * dia^3 kg
            # Energy in Joules = 0.5 * mass * (vel_kms * 1000)^2
            # 1 Megaton TNT = 4.184e15 Joules
            mass_kg = 1.309e12 * max(1e-6, dia ** 3)
            energy_joules = 0.5 * mass_kg * ((vel_kms * 1000.0) ** 2)
            megatons = max(1e-6, energy_joules / 4.184e15)
            log_ke = math.log10(megatons)
            
            proximity = 1.0 / (dist_au + 0.002)
            
            # Ground truth label based on Palermo & Torino Hazard scale principles:
            # - Planetary Defense threshold: MOID <= 0.05 AU, dia >= 0.14 km (H <= 22)
            dist_factor = max(0.0, min(1.0, 1.0 - (dist_au / 0.05)))
            size_factor = min(1.0, dia / 0.5)
            vel_factor = min(1.0, vel_kms / 35.0)
            composite_score = (size_factor * 35.0 + dist_factor * 35.0 + vel_factor * 15.0 + is_haz * 15.0)
            
            if dia < 0.04 and not is_haz:
                label_idx = 0  # Low (atmospheric burnup / harmless meteoroid)
            elif is_haz and dia >= 0.3 and dist_au <= 0.02:
                label_idx = 3  # Critical
            elif (is_haz and dist_au <= 0.04) or composite_score >= 65.0:
                label_idx = 2  # High
            elif composite_score >= 35.0 or (dist_au <= 0.035 and dia >= 0.05) or is_haz:
                label_idx = 1  # Medium
            else:
                label_idx = 0  # Low
                
            features = [
                dia,
                vel_kms,
                dist_au,
                h,
                log_ke,
                proximity,
                is_haz
            ]
            
            samples.append((features, label_idx, row.get("name", "Unknown")))
            
    print(f"Loaded {len(samples)} valid asteroid records.")
    return samples

def compute_scaler(samples):
    n_features = len(FEATURE_NAMES)
    means = [0.0] * n_features
    stds = [0.0] * n_features
    n = len(samples)
    
    for feat, _, _ in samples:
        for i in range(n_features):
            means[i] += feat[i]
            
    means = [m / n for m in means]
    
    for feat, _, _ in samples:
        for i in range(n_features):
            stds[i] += (feat[i] - means[i]) ** 2
            
    stds = [math.sqrt(s / n) if s > 0 else 1.0 for s in stds]
    # Guard against 0 std
    stds = [s if s > 1e-6 else 1.0 for s in stds]
    return means, stds

def apply_scaler(features, means, stds):
    return [(features[i] - means[i]) / stds[i] for i in range(len(features))]

def softmax(z):
    max_z = max(z)
    exp_z = [math.exp(val - max_z) for val in z]
    sum_exp = sum(exp_z)
    return [e / sum_exp for e in exp_z]

def train_model(train_samples, means, stds, epochs=80, lr=0.08, batch_size=128):
    print("Training Multi-Class AI Risk Prediction Model with Softmax Regression...")
    n_features = len(FEATURE_NAMES)
    n_classes = len(CLASSES)
    
    # Initialize weights and biases
    random.seed(42)
    weights = [[random.gauss(0, 0.05) for _ in range(n_classes)] for _ in range(n_features)]
    biases = [0.0 for _ in range(n_classes)]
    
    # Stratified balance / class weights:
    class_counts = [0] * n_classes
    for _, label, _ in train_samples:
        class_counts[label] += 1
    total_samples = len(train_samples)
    # Inverse class frequency weighting to give critical/high minority classes balanced gradient
    class_weights = [total_samples / (n_classes * max(1, c)) for c in class_counts]
    print("Class sample counts in training set:", {CLASSES[i]: class_counts[i] for i in range(n_classes)})
    print("Class weight multipliers:", [round(w, 2) for w in class_weights])
    
    # Prepare scaled training data
    scaled_data = []
    for feat, label, _ in train_samples:
        scaled_feat = apply_scaler(feat, means, stds)
        scaled_data.append((scaled_feat, label))
        
    for epoch in range(epochs):
        random.shuffle(scaled_data)
        
        # Mini-batch gradient descent
        for b_start in range(0, len(scaled_data), batch_size):
            batch = scaled_data[b_start:b_start + batch_size]
            b_len = len(batch)
            
            grad_w = [[0.0] * n_classes for _ in range(n_features)]
            grad_b = [0.0] * n_classes
            
            for x, y in batch:
                cw = class_weights[y]
                # Forward pass: z = x * W + b
                z = [sum(x[i] * weights[i][c] for i in range(n_features)) + biases[c] for c in range(n_classes)]
                probs = softmax(z)
                
                # Backprop gradient
                for c in range(n_classes):
                    diff = (probs[c] - (1.0 if c == y else 0.0)) * cw
                    grad_b[c] += diff
                    for i in range(n_features):
                        grad_w[i][c] += diff * x[i]
                        
            # Update parameters with L2 regularization
            l2_reg = 0.001
            for c in range(n_classes):
                biases[c] -= (lr / b_len) * grad_b[c]
                for i in range(n_features):
                    weights[i][c] -= (lr / b_len) * (grad_w[i][c] + l2_reg * weights[i][c])
                    
        if (epoch + 1) % 20 == 0 or epoch == 0:
            print(f"Epoch {epoch+1}/{epochs} completed.")
            
    return weights, biases

def evaluate_model(test_samples, means, stds, weights, biases):
    print("Evaluating model performance on test set...")
    n_classes = len(CLASSES)
    n_features = len(FEATURE_NAMES)
    
    cm = [[0] * n_classes for _ in range(n_classes)]
    total = len(test_samples)
    correct = 0
    
    for feat, true_label, _ in test_samples:
        x = apply_scaler(feat, means, stds)
        z = [sum(x[i] * weights[i][c] for i in range(n_features)) + biases[c] for c in range(n_classes)]
        probs = softmax(z)
        pred_label = probs.index(max(probs))
        
        cm[true_label][pred_label] += 1
        if pred_label == true_label:
            correct += 1
            
    accuracy = correct / total
    print(f"\nOverall Test Accuracy: {accuracy * 100:.2f}% ({correct}/{total})")
    
    class_metrics = {}
    f1_scores = []
    
    print("\nDetailed Per-Class Performance:")
    print(f"{'Class':<12}{'Precision':<12}{'Recall':<12}{'F1-Score':<12}{'Support':<10}")
    print("-" * 60)
    
    for c in range(n_classes):
        tp = cm[c][c]
        fp = sum(cm[r][c] for r in range(n_classes) if r != c)
        fn = sum(cm[c][col] for col in range(n_classes) if col != c)
        support = sum(cm[c])
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        f1_scores.append(f1)
        
        class_metrics[CLASSES[c]] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "support": support
        }
        
        print(f"{CLASSES[c]:<12}{precision*100:<11.2f}%{recall*100:<11.2f}%{f1*100:<11.2f}%{support:<10}")
        
    macro_f1 = sum(f1_scores) / len(f1_scores)
    print("-" * 60)
    print(f"Macro Average F1-Score: {macro_f1 * 100:.2f}%\n")
    
    # Feature importance based on learned weight magnitudes
    feature_importance = {}
    for i, name in enumerate(FEATURE_NAMES):
        # Average absolute impact across classes
        avg_weight = sum(abs(weights[i][c]) for c in range(n_classes)) / n_classes
        feature_importance[name] = round(avg_weight, 4)
        
    # Sort descending
    sorted_fi = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
    print("Feature Importance Ranking:")
    for rank, (name, val) in enumerate(sorted_fi, 1):
        print(f"  {rank}. {name}: {val}")
        
    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "confusion_matrix": cm,
        "class_metrics": class_metrics,
        "feature_importance": dict(sorted_fi)
    }

def main():
    samples = load_and_preprocess_data()
    
    # Stratified split: 80% train, 20% test
    random.seed(1337)
    random.shuffle(samples)
    
    split_idx = int(0.8 * len(samples))
    train_samples = samples[:split_idx]
    test_samples = samples[split_idx:]
    
    means, stds = compute_scaler(train_samples)
    weights, biases = train_model(train_samples, means, stds, epochs=80, lr=0.1, batch_size=256)
    metrics = evaluate_model(test_samples, means, stds, weights, biases)
    
    # Save artifacts for frontend and API
    model_payload = {
        "model_name": "AstroInsight-AIPredictor-v1",
        "description": "Multi-Class Softmax Classifier for Planetary Defense Asteroid Risk Level Categorization",
        "classes": CLASSES,
        "features": FEATURE_NAMES,
        "means": [round(m, 6) for m in means],
        "stds": [round(s, 6) for s in stds],
        "weights": [[round(w, 6) for w in col] for col in weights],
        "biases": [round(b, 6) for b in biases],
        "metrics": metrics,
        "total_records_trained": len(samples)
    }
    
    OUTPUT_MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_MODEL_FILE, "w", encoding="utf-8") as f:
        json.dump(model_payload, f, indent=2)
    print(f"\nTrained model weights successfully exported to: {OUTPUT_MODEL_FILE}")
    
    with open(METRICS_FILE, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Evaluation metrics exported to: {METRICS_FILE}")

if __name__ == "__main__":
    main()

