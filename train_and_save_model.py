import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib

def train_and_save():
    try:
        # 1. Load data
        df = pd.read_csv("dataset.csv")
        
        # 2. Preprocessing (Same as in your app)
        df = df.drop(columns=["StudentID"], errors="ignore")
        df["ExtracurricularActivities"] = df["ExtracurricularActivities"].map({"Yes": 1, "No": 0})
        df["PlacementTraining"] = df["PlacementTraining"].map({"Yes": 1, "No": 0})
        df["PlacementStatus"] = df["PlacementStatus"].map({"Placed": 1, "NotPlaced": 0})
        
        X = df.drop(columns=["PlacementStatus"])
        y = df["PlacementStatus"]
        
        # 3. Train Model
        rf_model = RandomForestClassifier(
            n_estimators=150,
            max_depth=7,
            min_samples_leaf=5,
            class_weight='balanced',
            random_state=42
        )
        rf_model.fit(X, y)
        
        # 4. Save Model and the Feature Names (Important for SHAP)
        model_data = {
            "model": rf_model,
            "feature_names": X.columns.tolist()
        }
        joblib.dump(model_data, "placement_model.joblib")
        print("✅ Success! 'placement_model.joblib' has been created.")
        
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    train_and_save()
