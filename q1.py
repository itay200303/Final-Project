from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib, os, json

app = FastAPI(title="FastAPI ML Example - Linear Regression")
MODELS_DIR = "models"
MODELS_INFO_FILE = os.path.join(MODELS_DIR, "models_info.json")  # Path for persistent metadata
os.makedirs(MODELS_DIR, exist_ok=True)
models_info: Dict[str, Any] = {}


# --- Helper Functions for Persistence ---

def load_models_info():
    """Loads model metadata from a JSON file on startup."""
    global models_info
    if os.path.exists(MODELS_INFO_FILE):
        with open(MODELS_INFO_FILE, 'r') as f:
            try:
                models_info = json.load(f)
                print(f"Loaded {len(models_info)} model(s) info from disk.")
            except json.JSONDecodeError:
                print("Warning: models_info.json is corrupted or empty. Initializing empty dictionary.")
                models_info = {}
    else:
        print("No models_info.json found. Initializing empty dictionary.")


def save_models_info():
    """Saves model metadata to a JSON file after successful training."""
    with open(MODELS_INFO_FILE, 'w') as f:
        json.dump(models_info, f, indent=4)
    print("Model info saved to disk.")


# Load existing models info on application startup
load_models_info()


# --- Training Response Schema ---
class TrainResponse(BaseModel):
    status: str
    features: List[str]
    label: str


# --- Prediction Response Schema ---
class PredictResponse(BaseModel):
    prediction: float


# ------------------------------------
# --- Step 1: Model Training Endpoint ---
# ------------------------------------
@app.post("/train", response_model=TrainResponse)
async def train(
        file: UploadFile = File(..., description="CSV file containing training data."),
        model_name: str = Form(..., description="Unique name for the trained model."),
        features: str = Form(..., description="JSON string list of feature column names."),
        label: str = Form(..., description="Name of the label (target) column."),
        model_params: Optional[str] = Form(None, description="Optional JSON string of LinearRegression parameters.")
):
    # Read data from the CSV file
    df = pd.read_csv(file.file)

    # Convert the column list from JSON string to Python list
    try:
        features_list = json.loads(features)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Features must be a valid JSON list string.")

    # Read model parameters if provided
    params = {}
    if model_params:
        try:
            params = json.loads(model_params)
        except Exception:
            raise HTTPException(status_code=400, detail="model_params must be valid JSON.")

    # Train Linear Regression model with optional parameters
    try:
        model = LinearRegression(**params).fit(df[features_list], df[label])
    except KeyError as e:
        # Handle cases where feature or label is missing in the CSV
        raise HTTPException(status_code=400, detail=f"Missing feature/label column in CSV: {e}.")
    except ValueError as e:
        # Handle general training errors (e.g., non-numeric data)
        raise HTTPException(status_code=400, detail=f"Training error: {e}.")

    # Save the model to a file
    model_path = os.path.join(MODELS_DIR, f"{model_name}.pkl")
    joblib.dump(model, model_path)

    # Save model metadata in memory
    models_info[model_name] = {
        "features": features_list,
        "label": label,
        "params": params,
        "path": model_path
    }

    # Save metadata to disk for persistence (Critical for stability!)
    save_models_info()

    return {
        "status": "model trained",
        "features": features_list,
        "label": label
    }


# -------------------------------------
# --- Step 2: Prediction Endpoint ---
# -------------------------------------
@app.post("/predict/{model_name}", response_model=PredictResponse)
async def predict(model_name: str, payload: Dict[str, Any]):
    # 1. Check if the model exists (handles server restarts)
    if model_name not in models_info:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_name}' not found. Available models: {list(models_info.keys())}"
        )

    info = models_info[model_name]

    # 2. Check for missing required features in the payload
    missing_features = [f for f in info["features"] if f not in payload]
    if missing_features:
        raise HTTPException(
            status_code=400,
            detail=f"Missing required features in payload: {', '.join(missing_features)}"
        )

    # 3. Load the model and handle file errors
    try:
        model = joblib.load(info["path"])
    except FileNotFoundError:
        raise HTTPException(status_code=500, detail=f"Model file not found at path: {info['path']}")

    # Prepare input data X, ensuring feature order matches training data
    try:
        X = [[payload[f] for f in info["features"]]]
    except Exception as e:
        # Catch errors if feature values aren't numeric or coercible
        raise HTTPException(status_code=400, detail=f"Input data error: Feature values must be numeric. {e}")

    # Perform prediction
    pred = model.predict(X)[0]
    return {"prediction": float(pred)}


# -------------------------------------
# --- List Available Models Endpoint ---
# -------------------------------------
@app.get("/models")
def list_models():
    """Returns metadata for all available models, loaded from memory/disk."""
    return models_info