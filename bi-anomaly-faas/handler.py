import torch
import json
import numpy as np
import os
import logging
import time
from .model import GlobalLSTMAutoencoder

# ----------------------
# Logging configuration
# ----------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ===============================================================
#                  OpenFaaS Entry Point
# ===============================================================
def handle(event, context):
    """
    OpenFaaS entrypoint for anomaly detection using pretrained GlobalLSTMAutoencoder.
    Expects JSON input:
    {
        "curves": [
            {"vm_id": 1, "curve": [0.33, 0.35, 0.66, 0.34, 0.32, 0.30]},
            {"vm_id": 2, "curve": [0.12, 0.13, 0.14, 0.15, 0.13, 0.11]}
        ]
    }
    Returns JSON with per-VM reconstruction, error metrics, and anomaly flags.
    """
    try:
        # --- Parse body ---
        if isinstance(event, dict):
            body = event.get("body", "")
        elif hasattr(event, "body"):
            body = event.body
        else:
            raise ValueError("Unsupported event type")

        if not body:
            raise ValueError("Empty request body")

        data = json.loads(body)
        logger.info("Request JSON parsed successfully")

        result = execute(data)

        return {
            "statusCode": 200,
            "body": json.dumps(result)
        }

    except json.JSONDecodeError as e:
        logger.error("Invalid JSON input.", exc_info=True)
        return {
            "statusCode": 400,
            "body": json.dumps({"error": "Invalid JSON format", "details": str(e)})
        }
    except Exception as e:
        logger.error("Unhandled exception during execution.", exc_info=True)
        return {
            "statusCode": 500,
            "body": json.dumps({"error": str(e)})
        }


# ===============================================================
#                  Core Inference Logic
# ===============================================================
def execute(config):
    """
    Run anomaly detection on multiple VM CPU curves using pretrained GlobalLSTMAutoencoder models.
    The model checkpoint is selected automatically based on input curve length.
    """
    vm_curves = config.get("curves", [])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not vm_curves:
        raise ValueError("Missing 'curves' key in JSON input")

    logger.info(f"Running inference on {len(vm_curves)} VMs")

    results = []

    for vm in vm_curves:
        vm_id = vm["vm_id"]
        curve = np.array(vm["curve"], dtype=np.float32)
        window_size = len(curve)

        # --- Select appropriate model ---
        model_filename = f"{window_size}-tl.pth"
        model_path = os.path.join(os.path.dirname(__file__), "models", model_filename)

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"No matching model found for window_size={window_size}. Expected {model_path}"
            )

        # --- Load model ---
        model = GlobalLSTMAutoencoder(num_features=1).to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        logger.info(f"Loaded model weights: {model_filename}")

        # --- Prepare input tensor ---
        X_input = torch.tensor(curve.reshape(1, window_size, 1), dtype=torch.float32).to(device)

        # --- Inference ---
        start = time.time()
        with torch.no_grad():
            reconstruction = model(X_input).cpu().numpy().reshape(-1)
        end = time.time()

        # --- Error and anomaly detection ---
        errors = np.abs(reconstruction - curve)
        mean_err = float(np.mean(errors))
        std_err = float(np.std(errors))
        threshold = mean_err + 2 * std_err
        anomaly_flags = (errors > threshold).astype(int)

        # --- Global metrics ---
        mse = float(np.mean((curve - reconstruction) ** 2))
        rmse = float(np.sqrt(mse))
        mae = float(np.mean(np.abs(curve - reconstruction)))

        logger.info(
            f"VM {vm_id} | len={window_size} | MAE={mae:.6f} RMSE={rmse:.6f} mean_err={mean_err:.6f}"
        )

        # --- Build per-VM result ---
        vm_result = {
            "vm_id": vm_id,
            "window_size": window_size,
            "model_used": model_filename,
            "input_curve": curve.tolist(),
            "reconstructed": reconstruction.tolist(),
            "errors": errors.tolist(),
            "anomaly_flags": anomaly_flags.tolist(),
            "mean_error": mean_err,
            "std_error": std_err,
            "threshold": threshold,
            "mse": mse,
            "mae": mae,
            "rmse": rmse,
            "anomaly_indices": np.where(anomaly_flags == 1)[0].tolist(),
            "inference_time_s": round(end - start, 4)
        }

        results.append(vm_result)

    return {
        "device": str(device),
        "num_vms": len(results),
        "results": results
    }
