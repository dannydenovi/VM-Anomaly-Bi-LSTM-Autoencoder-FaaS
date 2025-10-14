# Bi-LSTM Autoencoder for Anomaly Detection

This project implements an **unsupervised anomaly detection** system based on a **Bi-LSTM Autoencoder** trained on multivariate time-series data (e.g., CPU utilization of virtual machines).

The model learns to reconstruct normal patterns, and anomalies are identified as deviations where the reconstruction error exceeds a dynamic threshold.


## OpenFaaS Integration

The project provides a **serverless interface** via OpenFaaS, allowing remote inference on any CPU sequence.

### Example Request
```bash
curl -X POST http://127.0.0.1:8080/function/bi-anomaly-faas   -H "Content-Type: application/json"   -d '{
    "curves": [
      {"vm_id": 1, "curve": [0.33, 0.35, 0.66, 0.34, 0.32, 0.30]},
      {"vm_id": 2, "curve": [0.12, 0.13, 0.14, 0.15, 0.13, 0.11]}
    ]
  }'
```

### Example Output
```json
{
  "device": "cpu",
  "num_vms": 2,
  "results": [
    {
      "vm_id": 1,
      "window_size": 6,
      "mean_error": 0.08612,
      "std_error": 0.15204,
      "threshold": 0.39020,
      "anomaly_indices": [2, 5]
    },
    {
      "vm_id": 2,
      "window_size": 6,
      "mean_error": 0.00432,
      "std_error": 0.00120,
      "threshold": 0.00673,
      "anomaly_indices": []
    }
  ]
}
```

---

## Model Selection Logic

The inference service automatically loads the pretrained model based on the number of points in the curve:

| Window Size | Model Path             |
|--------------|------------------------|
| 6 points     | `models/6-tl.pth`     |
| 12 points    | `models/12-tl.pth`    |
| 24 points    | `models/24-tl.pth`    |

---


## Requirements

- Python ≥ 3.10  
- PyTorch ≥ 2.0  
- NumPy ≥ 1.26  
- Matplotlib ≥ 3.8  
- scikit-learn ≥ 1.3  
- OpenFaaS (for deployment)
