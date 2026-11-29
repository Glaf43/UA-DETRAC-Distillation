Put the exported student model here as `model.onnx` before building the serving image:

    gcloud storage cp gs://<BUCKET>/runs/<RUN_NAME>/model/model.onnx gcp/serve/model/model.onnx

If this folder has no model.onnx, the service downloads one at startup from `MODEL_URI`
(or `AIP_STORAGE_URI` on Vertex AI).
