# models/

Redes del **mejor modelo del equipo, E276** (0.52456 en el leaderboard público de Kaggle), que usa la app.

| Archivo | Arquitectura |
|---|---|
| `cnxt_s32.pt` | ConvNeXt + ASPP U-Net |
| `dual_s22.pt` | Dual-stream ResU-Net |
| `classic_s13.pt` | Classic physics U-Net |

Las tres están entrenadas con toda la data oficial, usan GroupNorm y rasgos de advección, y predicen
`(H, 70, 35, 4)` (RH %, T K, U m/s, V m/s) a partir del GFS horario `(H, 17, 13, 4)`.

- `inference.py`: predicción con PyTorch.
- `onnx/`: las mismas redes exportadas a ONNX, con sus estadísticas de normalización (`.npz`).
  `inference_onnx.py` predice con `onnxruntime`, sin PyTorch; los resultados coinciden con PyTorch
  (diferencia máxima 3e-5). Es lo que usa el servidor de la app.
- `export_onnx.py`: vuelve a generar `onnx/` y `st_features.py` desde los `.pt`
  (`python -m models.export_onnx`).

El puntaje 0.52456 corresponde a la mezcla completa E276; la app corre en vivo esta parte de redes.
