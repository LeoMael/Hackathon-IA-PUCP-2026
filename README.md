# Hackathon IA PUCP 2026 · Equipo AlpaCoin

Downscaling climático de alta resolución (**GFS ~27 km → WRF 3 km**) para la **Cordillera Blanca (Áncash, Perú)** y producto aplicado sobre sus mapas horarios de humedad relativa (`RH`), temperatura (`T`) y viento (`U`, `V`).

> **Competencia:** [hackathon-ia-pucp-2026](https://www.kaggle.com/competitions/hackathon-ia-pucp-2026) — DSC PUCP × Grupo IA-PUCP

---

## Equipo · AlpaCoin

- [@LeoMael](https://github.com/LeoMael)
- [@ForLess01](https://github.com/ForLess01)
- [@Miguel7293](https://github.com/Miguel7293)
- [@YoelCanaza](https://github.com/YoelCanaza)

- **Reporte del producto:** [`REPORTE_PRODUCTO.md`](REPORTE_PRODUCTO.md)
- **Video pitch:** *(pendiente antes del cierre)*

---

## Estructura del repositorio

```text
├── README.md                    ← guía del proyecto y ejecución
├── REPORTE_PRODUCTO.md          ← reporte del producto para el jurado
├── requirements.txt             ← dependencias de Python
├── data/                        ← data oficial de Kaggle (no se sube a GitHub)
│   └── README.md
├── train/
│   └── starter_notebook.ipynb   ← base de entrenamiento (aquí irá submission_notebook.ipynb)
├── models/                      ← pesos del modelo final
│   └── README.md
└── app/                         ← producto end-to-end con GFS en vivo
    ├── gfs_forecast.py          ← descarga GFS desde Open-Meteo (solo para el producto)
    └── ejemplo_producto.py      ← ejemplo base: GFS → modelo → alerta de heladas
```

---

## 1. Instalación

```bash
python -m venv .venv
source .venv/bin/activate   # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Descarga de la data oficial (Kaggle)

La data **no se sube a GitHub** (excluida en `.gitignore`). Descárgala en `data/` desde la raíz del repositorio:

```bash
pip install kaggle
kaggle competitions download -c hackathon-ia-pucp-2026
unzip hackathon-ia-pucp-2026.zip -d data/
```

Archivos esperados en `data/`: `train.npz`, `test.npz`, `static.npz` y `sample_submission.csv`.

## 3. Entrenamiento (`train/`)

```bash
jupyter notebook train/starter_notebook.ipynb
```

La versión final reproducible (con semillas fijas, rutas relativas y salidas guardadas) se consolidará en `train/submission_notebook.ipynb` y sus pesos en `models/`.

## 4. Producto (`app/`)

El producto consume el pronóstico GFS mediante `app/gfs_forecast.py` (con caché local) y utiliza los mismos pesos del modelo final de Kaggle:

```bash
python app/ejemplo_producto.py
```

---

## Entregables (cierre: mar 8 dic 2026, 23:59 hora Lima)

- [ ] `train/submission_notebook.ipynb` reproducible de principio a fin con salidas guardadas
- [ ] Pesos del modelo final en `models/` (<100 MB o enlace público Drive/HF)
- [ ] Producto funcional en `app/` cargando esos mismos pesos
- [ ] `REPORTE_PRODUCTO.md` completo
- [ ] `README.md` final con instrucciones del producto y link al video pitch

---

## Referencia

Carhuancho, C., Villanueva, E., Yarlequé, C., Principe, R. E., & Castromonte, M. (2025). *Generating high-resolution climate data in the Andes using artificial intelligence: A lightweight alternative to the WRF model.* Artificial Intelligence in Geosciences, 6, 100143. https://doi.org/10.1016/j.aiig.2025.100143
