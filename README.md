# time-series-tour-de-force
Testing different forecasting algorithms and tracking experiments with MLflow


```bash
time-series-tour-de-force/
├── .venv/                   # Entorno virtual
├── data/                    # Datos crudos y preprocesados
│   └── raw_demand.csv
├── notebooks/               # EDA y Prototipado inicial
│   └── eda.ipynb
├── models/                  # Aquí MLflow almacenará los modelos (artefactos)
├── src/
│   ├── data_processor.py    # Clase para limpieza y *feature engineering*
│   ├── models.py            # Funciones/Clases para cada modelo de forecasting
│   └── train.py             # Script principal de ejecución (donde se integra MLflow)
├── requirements.txt         # Dependencias
└── mlflow_tracking.py       # Script para levantar el servidor de MLflow (opcional)
```