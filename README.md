# Laptop Price Prediction Engine — standard-library compatibility edition
This version replaces the scikit-learn/Streamlit implementation with a local browser dashboard and a pure-Python Ridge Regression implementation. It uses SQLite, one-hot encoding, median/mode imputation, standardization and an 80/20 reproducible holdout. No third-party packages are required. No Random Forest is included in this edition. Keep the original scikit-learn source separately if you need to demonstrate that implementation on an approved environment.

## Windows
From this project folder:

```
python -m unittest -v
python model.py
python app.py
```

Open http://127.0.0.1:8502 in a browser. Keep the terminal running. Ctrl+C stops it. `python model.py` replaces the local dataset with 600 synthetic records. The browser starts from the existing database or generates demo data when absent. Synthetic metrics are not evidence of market accuracy.

To import appropriately licensed real data, stop the server, back up laptops.db, and run `python model.py --csv your_data.csv`, then restart `python app.py`. Required CSV columns: brand,processor,storage_type,gpu,ram_gb,storage_gb,screen_inches,weight_kg,price_inr. Prices must be INR; normalize category names and units before import. CSV import replaces local data. The dashboard shows prediction, evaluation metrics, actual-versus-predicted plot, median price by RAM and a SQL dataset preview. It binds to loopback only; this educational local server is not intended for public deployment.

The compatibility edition does not use scikit-learn; do not claim that it does. Use the original implementation only on an environment where the official dependencies are allowed. Do not disable organizational or Windows security controls.
