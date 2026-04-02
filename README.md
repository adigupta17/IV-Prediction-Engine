# IV-Prediction-Engine

This project explores the use of gradient-boosted machine learning models to predict implied volatility in options markets, offering a data-driven alternative to the classical Black–Scholes framework.

We train and evaluate models such as XGBoost and LightGBM on structured options chain data, using key features like moneyness and time-to-maturity (tenor). The performance is benchmarked against implied volatility derived from the Black–Scholes model, with results showing improved out-of-sample accuracy (lower RMSE) on unseen data.

The repository includes a complete end-to-end pipeline covering:

Data preprocessing and feature engineering from raw options data
Model training and hyperparameter tuning with cross-validation
Performance benchmarking against Black–Scholes baseline
Model interpretability via feature importance analysis

Our findings highlight systematic deviations from Black–Scholes assumptions, including the presence of volatility smiles and nonlinear relationships captured effectively by machine learning models.
