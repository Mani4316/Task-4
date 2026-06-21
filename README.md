# Sales Prediction & Marketing Budget Optimization System

An end-to-end Python machine learning project designed to forecast sales outcomes based on advertising spend across traditional and digital platforms, segment-specific targeting, and automated budget optimization. This project corresponds to **Task 4: Sales Prediction using Python**.

---

## 📁 Project Structure

*   **[`download_data.py`](./download_data.py)**: A helper script that automatically downloads and verifies the standard `Advertising.csv` dataset.
*   **[`model_training.py`](./model_training.py)**: The main pipeline that:
    *   Cleans and prepares data.
    *   Performs Exploratory Data Analysis (EDA) and saves plots to the `visualizations/` folder.
    *   Trains multiple regression models (Linear Regression, Ridge, Lasso, Random Forest, Gradient Boosting).
    *   Applies a mathematical SLSQP optimization model to find the most efficient budget allocation.
    *   Generates a synthetic, demographic-enriched dataset (`campaign_data.csv`) mapping spend, platform, and target audience segments to train advanced pipeline models.
*   **[`predictor_cli.py`](./predictor_cli.py)**: An interactive Command Line Interface (CLI) that lets you run the trained models to forecast sales or dynamically calculate optimal budget distributions.
*   **[`insights_report.md`](./insights_report.md)**: A business-facing executive report summarizing model performance, marketing insights, and strategic budget recommendations.
*   **[`sales_prediction_analysis.ipynb`](./sales_prediction_analysis.ipynb)**: An interactive Jupyter Notebook documenting the exploratory analysis, modeling process, and results.
*   **`models/`**: Stores serialized joblib pipelines/models.
*   **`visualizations/`**: Stores saved analytical charts (heatmaps, regression plots, feature importances, optimization charts).

---

## 🚀 Setup & Execution

### 1. Install Dependencies
Install all required libraries using pip:
```bash
pip install pandas numpy joblib scikit-learn scipy matplotlib seaborn
```

### 2. Run the Machine Learning Pipeline (Optional)
To retrain the models and regenerate the plots in the `visualizations/` folder:
```bash
python model_training.py
```

### 3. Run the Interactive Sales Predictor CLI
To start the interactive command-line simulator and predict sales or run budget simulations:
```bash
python predictor_cli.py
```

---

## 📈 Key Insights & Results

1.  **Diminishing Returns Optimization:** Transitioning from an equal budget split across TV, Radio, and Newspaper channels to our log-linear optimized model increases predicted sales by **17.47%** under a fixed **$150k** budget, without spending an extra dollar.
2.  **Platform-Demographic Synergies:** The advanced Enriched model (Random Forest Pipeline, $R^2 = 99.63\%$) reveals that target segments respond differently across platforms:
    *   **Youth:** Highly responsive to *Social Media* and *Search Engine* channels.
    *   **Adults:** Adaptable across *Search Engines*, *TV*, and *Radio*.
    *   **Seniors:** Highly responsive to *TV* advertising.
3.  **Model Performance:** Ensemble models (Random Forest and Gradient Boosting Regressors) outperformed traditional linear regression by over 50% in reducing forecast errors.

For a full breakdown of modeling results and business strategies, see the **[insights_report.md](./insights_report.md)**.
