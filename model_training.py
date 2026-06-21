import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.optimize import minimize

# Ensure directories exist
os.makedirs("visualizations", exist_ok=True)
os.makedirs("models", exist_ok=True)

# Set style for high-quality visual outputs
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 14,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.titlesize": 16,
    "figure.dpi": 150
})
PALETTE = ["#2b5c8f", "#d95f02", "#7570b3", "#e7298a", "#66a61e"]

# ==========================================
# PART 1: CLASSIC MARKETING MIX MODELING (MMM)
# ==========================================

def load_and_clean_classic_data():
    print("--- Loading and Cleaning Classic Advertising Dataset ---")
    df = pd.read_csv("Advertising.csv")
    
    # Drop first column if it's an unnamed index
    if df.columns[0].startswith("Unnamed") or df.columns[0] == "":
        df = df.iloc[:, 1:]
    
    print("Dataset Shape:", df.shape)
    print("Null values:\n", df.isnull().sum())
    print("\nSummary Statistics:\n", df.describe())
    
    return df

def perform_classic_eda(df):
    print("\n--- Performing Exploratory Data Analysis ---")
    
    # 1. Correlation Heatmap
    plt.figure(figsize=(8, 6))
    corr = df.corr()
    sns.heatmap(corr, annot=True, cmap="Blues", fmt=".3f", linewidths=0.5, cbar=True)
    plt.title("Correlation Matrix (Classic Ad Channels & Sales)")
    plt.tight_layout()
    plt.savefig("visualizations/correlation_heatmap.png")
    plt.close()
    print("Saved: visualizations/correlation_heatmap.png")
    
    # 2. Spend vs Sales Scatter plots
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    channels = ["TV", "Radio", "Newspaper"]
    for i, col in enumerate(channels):
        sns.regplot(data=df, x=col, y="Sales", ax=axes[i], 
                    scatter_kws={"alpha": 0.6, "color": PALETTE[0]}, 
                    line_kws={"color": PALETTE[1], "linewidth": 2})
        axes[i].set_title(f"{col} Spend vs Sales")
        axes[i].set_xlabel(f"{col} Spend ($ thousands)")
        if i == 0:
            axes[i].set_ylabel("Sales (thousand units)")
    
    plt.suptitle("Sales vs Advertising Budgets with Regression Lines", y=0.98)
    plt.tight_layout()
    plt.savefig("visualizations/spend_vs_sales_scatter.png")
    plt.close()
    print("Saved: visualizations/spend_vs_sales_scatter.png")

def train_classic_models(df):
    print("\n--- Training Classic Regression Models ---")
    X = df[["TV", "Radio", "Newspaper"]]
    y = df["Sales"]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Lasso Regression": Lasso(alpha=0.1),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42)
    }
    
    results = []
    trained_models = {}
    
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        
        mae = mean_absolute_error(y_test, preds)
        mse = mean_squared_error(y_test, preds)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, preds)
        
        results.append({
            "Model": name,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2
        })
        trained_models[name] = model
        print(f"{name:20} | R2: {r2:.4f} | RMSE: {rmse:.4f} | MAE: {mae:.4f}")
        
    results_df = pd.DataFrame(results)
    results_df.to_csv("models/classic_model_comparison.csv", index=False)
    
    # Save visualizations of model comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Sort for plotting
    sorted_r2 = results_df.sort_values(by="R2", ascending=True)
    sorted_rmse = results_df.sort_values(by="RMSE", ascending=False)
    
    sns.barplot(data=sorted_r2, x="R2", y="Model", ax=ax1, hue="Model", palette="Blues_d", legend=False)
    ax1.set_title("Model R-squared comparison (Higher is better)")
    ax1.set_xlim(0.8, 1.0)
    
    sns.barplot(data=sorted_rmse, x="RMSE", y="Model", ax=ax2, hue="Model", palette="Oranges_d", legend=False)
    ax2.set_title("Model RMSE comparison (Lower is better)")
    
    plt.suptitle("Model Evaluation Performance Comparison", y=0.98)
    plt.tight_layout()
    plt.savefig("visualizations/classic_model_comparison.png")
    plt.close()
    print("Saved: visualizations/classic_model_comparison.png")
    
    # Save best models
    joblib.dump(trained_models["Linear Regression"], "models/classic_linear_model.joblib")
    joblib.dump(trained_models["Random Forest"], "models/classic_rf_model.joblib")
    print("Saved classic models: Linear Regression & Random Forest.")
    
    return trained_models, X_train, y_train

def analyze_advertising_impact(lr_model):
    print("\n--- Analyzing Advertising Impact & Spend Elasticity ---")
    coefs = lr_model.coef_
    intercept = lr_model.intercept_
    channels = ["TV", "Radio", "Newspaper"]
    
    print(f"Sales Equation: Sales = {intercept:.4f} + {coefs[0]:.4f} * TV + {coefs[1]:.4f} * Radio + {coefs[2]:.4f} * Newspaper")
    
    impact_df = pd.DataFrame({
        "Channel": channels,
        "Coefficient": coefs,
        "Sales Increase per $1k Spend": coefs
    })
    print("\nCoefficients Analysis:")
    print(impact_df)
    
    # Save coefficient plot
    plt.figure(figsize=(8, 5))
    sns.barplot(data=impact_df, x="Coefficient", y="Channel", hue="Channel", palette=PALETTE[:3], legend=False)
    plt.title("Sales Multipliers (Regression Coefficients)")
    plt.xlabel("Sales Increase (thousand units) per $1,000 ad spend")
    plt.axvline(x=0, color="black", linestyle="--", linewidth=1)
    plt.tight_layout()
    plt.savefig("visualizations/feature_importance.png")
    plt.close()
    print("Saved: visualizations/feature_importance.png")
    
    return impact_df

def optimize_budget(lr_model, total_budget=150.0):
    print(f"\n--- Budget Optimization (Total Budget: ${total_budget:.1f}k) ---")
    coefs = lr_model.coef_
    intercept = lr_model.intercept_
    
    # We want to maximize: intercept + coefs[0]*TV + coefs[1]*Radio + coefs[2]*Newspaper
    # However, standard linear regression predicts infinite returns. 
    # To model realistic diminishing returns, we fit a logarithmic/power model: 
    # Sales = b0 + b1 * log(TV+1) + b2 * log(Radio+1) + b3 * log(Newspaper+1)
    # Let's perform a log regression fit for optimization.
    df = pd.read_csv("Advertising.csv")
    if df.columns[0].startswith("Unnamed") or df.columns[0] == "":
        df = df.iloc[:, 1:]
    
    df_log = df.copy()
    df_log["TV_log"] = np.log1p(df_log["TV"])
    df_log["Radio_log"] = np.log1p(df_log["Radio"])
    df_log["Newspaper_log"] = np.log1p(df_log["Newspaper"])
    
    log_model = LinearRegression()
    log_model.fit(df_log[["TV_log", "Radio_log", "Newspaper_log"]], df_log["Sales"])
    
    b0 = log_model.intercept_
    b1, b2, b3 = log_model.coef_
    
    print("Diminishing Returns Log-Linear Model:")
    print(f"Sales = {b0:.4f} + {b1:.4f} * ln(TV+1) + {b2:.4f} * ln(Radio+1) + {b3:.4f} * ln(Newspaper+1)")
    
    # Save the log-linear model for budget simulation
    joblib.dump(log_model, "models/classic_log_linear_model.joblib")
    
    # Objective function to MINIMIZE (negative Sales to maximize Sales)
    def objective(x):
        TV, Radio, Newspaper = x
        predicted_sales = b0 + b1 * np.log1p(TV) + b2 * np.log1p(Radio) + b3 * np.log1p(Newspaper)
        return -predicted_sales
    
    # Constraint: TV + Radio + Newspaper <= total_budget
    def budget_constraint(x):
        return total_budget - sum(x)
    
    constraints = {"type": "ineq", "fun": budget_constraint}
    bounds = [(0, total_budget), (0, total_budget), (0, total_budget)]
    
    # Initial guess: equal budget split
    x0 = [total_budget/3, total_budget/3, total_budget/3]
    
    opt_result = minimize(objective, x0, method="SLSQP", bounds=bounds, constraints=constraints)
    opt_alloc = opt_result.x
    opt_sales = -opt_result.fun
    
    # Calculate uniform split sales for comparison
    uniform_alloc = [total_budget/3, total_budget/3, total_budget/3]
    uniform_sales = -objective(uniform_alloc)
    
    print("\nOptimization Results:")
    print(f"TV Allocation:        ${opt_alloc[0]:.2f}k ({opt_alloc[0]/total_budget*100:.1f}%)")
    print(f"Radio Allocation:     ${opt_alloc[1]:.2f}k ({opt_alloc[1]/total_budget*100:.1f}%)")
    print(f"Newspaper Allocation: ${opt_alloc[2]:.2f}k ({opt_alloc[2]/total_budget*100:.1f}%)")
    print(f"Optimized Predicted Sales: {opt_sales:.3f} (thousand units)")
    print(f"Uniform Split Predicted Sales: {uniform_sales:.3f} (thousand units)")
    print(f"Sales Increase from Optimization: {((opt_sales - uniform_sales)/uniform_sales)*100:.2f}%")
    
    # Save optimization comparison chart
    opt_df = pd.DataFrame({
        "Allocation Method": ["Equal Split", "Equal Split", "Equal Split", "Optimized", "Optimized", "Optimized"],
        "Channel": ["TV", "Radio", "Newspaper", "TV", "Radio", "Newspaper"],
        "Spend": list(uniform_alloc) + list(opt_alloc)
    })
    
    plt.figure(figsize=(10, 6))
    sns.barplot(data=opt_df, x="Spend", y="Allocation Method", hue="Channel", palette=PALETTE[:3])
    plt.title(f"Budget Allocation Comparison (Total Budget: ${total_budget:.1f}k)")
    plt.xlabel("Ad Spend ($ thousands)")
    plt.ylabel("Allocation Strategy")
    plt.legend(title="Advertising Channel")
    plt.tight_layout()
    plt.savefig("visualizations/budget_allocation_comparison.png")
    plt.close()
    print("Saved: visualizations/budget_allocation_comparison.png")

# ==========================================
# PART 2: ENRICHED CAMPAIGN PLATFORM & TARGET SEGMENT MODEL
# ==========================================

def generate_enriched_campaign_data(num_samples=1000):
    print("\n--- Generating Enriched Campaign Platform & Target Segment Dataset ---")
    np.random.seed(42)
    
    platforms = ["TV", "Radio", "Newspaper", "Social Media", "Search Engine"]
    segments = ["Youth", "Adults", "Seniors"]
    
    # Generate random features
    campaign_platforms = np.random.choice(platforms, num_samples)
    campaign_segments = np.random.choice(segments, num_samples)
    campaign_spend = np.random.uniform(5.0, 450.0, num_samples)
    
    # Define underlying effects (logarithmic spend scaling)
    base_sales = 5.0
    
    platform_multipliers = {
        "Social Media": 1.4,
        "Search Engine": 1.25,
        "TV": 1.15,
        "Radio": 0.95,
        "Newspaper": 0.55
    }
    
    # Segment responsiveness interactions to platform
    # coefficient determines scaling of log(spend)
    interactions = {
        ("Social Media", "Youth"): 0.095,
        ("Social Media", "Adults"): 0.065,
        ("Social Media", "Seniors"): 0.015,
        
        ("Search Engine", "Youth"): 0.070,
        ("Search Engine", "Adults"): 0.080,
        ("Search Engine", "Seniors"): 0.025,
        
        ("TV", "Youth"): 0.020,
        ("TV", "Adults"): 0.070,
        ("TV", "Seniors"): 0.090,
        
        ("Radio", "Youth"): 0.045,
        ("Radio", "Adults"): 0.060,
        ("Radio", "Seniors"): 0.030,
        
        ("Newspaper", "Youth"): 0.005,
        ("Newspaper", "Adults"): 0.015,
        ("Newspaper", "Seniors"): 0.045
    }
    
    sales = []
    for p, s, spend in zip(campaign_platforms, campaign_segments, campaign_spend):
        mult = platform_multipliers[p]
        inter = interactions[(p, s)]
        # Add logarithmic returns
        response = mult * np.log1p(spend) * inter * 130
        noise = np.random.normal(0, 1.2)
        sales_val = base_sales + response + noise
        # Make sure sales are non-negative
        sales.append(max(0.5, sales_val))
        
    df_campaign = pd.DataFrame({
        "Campaign_ID": range(1, num_samples + 1),
        "Platform": campaign_platforms,
        "Target_Segment": campaign_segments,
        "Ad_Spend": campaign_spend,
        "Sales": sales
    })
    
    df_campaign.to_csv("campaign_data.csv", index=False)
    print(f"Saved synthetic dataset campaign_data.csv with {num_samples} rows.")
    return df_campaign

def perform_enriched_eda(df):
    print("\n--- Performing Enriched EDA ---")
    
    # 1. Sales by Platform and Segment
    plt.figure(figsize=(12, 7))
    sns.barplot(
        data=df, 
        x="Platform", 
        y="Sales", 
        hue="Target_Segment", 
        errorbar=None, 
        palette=PALETTE[:3]
    )
    plt.title("Average Sales Performance by Platform and Target Audience Segment")
    plt.xlabel("Advertising Platform")
    plt.ylabel("Average Sales (Units)")
    plt.legend(title="Target Segment")
    plt.tight_layout()
    plt.savefig("visualizations/platform_segment_effectiveness.png")
    plt.close()
    print("Saved: visualizations/platform_segment_effectiveness.png")
    
    # 2. Spend vs Sales by Platform
    g = sns.FacetGrid(df, col="Platform", hue="Target_Segment", palette=PALETTE[:3], height=4, aspect=1.2, sharey=True)
    g.map(sns.scatterplot, "Ad_Spend", "Sales", alpha=0.6)
    g.add_legend(title="Target Segment")
    g.fig.subplots_adjust(top=0.8)
    g.fig.suptitle("Advertising Spend vs Sales across Platforms and Segments")
    g.savefig("visualizations/spend_vs_sales_by_platform.png")
    plt.close()
    print("Saved: visualizations/spend_vs_sales_by_platform.png")

def train_enriched_models(df):
    print("\n--- Training Enriched Campaign Prediction Models ---")
    
    X = df[["Platform", "Target_Segment", "Ad_Spend"]]
    y = df["Sales"]
    
    # Feature engineering: Add non-linear Log of Ad_Spend
    X = X.copy()
    X["Log_Ad_Spend"] = np.log1p(X["Ad_Spend"])
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Preprocessor for pipeline
    categorical_features = ["Platform", "Target_Segment"]
    numeric_features = ["Ad_Spend", "Log_Ad_Spend"]
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(drop="first"), categorical_features),
            ("num", StandardScaler(), numeric_features)
        ]
    )
    
    # Create models
    lr_pipe = Pipeline(steps=[("preprocessor", preprocessor), ("regressor", LinearRegression())])
    rf_pipe = Pipeline(steps=[("preprocessor", preprocessor), ("regressor", RandomForestRegressor(n_estimators=150, random_state=42))])
    gb_pipe = Pipeline(steps=[("preprocessor", preprocessor), ("regressor", GradientBoostingRegressor(n_estimators=150, random_state=42))])
    
    pipes = {
        "Linear Regression": lr_pipe,
        "Random Forest": rf_pipe,
        "Gradient Boosting": gb_pipe
    }
    
    results = []
    
    for name, pipe in pipes.items():
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        
        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2 = r2_score(y_test, preds)
        
        results.append({
            "Model": name,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2
        })
        print(f"Enriched {name:20} | R2: {r2:.4f} | RMSE: {rmse:.4f} | MAE: {mae:.4f}")
        
    # Plot feature importances for Random Forest
    rf_model = rf_pipe.named_steps["regressor"]
    cat_encoder = rf_pipe.named_steps["preprocessor"].named_transformers_["cat"]
    encoded_cat_cols = list(cat_encoder.get_feature_names_out(categorical_features))
    feature_names = encoded_cat_cols + numeric_features
    importances = rf_model.feature_importances_
    
    feat_imp_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    }).sort_values(by="Importance", ascending=False)
    
    plt.figure(figsize=(10, 6))
    sns.barplot(data=feat_imp_df, x="Importance", y="Feature", hue="Feature", palette="Blues_r", legend=False)
    plt.title("Feature Importance - Enriched Random Forest Model")
    plt.xlabel("Importance Weight")
    plt.ylabel("Feature (Includes One-Hot Encoded Variables)")
    plt.tight_layout()
    plt.savefig("visualizations/enriched_feature_importance.png")
    plt.close()
    print("Saved: visualizations/enriched_feature_importance.png")
    
    # Save the pipeline models
    joblib.dump(rf_pipe, "models/enriched_rf_pipeline.joblib")
    joblib.dump(gb_pipe, "models/enriched_gb_pipeline.joblib")
    print("Saved enriched models: Random Forest & Gradient Boosting Pipelines.")
    
    return results

# ==========================================
# MAIN EXECUTION ROUTINE
# ==========================================

def main():
    print("==================================================")
    print("STARTING SALES PREDICTION AND MODEL TRAINING PIPELINE")
    print("==================================================")
    
    # Part 1: Classic model
    df_classic = load_and_clean_classic_data()
    perform_classic_eda(df_classic)
    classic_models, X_train_c, y_train_c = train_classic_models(df_classic)
    analyze_advertising_impact(classic_models["Linear Regression"])
    optimize_budget(classic_models["Linear Regression"], total_budget=150.0)
    
    # Part 2: Enriched platform & segment model
    df_campaign = generate_enriched_campaign_data(num_samples=1000)
    perform_enriched_eda(df_campaign)
    train_enriched_models(df_campaign)
    
    print("\n==================================================")
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("All models and visualizations are saved under '/models' and '/visualizations'")
    print("==================================================")

if __name__ == "__main__":
    main()
