import os
import sys
import joblib
import numpy as np
import pandas as pd

# Load saved models
try:
    classic_rf = joblib.load("models/classic_rf_model.joblib")
    classic_lr = joblib.load("models/classic_linear_model.joblib")
    classic_log_lr = joblib.load("models/classic_log_linear_model.joblib")
    enriched_rf = joblib.load("models/enriched_rf_pipeline.joblib")
except FileNotFoundError as e:
    print(f"Error: Model files not found under 'models/' directory. Please run 'model_training.py' first.")
    print(f"Details: {e}")
    sys.exit(1)

def print_header(title):
    print("\n" + "=" * 60)
    print(f" {title.center(58)} ")
    print("=" * 60)

def get_float_input(prompt, min_val=0.0):
    while True:
        try:
            val = float(input(prompt))
            if val < min_val:
                print(f"Value must be at least {min_val}. Try again.")
                continue
            return val
        except ValueError:
            print("Invalid number. Please enter a valid decimal number.")

def predict_classic():
    print_header("CLASSIC SALES PREDICTOR (TV, Radio, Newspaper)")
    print("Input the advertising budgets (in thousands of dollars) to predict sales.\n")
    
    tv = get_float_input("Enter TV Advertising Budget ($k): ")
    radio = get_float_input("Enter Radio Advertising Budget ($k): ")
    newspaper = get_float_input("Enter Newspaper Advertising Budget ($k): ")
    
    # Format as DataFrame for model consumption
    input_data = pd.DataFrame([[tv, radio, newspaper]], columns=["TV", "Radio", "Newspaper"])
    
    # Get predictions
    pred_rf = classic_rf.predict(input_data)[0]
    pred_lr = classic_lr.predict(input_data)[0]
    
    print("\n" + "-" * 40)
    print("PREDICTION RESULTS:")
    print("-" * 40)
    print(f"Linear Regression Forecast: {pred_lr:.3f} thousand units")
    print(f"Random Forest Regressor Forecast: {pred_rf:.3f} thousand units")
    print("-" * 40)
    print("Note: 1 unit of predicted Sales typically represents 1,000 product sales.")

def predict_enriched():
    print_header("ENRICHED PLATFORM & TARGET SEGMENT PREDICTOR")
    
    # 1. Select Platform
    platforms = ["TV", "Radio", "Newspaper", "Social Media", "Search Engine"]
    print("Select the Advertising Platform:")
    for idx, p in enumerate(platforms, 1):
        print(f"  {idx}. {p}")
    
    while True:
        try:
            choice_p = int(input("\nEnter choice (1-5): "))
            if 1 <= choice_p <= 5:
                selected_platform = platforms[choice_p - 1]
                break
            print("Invalid choice. Please select between 1 and 5.")
        except ValueError:
            print("Please enter a valid integer choice.")
            
    # 2. Select Target Segment
    segments = ["Youth", "Adults", "Seniors"]
    print("\nSelect the Target Audience Segment:")
    for idx, s in enumerate(segments, 1):
        print(f"  {idx}. {s}")
        
    while True:
        try:
            choice_s = int(input("\nEnter choice (1-3): "))
            if 1 <= choice_s <= 3:
                selected_segment = segments[choice_s - 1]
                break
            print("Invalid choice. Please select between 1 and 3.")
        except ValueError:
            print("Please enter a valid integer choice.")
            
    # 3. Input Ad Spend
    spend = get_float_input(f"\nEnter Advertising Spend on {selected_platform} ($k): ")
    
    # Create input DataFrame (must match features trained on)
    input_df = pd.DataFrame({
        "Platform": [selected_platform],
        "Target_Segment": [selected_segment],
        "Ad_Spend": [spend],
        "Log_Ad_Spend": [np.log1p(spend)]
    })
    
    # Run prediction through Pipeline (handles scaling and one-hot encoding internally)
    pred_val = enriched_rf.predict(input_df)[0]
    
    print("\n" + "-" * 50)
    print(f"PREDICTION FOR {selected_platform.upper()} CAMPAIGN:")
    print("-" * 50)
    print(f"Platform:        {selected_platform}")
    print(f"Target Segment:  {selected_segment}")
    print(f"Budget Invested: ${spend:.2f}k")
    print(f"Predicted Sales: {pred_val:.3f} units")
    print("-" * 50)

def optimize_budget_simulation():
    print_header("BUDGET OPTIMIZATION CALCULATOR")
    print("Given a total budget, calculate the optimal distribution across channels to maximize sales.")
    print("Note: This uses the Log-Linear regression model capturing diminishing returns.\n")
    
    total_budget = get_float_input("Enter Total Advertising Budget ($k): ", min_val=1.0)
    
    b0 = classic_log_lr.intercept_
    b1, b2, b3 = classic_log_lr.coef_
    
    # Re-run SLSQP optimization dynamically
    from scipy.optimize import minimize
    
    def objective(x):
        TV, Radio, Newspaper = x
        return -(b0 + b1 * np.log1p(TV) + b2 * np.log1p(Radio) + b3 * np.log1p(Newspaper))
        
    def constraint(x):
        return total_budget - sum(x)
        
    cons = {"type": "ineq", "fun": constraint}
    bounds = [(0, total_budget), (0, total_budget), (0, total_budget)]
    x0 = [total_budget/3, total_budget/3, total_budget/3]
    
    res = minimize(objective, x0, method="SLSQP", bounds=bounds, constraints=cons)
    tv_opt, radio_opt, news_opt = res.x
    opt_sales = -res.fun
    
    # Equal split comparison
    eq_sales = -objective([total_budget/3, total_budget/3, total_budget/3])
    
    print("\n" + "-" * 50)
    print(f"OPTIMAL DISTRIBUTION FOR ${total_budget:.2f}k BUDGET:")
    print("-" * 50)
    print(f"TV Allocation:        ${tv_opt:.2f}k ({tv_opt/total_budget*100:.1f}%)")
    print(f"Radio Allocation:     ${radio_opt:.2f}k ({radio_opt/total_budget*100:.1f}%)")
    print(f"Newspaper Allocation: ${news_opt:.2f}k ({news_opt/total_budget*100:.1f}%)")
    print("-" * 50)
    print(f"Optimized Predicted Sales: {opt_sales:.3f} thousand units")
    print(f"Equal Split Predicted Sales: {eq_sales:.3f} thousand units")
    print(f"Optimization Performance Boost: {((opt_sales - eq_sales)/eq_sales)*100:.2f}% improvement")
    print("-" * 50)

def main():
    while True:
        print_header("SALES PREDICTION & OPTIMIZATION SYSTEM")
        print("  1. Predict Sales using Classic Model (TV, Radio, Newspaper spends)")
        print("  2. Predict Sales using Enriched Platform & Target Audience Segment Model")
        print("  3. Optimize Ad Budget Distribution")
        print("  4. Exit")
        
        choice = input("\nEnter your option (1-4): ").strip()
        
        if choice == "1":
            predict_classic()
        elif choice == "2":
            predict_enriched()
        elif choice == "3":
            optimize_budget_simulation()
        elif choice == "4":
            print("\nExiting. Thank you for using the Sales Prediction System!")
            break
        else:
            print("\nInvalid option. Please choose a number from 1 to 4.")
            
        input("\nPress Enter to return to the Main Menu...")

if __name__ == "__main__":
    main()
