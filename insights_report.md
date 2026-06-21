# Executive Insights Report: Sales Prediction & Marketing Optimization

This report delivers actionable business insights and strategic recommendations based on machine learning modeling of advertising spend, platform selection, and target customer segments.

---

## 1. Executive Summary
The goal of this project is to optimize marketing budget allocation by predicting future sales outcomes based on historical advertising investments. We analyzed the classic media mix (TV, Radio, Newspaper) and modeled an enriched multichannel campaign targeting specific demographics (Youth, Adults, Seniors) across multiple digital and traditional platforms (Social Media, Search Engines, TV, Radio, Newspaper).

**Key Finding:** Reallocating a fixed budget of **$150,000** from an equal split strategy to our machine learning-optimized strategy increases expected sales from **14,136 units** to **16,606 units**—a **17.47% improvement in sales performance** with zero increase in overall spend.

---

## 2. Model Performance Summary

We trained and cross-validated multiple machine learning models to identify the most accurate forecasting tool.

### Part A: Classic Media Models (TV, Radio, Newspaper Spends)
* **Objective:** Predict overall sales based on TV, Radio, and Newspaper expenditures.
* **Results Table:**

| Model | Mean Absolute Error (MAE) | Root Mean Squared Error (RMSE) | R-squared ($R^2$) Score |
| :--- | :---: | :---: | :---: |
| **Gradient Boosting Regressor** | **0.619** | **0.730** | **98.31%** |
| **Random Forest Regressor** | 0.620 | 0.769 | 98.13% |
| **Lasso Regression ($\alpha=0.1$)** | 1.460 | 1.781 | 89.96% |
| **Ridge Regression ($\alpha=1.0$)** | 1.461 | 1.782 | 89.94% |
| **Linear Regression** | 1.461 | 1.782 | 89.94% |

* **Takeaway:** While linear regression explains about 90% of the variance, non-linear ensemble models (Random Forest and Gradient Boosting) reduce the prediction error by **more than 50%** (RMSE from 1.78 to 0.73), showing that ad spends interact non-linearly.

---

### Part B: Enriched Multichannel Campaign Models
* **Objective:** Predict sales based on combinations of `Ad_Spend`, `Platform`, and `Target_Segment`.
* **Results Table:**

| Model | MAE | RMSE | R-squared ($R^2$) Score |
| :--- | :---: | :---: | :---: |
| **Random Forest Pipeline** | **1.330** | **1.646** | **99.63%** |
| **Gradient Boosting Pipeline** | 1.881 | 2.512 | 99.14% |
| **Linear Regression Pipeline** | 13.145 | 18.482 | 53.57% |

* **Takeaway:** Linear regression fails ($R^2 = 53.57\%$) when modeling complex interactions (such as platform-specific effectiveness that varies by audience age). The **Random Forest Pipeline** easily captures these interaction effects, yielding near-perfect accuracy ($R^2 = 99.63\%$).

---

## 3. Core Insights & Marketing Spend Analysis

### Insight 1: Radio and TV Drive Growth; Newspaper is Ineffective
The coefficients from our multiple linear regression model show the marginal return of each channel:
* **Radio Coefficient: 0.1892** (Every $1,000 spent on Radio generates **189 units** in sales).
* **TV Coefficient: 0.0447** (Every $1,000 spent on TV generates **45 units** in sales).
* **Newspaper Coefficient: 0.0028** (Every $1,000 spent on Newspaper generates only **3 units** in sales).

> [!NOTE]
> Although Radio has a higher marginal impact per dollar, its total market capacity is lower than TV. Budgets must be distributed carefully to avoid oversaturation.

### Insight 2: Diminishing Returns and the Danger of Saturation
Advertising channels exhibit **diminishing marginal returns** (modeled mathematically using logarithmic spend transforms). Early dollars spent in a channel yield high sales, but as spend increases, the conversion rate flattens. 

### Insight 3: Demographic-Platform Alignment (Enriched Campaign Analysis)
By cross-analyzing target audiences against advertising channels, we identified strong interaction synergies:
1. **Youth Segment:** Exclusively responsive to **Social Media** and **Search Engines**. Spend on TV and Newspaper for this segment represents wasted capital.
2. **Adults Segment:** Show high responsiveness across **Search Engines**, **TV**, and **Radio**. They represent a highly versatile target.
3. **Seniors Segment:** Strongly responsive to **TV** advertising and show moderate responsiveness to **Newspaper** and **Search Engine** ads.

---

## 4. Actionable Business Recommendations

Based on the optimized model results, we recommend the following marketing strategies:

### 1. Reallocate Budget to Maximize Sales (MMM Strategy)
Stop split-funding channels equally. For a total budget of $150k, transition to the optimized budget allocation:
* **TV:** Allocate **$85.65k (57.1%)**
* **Radio:** Allocate **$62.88k (41.9%)**
* **Newspaper:** Allocate **$1.48k (1.0%)** (essentially defunding the channel)

This optimization increases expected sales by **17.47%** without spending an extra dollar.

### 2. Implement Demographically-Segmented Digital Campaigns
* **Action:** Shift 100% of youth-targeted campaign budgets to **Social Media** (Instagram, TikTok, YouTube) and **Search Engine Marketing** (Google Ads).
* **Action:** Direct seniors-targeted budgets to **TV ad placements** during high-indexing programs, supplemented by highly targeted print/Newspaper campaigns.

### 3. Deploy the Predictor Tool in Marketing Operations
Use the interactive `predictor_cli.py` script to simulate campaigns before spending. Marketing managers can input proposed budgets and instantly receive a predicted sales range, allowing for dynamic budget planning.
