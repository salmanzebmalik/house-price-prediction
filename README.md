# House Price Prediction

**Goal:** Predict housing sale prices using regression models.  
**Dataset:** [Kaggle House Prices](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques).  
**Tech stack:** Python, pandas, scikit-learn, matplotlib, Streamlit (optional app).

## 1. Problem
Regression: predict `SalePrice` from >70 features (lot area, rooms, neighborhood, etc.).

## 2. Data
Download `train.csv` and `test.csv` from Kaggle and place them in `data/raw/`.

## 3. Approach
- EDA → distributions, correlations, outliers  
- Feature engineering → log-transform skewed vars, encode categorical features  
- Baseline: Linear Regression  
- Compare: Ridge, Lasso, Random Forest, Gradient Boosting  
- Validation: K-Fold CV

## 4. Results
Main metric = RMSE (Root Mean Squared Error). Report baseline vs tuned.

## 5. Reproducibility
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
streamlit run app/app.py (Optional)
