# House Price Prediction using XGBoost Regressor

A machine learning project that estimates the sale price of a home in King County, Washington (USA) from its size, build quality, age and location.

## 1. Problem Statement

Valuing a property by hand is complex and open to human bias. A price that is too high can leave a home unsold, and one that is too low loses the seller money. This project builds an automated price estimate as a supervised regression problem, using gradient boosting to capture how features such as location, living area and grade interact.

## 2. Dataset

`kc_house_data.csv`: 21,613 sales from May 2014 to May 2015, with 21 columns and no missing values. The median price is $450,000.

| Column | Meaning |
|---|---|
| `id`, `date` | Home identifier and date of sale |
| `bedrooms`, `bathrooms`, `floors` | Layout |
| `sqft_living`, `sqft_lot` | Living area and lot area |
| `sqft_above`, `sqft_basement` | Area above ground and basement area |
| `sqft_living15`, `sqft_lot15` | Living and lot area of 15 neighbouring homes |
| `waterfront`, `view` | Waterfront flag and view rating |
| `condition`, `grade` | Condition and build quality ratings |
| `yr_built`, `yr_renovated` | Year built and year renovated (0 if never) |
| `zipcode`, `lat`, `long` | Location |
| `price` | **Target** (US$) |

## 3. What I Did

1. **Imported libraries:** pandas, NumPy, Matplotlib, Seaborn, scikit-learn, XGBoost, SHAP and joblib.
2. **Loaded the data** and checked its shape, data types, summary statistics and missing values.
3. **Explored the data** with count plots, area histograms and box plots of price against key features.
4. **Engineered features:**
   - Age: `house_age`, `is_renovated`, `years_since_renovation`
   - Location: target-encoded zipcode, `lat_bin`, `long_bin`
   - Ratios: `living_to_lot_ratio`, `bath_to_bed_ratio`, `living_space_pct`
5. **Split the data** 80/20 into 17,290 training and 4,323 test rows (`random_state=42`).
6. **Developed models:** compared six regressors and tuned XGBoost with `RandomizedSearchCV`.
7. **Explained the model** with feature importance and SHAP.
8. **Built an inference pipeline** to price sample homes.

## 4. What I Added Extra

| Addition | What it does |
|---|---|
| Better location features | Exact `lat` and `long`, distance to downtown Seattle, and the price level of the 15 nearest training sales |
| Log-price target | Trains on the logarithm of price to reduce the pull of very expensive homes |
| Price range | Gives an approximate 80% range around each estimate |
| Comparable sales | Shows five nearby sales of similar size and grade, with a map |
| Asking-price checker | Says whether a price is below, within or above the likely range |
| Renovation what-if | Shows how the estimate changes with a bathroom, more space, a higher grade or a renovation |
| Price map | Shows how prices vary by location |

### Testing the model improvements

Each option was scored with 3-fold cross-validation on the training data.

| Variant | R² | Average error (MAE) | Median % error |
|---|---|---|---|
| Original features | 0.884 | $70,702 | 9.76% |
| + log-price target | 0.881 | $69,495 | 9.37% |
| + exact location | 0.895 | $66,224 | 9.04% |
| + exact location and log | 0.898 | $64,035 | 8.67% |
| + neighbour price | 0.901 | $64,364 | 8.81% |
| + neighbour price and log (**selected**) | 0.901 | $63,189 | 8.47% |

### Code fixes and improvements

- **Removed data leakage:** zipcode averages were calculated using test prices. They are now learned from training data only.
- **One pipeline:** the same steps are used for training and prediction.
- **Input validation:** the prediction function checks for missing fields, invalid areas, unknown zipcodes and locations outside King County.
- **Sample input:** the coordinates did not match zipcode 98001, so the zipcode's own centre is used.

## 5. Results

### Baseline comparison (test set, original feature set)

| Model | R² | MAE | RMSE |
|---|---|---|---|
| XGBoost | 0.864 | $76,307 | $143,133 |
| K-Neighbors | 0.813 | $87,985 | $168,107 |
| Ridge | 0.784 | $104,960 | $180,510 |
| Lasso | 0.784 | $104,963 | $180,511 |
| Linear Regression | 0.784 | $104,963 | $180,512 |
| Decision Tree | 0.675 | $108,556 | $221,684 |

### Final model

**Settings:** `n_estimators=500`, `max_depth=5`, `learning_rate=0.05`, `subsample=1.0`, `colsample_bytree=0.7`, `reg_alpha=1`, `reg_lambda=1.5`.

| Data | R² | MAE | RMSE |
|---|---|---|---|
| Training | 0.948 | $49,424 | $82,763 |
| Test | 0.914 | $63,059 | $114,191 |

### Before and after (same test homes)

| | R² | MAE | Median % error |
|---|---|---|---|
| Original setup | 0.855 | $75,589 | 9.6% |
| Refined pipeline | 0.914 | $63,059 | 8.0% |

**Most important features:** neighbour price (0.27), grade (0.20), living area (0.14) and zipcode (0.11).

The price range contained the actual price for 80.2% of test homes.

### Sample predictions

| Home | Estimate | Likely range |
|---|---|---|
| Sample home, zipcode 98001 | $263,697 | $220,808 to $313,379 |
| Same home, Ballard 98117 | $606,225 | $507,626 to $720,442 |
| Same home, Bellevue 98004 | $815,691 | $683,023 to $969,373 |
| Larger grade-10 home, 98040 | $1,266,231 | $1,060,286 to $1,504,799 |

## 6. How to Run

1. Open `House_Price_Prediction_XGBoost.ipynb` in Google Colab.
2. Upload `kc_house_data.csv` to the session.
3. Select **Runtime → Run all**.

The notebook searches 20 combinations with 3 folds by default. Set `FULL_SEARCH = True` for 50 combinations with 5 folds, which takes longer and may change the results. The trained model is saved as `house_price_bundle.pkl`. To load it in a new session, first define `engineer` and `NeighbourPrice` from section 4.

## 7. Limitations

- Estimates reflect 2014–2015 King County prices. They are not current values and do not apply elsewhere.
- Interior photos, school ratings and market trends are not in the data.
- 59 test sales are of homes that also appear in training, which may make test scores slightly optimistic.
- The what-if figures describe the model's behaviour and do not show what a renovation would earn.
- Distance to downtown is a straight line, not a travel distance.

## 8. Future Scope

- Train on earlier sales and test on later ones.
- Keep all sales of the same home on one side of the split.
- Add school, transport and neighbourhood data.
- Compare with LightGBM and CatBoost.
- Deploy the model as a web app.

## 9. Conclusion

XGBoost performed best of the six models compared. After the improvements, the final model explains about 91% of the price variation in the test set, with an average error of about $63,000 and a median error of 8.0%. The average error is about 17% lower than in the original setup.

The neighbourhood price level, build grade and living area had the most influence on predictions. Better location information brought a clear gain, which shows that good features matter as much as the choice of algorithm. Removing the data leakage also made the evaluation more trustworthy.

The price range, comparable sales and asking-price checker help a user judge how far to rely on an estimate. The model is a useful benchmark for this dataset, but real pricing decisions should also consider current listings and a property inspection.
