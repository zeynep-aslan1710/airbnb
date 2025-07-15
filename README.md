# 🏡 Airbnb Price Prediction with Multimodal Machine Learning

This project predicts Airbnb listing prices by combining tabular, textual, spatial, and visual data. It includes extensive preprocessing, sentiment analysis, and modeling using baseline and multimodal models.

---

## 📁 Project Structure

```
airbnb/
├── data/
│   ├── raw/                       # Original data: listings.csv, reviews.csv, geojson
│   └── processed/                 # Cleaned datasets: listings_processed.csv, avg_sentiment.csv, etc.
├── outputs/
│   ├── plots/                     # Model results and evaluation plots
│   └── csvs/                      # True vs Predicted values (logged and unlogged)
├── models/
│   ├── train_model.py             # Universal train/eval pipeline
│   ├── model definitions          # XGBoost, MLP, Linear, RandomForest
│   └── main.py                    # Run and compare all models
├── src/
│   ├── data_cleaning.py           # Feature engineering & EDA helpers
│   └── sentiment_analysis.py      # TextBlob, VADER, and BERT-based sentiment processing
└── notebooks/
    └── *.ipynb                    # Interactive EDA, visualizations
```

---

## 🔧 Installation

```bash
git clone https://github.com/your-username/airbnb-price-prediction.git
cd airbnb-price-prediction
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

---

## 📊 Data Sources

* `listings.csv`: Base dataset with metadata of each listing.
* `reviews.csv`: Contains customer reviews used for sentiment features.
* `neighbourhoods.geojson`: Geospatial boundaries of listing areas.

---

## 🧼 Data Preprocessing

* Missing values are filled using median/mode strategies.
* Redundant columns are dropped.
* Features are engineered from:
  * `description` length, word count, sentiment words.
  * `amenities` categorized into dominant groups.
  * Temporal features: host/review days since.
  * Sentiment scores from review texts.

Run the main cleaning script:

```bash
python src/main.py
```

---

## 💬 Sentiment Analysis

Three different sentiment strategies are implemented:

* **TextBlob**: Basic polarity analysis.
* **VADER**: Rule-based model optimized for social media text.
* **BERT**: Deep contextual model using `transformers`.

Sentiment results are aggregated by listing and saved to:

* `avg_sentiment.csv`
* `avg_sentiment_vader.csv`
* `avg_sentiment_bert.csv` *(optional)*

---

## 🤖 Modeling Overview

Baseline Models:

* `Linear Regression`
* `Random Forest`
* `Multilayer Perceptron (MLP)`

Multimodal Extensions:

* **XGBoost + Text** (avg sentiment)
* **Neural Networks + Images**
* **Spatial Visualizations** with `GeoJSON`

📈 Evaluation Metrics:

* R² Score
* Mean Squared Error (MSE)
* Root Mean Squared Error (RMSE)
* True vs Predicted plots

Run all models:

```bash
python models/main.py
```

Results are saved in the `outputs/` directory.

---

## 📒 Notebooks

Exploratory analysis, visualizations, and debugging are presented in the `notebooks/` directory. These include:

* Feature distributions
* Price vs sentiment plots
* Loss curves for each model

---

## 🧪 Example Output

* `xgboost_results_log.png`: XGBoost performance with log-transformed price.
* `mlp_results_nolog.png`: MLP predictions (unlogged).
* `true_vs_predicted_log.csv`: Evaluation data for visual comparison.

---

## 📌 Notes

* Log transformation is applied to `price` for stable regression.
* Feature scaling is performed only on numeric columns.
* Boolean (`t/f`) and categorical columns are label-encoded or one-hot encoded depending on context.
* Geospatial features are used for clustering and visualization only.

---

## 📬 Author

**İrem Berna Güven**  
**Fatma Müge Tekin**
**Zeynep Aslan**
For questions or suggestions, feel free to open an issue or reach out via GitHub.

---

## 📄 License

This project is for educational use only.
