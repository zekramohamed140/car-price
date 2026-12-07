# car-price-prediction

# 🚗 Used Car Price Prediction

## 📌 Overview

A Machine Learning project that predicts the selling price of used cars based on their specifications and features.

The project trains and compares multiple regression models, selects the best-performing model, and saves it along with the required application options for integration into a web application.

## 🎯 Features

- Used car price prediction.
- Data cleaning and preprocessing.
- Missing value handling.
- Numerical feature scaling.
- Categorical feature encoding.
- Comparison of multiple regression algorithms.
- Automatic best model selection.
- Saving the trained model for deployment.
- Generating dynamic dropdown options for the application.
- Saving model evaluation metrics.

## 📊 Dataset

**Dataset:** Car Details V4 (`car details v4.csv`)

The dataset includes the following features:

- Make and Model
- Year
- Kilometer
- Fuel Type
- Transmission
- Engine
- Max Power
- Max Torque
- Drivetrain
- Location
- Color
- Owner
- Seller Type
- Length, Width, and Height
- Seating Capacity
- Fuel Tank Capacity

**Target Variable:** `Price`

## ⚙️ Data Preprocessing

The preprocessing pipeline includes:

1. Extracting numerical values from Engine, Max Power, and Max Torque.
2. Handling missing values:
   - Median imputation for numerical features.
   - Most frequent imputation for categorical features.
3. Applying StandardScaler to numerical features.
4. Applying One-Hot Encoding to categorical features.
5. Handling unknown and infrequent categories.
6. Applying `log1p()` transformation to the target variable to reduce skewness.

All preprocessing steps are integrated into a Scikit-learn Pipeline.

## 🤖 Machine Learning Models

Three regression algorithms are trained and evaluated:

| Model | Description |
|---|---|
| Ridge Regression | Linear regression with L2 regularization |
| Random Forest Regressor | Ensemble model based on multiple decision trees |
| Gradient Boosting Regressor | Ensemble model that sequentially improves prediction errors |

### Model Training & Selection

- Split the dataset into 80% training and 20% testing.
- Train all candidate models using the same preprocessing pipeline.
- Compare model performance using evaluation metrics.
- Select the best model based on the highest R² score on the log-transformed target.
- Retrain the selected model using the entire dataset.
- Save the final trained pipeline using Joblib.

## 📈 Model Evaluation

The models are evaluated using:

- **R² Score (Log):** Measures how well the model explains variance in log-transformed prices.
- **R² Score (Price):** Measures prediction performance on original prices.
- **MAE:** Mean Absolute Error, measuring the average absolute prediction error.
- **MAPE:** Mean Absolute Percentage Error, measuring prediction error as a percentage.

Evaluation results are saved automatically in `metrics.json`.

## 📁 Project Structure

```text
Used-Car-Price-Prediction/
│
├── car details v4.csv
├── train.py
├── model.joblib
├── options.json
├── metrics.json
└── README.md
```

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- JSON

## 🚀 Installation & Usage

### 1. Clone the Repository

```bash
git clone https://github.com/zekramohamed140/used-car-price-prediction.git
```

### 2. Navigate to the Project Directory

```bash
cd used-car-price-prediction
```

### 3. Install Dependencies

```bash
pip install pandas numpy scikit-learn joblib
```

### 4. Add the Dataset

Place `car details v4.csv` in the project root directory.

### 5. Train the Model

Run the following command:

```bash
python train.py
```

### 6. Generated Files

After successful execution, three files will be generated:

| File | Description |
|---|---|
| `model.joblib` | The best trained machine learning pipeline. |
| `options.json` | Dropdown options, numerical ranges, model specifications, and default values for the application. |
| `metrics.json` | Best model name, evaluation results, and dataset size. |

## 🔗 Application Integration

The generated files are designed to support a user-friendly car price prediction application.

- **model.joblib:** Loads the trained model to predict car prices.
- **options.json:** Provides dynamic dropdown menus and car specifications.
- **metrics.json:** Stores model performance information.

## 🔮 Future Improvements

- Hyperparameter tuning to improve prediction accuracy.
- Experimenting with additional regression algorithms.
- Adding more relevant car features.
- Developing an interactive web application.
- Deploying the application online.

## 👩‍💻 Author

**Zekra Tarek**

Machine Learning | Python Development
