# 📈 Simple Linear Regression From Scratch

A beginner-friendly implementation of **Simple Linear Regression from scratch using Python and NumPy/Pandas concepts**, without using `sklearn` to train the model.

The project uses a restaurant dataset to predict **Aggregate Rating** from **Votes**.

## 📌 Project Overview

This project demonstrates how Simple Linear Regression works internally by implementing the mathematical calculations manually.

The model learns the relationship between:

* **Input Feature (X):** Votes
* **Target (y):** Aggregate Rating

The model uses the equation:

[
\hat{y} = mx + b
]

Where:

* `m` = Slope
* `b` = Intercept
* `x` = Input feature
* `ŷ` = Predicted value

## 🧮 Linear Regression Formula

The slope is calculated using:

[
m =
\frac{\sum (x_i-\bar{x})(y_i-\bar{y})}
{\sum (x_i-\bar{x})^2}
]

The intercept is:

[
b = \bar{y} - m\bar{x}
]

Finally, prediction is calculated as:

[
\hat{y} = mx + b
]

## 📊 Dataset

The project uses a cleaned restaurant dataset stored as:

```text
clean_data.csv
```

The numerical dataset contains **9,551 rows** and **9 columns** before selecting the feature and target.

For Simple Linear Regression:

```python
X = df["Votes"]
y = df["Aggregate rating"]
```

Therefore:

```text
X → Votes
y → Aggregate Rating
```

## 🛠️ Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Linear Regression Mathematics

## 📂 Project Structure

```text
simpleLinearRegression/
│
├── clean_data.csv
├── simpleLR.py
└── README.md
```

## 🔨 Model Implementation

The model is implemented using a custom Python class:

```python
class SimpleLR:

    def __init__(self):
        self.b = None
        self.m = None

    def fit(self, X_train, y_train):

        num = 0
        den = 0

        x_mean = X_train.mean()
        y_mean = y_train.mean()

        for i in range(X_train.shape[0]):

            num += (X_train.iloc[i] - x_mean) * \
                   (y_train.iloc[i] - y_mean)

            den += (X_train.iloc[i] - x_mean) ** 2

        self.m = num / den

        self.b = y_mean - (self.m * x_mean)

    def predict(self, X_test):

        return self.m * X_test + self.b
```

## ✂️ Train-Test Split

The dataset is divided into training and testing sets using:

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
```

This gives:

* **80% Training Data**
* **20% Testing Data**
* `random_state=42` for reproducibility

## 🧪 Example Result

After training, the model produced approximately:

```text
Slope (m):       0.0011193006383762127
Intercept (b):   2.4863517368336754
```

For one test example:

```text
Votes:           54
Actual Rating:   2.1
Predicted:       2.546793971305991
```

The prediction is generated using:

[
\hat{y} = 0.0011193(54) + 2.48635
]



## 🎯 Learning Objectives

Through this project, I learned:

* How Simple Linear Regression works mathematically
* How to calculate slope manually
* How to calculate the intercept
* How the prediction equation works
* How to implement `.fit()` and `.predict()`
* How to split data into training and testing sets
* How to evaluate regression models
* Why `+=` is required when calculating summations
* The difference between Simple and Multiple Linear Regression

## ⚠️ Important Note

This project intentionally implements the regression algorithm **from scratch** rather than using:

```python
from sklearn.linear_model import LinearRegression
```

Scikit-learn is used only for **train-test splitting and model evaluation**, not for training the regression model.

## 🚀 Future Improvements

Possible improvements include:

* Add visualization of the regression line
* Add MAE, MSE, RMSE and R² results
* Implement Multiple Linear Regression from scratch
* Add feature scaling
* Compare the custom model with Scikit-learn's `LinearRegression`
* Create a reusable ML pipeline

## 👨‍💻 Author

**MD Deloar HOSSEN**

GitHub: `deloar012`

---

⭐ If you find this project useful, feel free to star the repository.
