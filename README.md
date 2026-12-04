# Online Sales Data Analysis Using Python

**An End-to-End Data Analysis and Machine Learning Project**

This project was developed as part of my practical learning journey in Data Analytics, focusing on Python-based data analysis, visualization and introductory machine learning.

---

## 1. Project Overview

This project focuses on analysing an online sales dataset using Python to understand business performance, identify sales trends and explore customer and product purchasing patterns.

The project covers the complete data analysis workflow, including data loading, cleaning, preprocessing, feature engineering, Exploratory Data Analysis (EDA), data visualization and machine learning.

A Random Forest Regression model is also implemented as a beginner-level demonstration of supervised machine learning.

## 2. Project Objectives

- Analyse overall sales performance.
- Identify top-performing product categories and products.
- Compare sales performance across countries.
- Understand Online and In-store sales contributions.
- Examine monthly and yearly sales trends.
- Analyse customer purchasing patterns and return status.
- Explore relationships between sales and numerical variables.
- Build and evaluate a regression model.

## 3. Dataset

**Source:** [Online Sales Dataset – Kaggle](https://www.kaggle.com/datasets/yusufdelikkaya/online-sales-dataset)

The dataset contains transaction-level information, including:

- Invoice Number
- Product Code and Description
- Quantity
- Invoice Date
- Unit Price
- Customer ID
- Country
- Discount
- Payment Method
- Shipping Cost
- Product Category
- Sales Channel
- Return Status
- Shipment Provider
- Warehouse Location
- Order Priority

**Original dataset:** 49,782 records and 17 columns.

**Cleaned dataset:** 47,293 records.

*Note: The dataset is not included in this repository. Download it from Kaggle before running the notebook.*

## 4. Tools and Technologies

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Google Colab | Development environment |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical calculations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine learning and model evaluation |

## 5. Project Workflow

### 5.1 Data Loading and Exploration

- Imported the dataset using Pandas.
- Examined the first few records.
- Checked dataset dimensions, column names and data types.
- Identified missing values and duplicate records.

### 5.2 Data Cleaning and Preprocessing

- Handled missing CustomerID values using a placeholder.
- Filled missing ShippingCost values using the median.
- Replaced missing WarehouseLocation values with "Unknown".
- Checked and removed duplicate records.
- Converted InvoiceDate into datetime format.
- Filtered invalid Quantity, UnitPrice and Discount values.

### 5.3 Feature Engineering

Created a new Sales column using the formula:

**Sales = Quantity × UnitPrice × (1 − Discount)**

Extracted additional date features:

- Year
- Month
- MonthName
- Day

### 5.4 Exploratory Data Analysis (EDA)

Performed analysis to understand business performance and identify meaningful patterns.

The analysis includes:

- Key sales performance metrics.
- Sales distribution and outlier analysis.
- Category-wise sales performance.
- Country-wise sales comparison.
- Sales channel analysis.
- Monthly and yearly sales trends.
- Return status distribution.
- Discount vs Sales analysis.
- Quantity vs Sales analysis.
- Correlation analysis.
- Top-performing products.
- Order priority analysis.
- Top customers by sales contribution.

## 6. Key Business Insights

The analysis revealed the following findings:

| Metric / Finding | Result |
|---|---:|
| Total Sales | 44,633,694.47 |
| Total Quantity Sold | 1,177,292 |
| Average Sales per Record | 943.77 |
| Total Orders | 46,134 |
| Total Unique Products | 1,000 |
| Highest-performing Category | Furniture |
| Highest-performing Country | Belgium |
| Top-performing Product | White Mug |

Additional observations:

- Belgium recorded the highest country-wise sales.
- White Mug was the top-performing product based on total sales.
- Online sales were slightly higher than In-store sales.
- Both sales channels contributed almost equally.
- 2024 recorded the highest annual sales in the available data.
- Approximately 9.8% of transaction records were labelled as Returned.

*Note: 2025 contains incomplete data and should not be directly compared with full calendar years.*

## 7. Machine Learning – Sales Prediction

A Random Forest Regressor was implemented to demonstrate a supervised machine learning regression workflow.

**Algorithm:** Random Forest Regressor

**Target Variable:**
- Sales

**Input Features:**
- Quantity
- UnitPrice
- Discount

### 7.1 Model Development

1. Selected the input features and target variable.
2. Split the dataset into training and testing sets.
3. Used an 80:20 train-test split.
4. Trained the Random Forest Regressor with 100 decision trees.
5. Generated predictions using the test dataset.
6. Evaluated model performance using regression metrics.
7. Visualized actual vs predicted sales.
8. Generated predictions for new transaction inputs.

### 7.2 Model Evaluation Results

| Evaluation Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 9.85 |
| Mean Squared Error (MSE) | 261.62 |
| Root Mean Squared Error (RMSE) | 16.17 |
| R² Score | 0.99965 |

The model achieved a high R² score, with predictions closely matching the actual values in the test dataset.

### 7.3 Model Limitation

Sales is calculated directly from Quantity, UnitPrice and Discount using:

`Sales = Quantity × UnitPrice × (1 - Discount)`

The same variables are used as input features for the model. Therefore, the model learns to approximate a value that is directly derived from its inputs.

This introduces target leakage and explains the exceptionally high evaluation score.

The model demonstrates the regression workflow but should not be interpreted as an independent future sales forecasting model.

## 8. How to Run the Project

1. Download the dataset from the Kaggle source provided above.
2. Open the notebook in Google Colab.
3. Upload `online_sales_dataset.csv` to the Colab environment.
4. Run the notebook cells sequentially.
5. Review the data analysis, visualizations and machine learning results.

## 9. Repository Structure

```text
Online-Sales-Analysis/
│
├── Online_Sales_Analysis.ipynb
├── README.md
└── LICENSE
```

## 10. Conclusion

This project demonstrates an end-to-end Python-based data analysis workflow using an online sales dataset.

Through data cleaning, feature engineering and exploratory data analysis, meaningful insights were identified across products, categories, countries, customers and sales channels.

The project also provided practical experience in implementing a Random Forest Regression model and evaluating its performance using standard regression metrics.

Overall, this project strengthened practical skills in Python programming, data analysis, data visualization and introductory machine learning.

---

## Author

**Divyashree S A**

GitHub: [@dcodeforge](https://github.com/dcodeforge)

⭐ If you find this project useful, consider giving the repository a star!
