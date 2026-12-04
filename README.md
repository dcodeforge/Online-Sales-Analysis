# Online Sales Analysis and Machine Learning Using Python

## 1. Project Introduction

This project focuses on analysing an online sales dataset using Python. The main objective is to understand sales performance, identify business trends, explore customer and product behaviour, and apply a machine learning model to predict sales values.

The project uses Python libraries such as Pandas, NumPy, Matplotlib, Seaborn and Scikit-learn for data manipulation, analysis, visualization and machine learning.

## 2. Project Objectives

The key objectives of this project are:

- Understand the structure and characteristics of the sales dataset.
- Clean and prepare the data for analysis.
- Perform feature engineering to create meaningful sales and date-related columns.
- Analyse sales performance across products, categories, countries and sales channels.
- Identify patterns and relationships using data visualizations.
- Build and evaluate a beginner-level machine learning regression model.

## 3. Importing Required Libraries

The required Python libraries are imported to perform different stages of the analysis.

- **Pandas:** Used for loading, cleaning, manipulating and analysing tabular data.
- **NumPy:** Used for numerical operations and statistical calculations.
- **Matplotlib:** Used to create data visualizations.
- **Seaborn:** Used to create statistical visualizations.
- **Scikit-learn:** Used to split the dataset, train the machine learning model and evaluate its performance.

## 4. Loading the Dataset

The online sales dataset is loaded into a Pandas DataFrame.

The dataset contains transaction-level information, including invoice numbers, product details, quantities, unit prices, customer information, discounts, payment methods, shipping costs and order-related details.

The initial dataset contains 49,782 records and 17 columns.

## 5. Initial Data Exploration

Before performing data cleaning, the dataset is explored to understand its structure and quality.

The following checks are performed:

- Displaying the first few records to understand the data.
- Checking the number of rows and columns.
- Examining column names and data types.
- Identifying missing values.
- Checking duplicate records.
- Understanding numerical and categorical columns.

This initial exploration helps identify data quality issues that need to be addressed before analysis.

## 6. Data Cleaning and Preprocessing

Data cleaning is an important step because missing, duplicate or invalid values can affect the accuracy of the analysis.

The following preprocessing steps are performed:

### 6.1 Handling Missing Values

Missing values are identified across the dataset.

- Missing CustomerID values are replaced with `-1` as a placeholder.
- Missing ShippingCost values are filled using the median shipping cost.
- Missing WarehouseLocation values are replaced with `"Unknown"`.

These steps help retain useful transaction records while making missing information identifiable.

### 6.2 Removing Duplicate Records

Duplicate records are checked and removed to avoid counting the same transaction record more than once.

### 6.3 Converting Date Column

The InvoiceDate column is converted into a proper datetime format.

This allows date-based calculations and time-related analysis.

### 6.4 Filtering Invalid Records

Records containing invalid transaction values are filtered out.

The following conditions are applied:

- Quantity must be greater than zero.
- UnitPrice must be greater than zero.
- Discount must not exceed 1.

This removes non-positive quantities, non-positive unit prices and discounts outside the valid range of 0 to 1.

## 7. Feature Engineering

Feature engineering involves creating new columns from existing data to make the dataset more useful for analysis.

### 7.1 Creating the Sales Column

The original dataset does not contain a separate Sales column. Therefore, Sales is calculated using Quantity, UnitPrice and Discount.

**Formula:**

Sales = Quantity × UnitPrice × (1 − Discount)

This formula calculates the transaction sales value after applying the discount.

### 7.2 Extracting Date Features

Additional date-related columns are created from InvoiceDate:

- Year – identifies the transaction year.
- Month – identifies the transaction month.
- MonthName – displays the month name.
- Day – identifies the day of the month.

These features help analyse sales trends over different time periods.

## 8. Creating the Cleaned Dataset

After completing data cleaning and feature engineering, the processed dataset is stored in `clean_df`.

The final cleaned dataset contains 47,293 records.

The dataset is checked again for missing values and duplicate records to ensure it is ready for exploratory data analysis and machine learning.

## 9. Exploratory Data Analysis (EDA)

Exploratory Data Analysis is performed to understand the dataset, discover patterns, identify trends and generate meaningful business insights.

### 9.1 Key Business Performance Metrics

Important sales performance indicators are calculated to understand the overall business performance.

The analysis includes:

- Total Sales
- Total Quantity Sold
- Average Sales per Record
- Maximum Sales
- Minimum Sales
- Total Unique Orders
- Total Unique Customers
- Total Unique Products

These metrics provide an overview of the business's sales performance.

### 9.2 Sales Distribution Analysis

Sales distribution is examined to understand how transaction values are spread across the dataset.

This helps identify common sales ranges and unusually high or low transaction values.

### 9.3 Category-Wise Sales Analysis

Sales are grouped by product category to identify which categories contribute the most to overall sales.

This helps understand product category performance.

### 9.4 Country-Wise Sales Analysis

Sales are analysed across different countries to identify high-performing and low-performing markets.

This helps understand the geographical distribution of sales.

### 9.5 Sales Channel Analysis

Sales performance is compared across different sales channels, such as Online and In-store.

This helps determine how each channel contributes to total sales.

### 9.6 Monthly Sales Analysis

Monthly sales are analysed to identify changes in sales performance throughout the year.

A time-based visualization helps identify monthly patterns and possible seasonal variations.

### 9.7 Yearly Sales Analysis

Sales are grouped by year to understand annual business performance and changes over time.

The year 2025 represents only a partial period in the dataset, so it should not be directly compared with complete years.

### 9.8 Return Status Analysis

The distribution of returned and non-returned records is examined to understand the return pattern in the dataset.

This provides an overview of the proportion of transaction records associated with returns.

### 9.9 Discount vs Sales Analysis

The relationship between discount values and sales is explored to understand how discounts are associated with transaction sales values.

### 9.10 Quantity vs Sales Analysis

The relationship between product quantity and sales is examined to understand how the number of units purchased relates to transaction value.

### 9.11 Correlation Analysis

A correlation matrix is created to examine the relationships between selected numerical variables.

A heatmap is used to represent the correlation values visually.

This helps identify strong and weak relationships between numerical features.

### 9.12 Top 10 Products by Sales

Products are ranked based on their total sales contribution.

The top 10 products are identified to understand which products generate the highest sales.

### 9.13 Order Priority Analysis

Sales are grouped by order priority to understand how different priority levels contribute to overall sales.

### 9.14 Top 10 Customers by Sales

Customer-level sales are analysed to identify the customers contributing the highest sales values.

This helps understand customer purchasing contributions.

## 10. Key Findings from EDA

The exploratory analysis provides the following observations:

- Total sales generated by the cleaned dataset are approximately 44.63 million.
- Total quantity sold is 1,177,292 units.
- Furniture is the highest-performing product category by sales.
- Belgium contributes the highest country-wise sales.
- White Mug is the top product by sales.
- Online and In-store channels contribute nearly equal sales.
- The year 2024 records the highest annual sales among the years analysed.
- The dataset contains both returned and non-returned transaction records.

These findings help summarize the overall sales performance and identify important business patterns.

## 11. Machine Learning – Sales Prediction

After completing exploratory data analysis, a machine learning model is developed to demonstrate a supervised regression workflow.

The objective is to estimate Sales using selected transaction-level features.

### 11.1 Why Machine Learning?

Machine learning allows a model to learn patterns from data and generate predictions for new inputs.

In this project, regression is selected because the target variable, Sales, is a continuous numerical value.

### 11.2 Selecting Features and Target

The following three independent variables are selected as model features:

- Quantity
- UnitPrice
- Discount

The target variable is:

- Sales

The features are stored in `X`, while the target variable is stored in `y`.

This separation helps Scikit-learn understand which columns should be used as inputs and which value the model needs to estimate.

### 11.3 Splitting the Dataset

The dataset is divided into training and testing subsets using an 80:20 ratio.

- 80% of the data is used to train the model.
- 20% of the data is used to evaluate the model.

The `random_state=42` parameter is used to make the split reproducible.

### 11.4 Selecting the Machine Learning Algorithm

A Random Forest Regressor is selected for this project.

Random Forest is an ensemble learning algorithm that combines predictions from multiple decision trees to produce a final prediction.

It is suitable for demonstrating regression because it can model non-linear relationships between input features and a numerical target.

### 11.5 Training the Model

The Random Forest Regressor is trained using the training dataset.

During training, the model learns relationships between Quantity, UnitPrice, Discount and Sales.

### 11.6 Making Predictions

After training, the model is used to predict Sales values for the test dataset.

The predicted values are compared with the actual Sales values to evaluate the model.

## 12. Model Evaluation

The model is evaluated using four regression metrics.

### 12.1 Mean Absolute Error (MAE)

MAE measures the average absolute difference between actual and predicted values.

A lower MAE indicates smaller average prediction errors.

### 12.2 Mean Squared Error (MSE)

MSE calculates the average squared difference between actual and predicted values.

It gives more weight to larger prediction errors.

### 12.3 Root Mean Squared Error (RMSE)

RMSE is the square root of MSE.

It measures prediction error in the same unit as the target variable, making it easier to interpret.

### 12.4 R-squared (R²)

R² measures how closely the model's predictions fit the actual target values.

A value closer to 1 indicates a closer fit on the evaluated dataset.

### 12.5 Evaluation Results

The model produced the following evaluation results:

| Metric | Result |
|---|---:|
| MAE | 9.85 |
| MSE | 261.62 |
| RMSE | 16.17 |
| R² Score | 0.99965 |

The results indicate that the model's predictions are very close to the actual Sales values in the test dataset.

## 13. Actual vs Predicted Sales Visualization

An actual-versus-predicted scatter plot is created to visually compare the model's predictions with the actual Sales values.

A reference line represents perfect predictions.

Points closer to this line indicate smaller differences between actual and predicted values.

## 14. Predicting Sales for New Transactions

After training and evaluating the model, new transaction records are provided as input.

The trained model generates predicted Sales values for these new transactions.

This demonstrates how a trained regression model can be used to generate predictions for previously unseen input records.

## 15. Project Conclusion

This project demonstrates an end-to-end beginner-level data analysis and machine learning workflow using Python.

It includes data loading, data cleaning, feature engineering, exploratory data analysis, data visualization, regression model training and model evaluation.

The EDA helped identify important sales patterns across categories, countries, products, customers and sales channels.

A Random Forest Regressor was also trained to estimate Sales values using selected transaction features.

Overall, this project provided practical experience in working with real-world-style sales data and applying Python libraries for data analysis and machine learning.

## 16. Important Model Limitation

The Sales target in this dataset is calculated using the formula:

Sales = Quantity × UnitPrice × (1 − Discount)

The same three variables are used as input features for the regression model.

Therefore, the model is learning to approximate a value that is directly calculated from its input features. This creates target leakage and explains why the evaluation score is exceptionally high.

The model demonstrates the regression workflow, but it should not be interpreted as an independent future sales forecasting model.

A future forecasting project would require a different target definition and appropriate historical features, such as previous sales, dates and other information available before the prediction is made.

## 17. Tools and Technologies Used

- Python
- Google Colab
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Random Forest Regression
