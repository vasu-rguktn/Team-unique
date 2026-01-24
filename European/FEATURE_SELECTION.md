# Feature Selection Process for Antimicrobial Resistance Prediction

## Overview
This document explains how features are selected and used for machine learning model training and prediction in the Antimicrobial Resistance (AMR) prediction project.

## Feature Selection Criteria

### 1. **Initial Feature Extraction**
- All numeric columns from Excel files (2014 and 2015 data) are considered
- Columns are read from multiple Excel files across different bacteria types:
  - Acinetobacter
  - E. coli
  - Enterococci
  - K. pneumoniae
  - P. aeruginosa
  - S. aureus
  - S. pneumoniae

### 2. **Metadata Exclusion**
The following columns are **excluded** from features (used only for metadata):
- `Bacteria` - Type of bacteria
- `Year` - Year of data collection
- `Source_File` - Source Excel file name

### 3. **Numeric Conversion**
- Columns that are already numeric are included
- Non-numeric columns are converted to numeric if:
  - At least 50% of values can be converted to numeric
  - Conversion errors are handled gracefully (non-numeric values become NaN)

### 4. **Feature Filtering (Removal)**
Features are **removed** if they meet any of these criteria:
- **All NaN values**: Column has no valid data
- **Constant values**: Column has no variation (all values are the same)
  - This includes columns with only 1 unique value

### 5. **Final Feature Set**
- Only features that pass all criteria are used for:
  - Model training (SVM, XGBoost, Random Forest, Extra Trees)
  - Model testing and evaluation
  - Making predictions on new data

## Feature Processing

### Missing Value Handling
- Missing values (NaN) are filled with the **median** of that feature
- If median is not available, values are filled with 0

### Data Types
- All features are converted to numeric types (int64 or float64)
- String values are converted to numeric where possible

## Target Variable Creation

The target variable (Resistance_Status) is created separately and is **NOT** used as a feature. It is created based on:
- Resistance percentage columns
- Median threshold approach for better class balance
- Ensures at least 2 classes (binary classification: 0 = Susceptible, 1 = Resistant)

## Models Using These Features

All four machine learning models use the **same feature set**:
1. **SVM (Support Vector Machine)** - Uses scaled features
2. **XGBoost** - Uses original features
3. **Random Forest** - Uses original features
4. **Extra Trees Classifier** - Uses original features

## Viewing Features in the Application

In the Streamlit app:
1. Go to **"Data Overview"** page
2. After loading data, you'll see:
   - **Feature Selection Information** - How features were selected
   - **Features Used for Prediction & Testing** - Complete list of features
   - Feature names can be copied for reference

## Example Feature Types

Based on the dataset structure, features typically include:
- Percentage values (resistance percentages)
- Count values (number of isolates)
- Numeric measurements
- Calculated metrics

## Notes

- Feature selection is **automatic** based on the data structure
- The same features are used for all models to ensure fair comparison
- Features are selected before model training
- No manual feature engineering is required - the process is data-driven


