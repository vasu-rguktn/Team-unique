# Antimicrobial Resistance Prediction using Machine Learning

This project implements multiple machine learning models to predict antimicrobial resistance (AMR) patterns using European surveillance data from 2013-2015.

## Models Implemented

1. **SVM (Support Vector Machine)** - RBF kernel with probability estimates
2. **XGBoost** - Gradient boosting framework for classification
3. **Random Forest** - Ensemble of decision trees
4. **Extra Trees Classifier (ETC)** - Extremely Randomized Trees

## Dataset

The dataset contains antimicrobial resistance data for various bacteria:
- Acinetobacter
- E. coli
- Enterococci
- K. pneumoniae
- P. aeruginosa
- S. aureus
- S. pneumoniae

Data includes resistance patterns for different antibiotic classes:
- Aminoglycosides
- Carbapenems
- Cephalosporins
- Fluoroquinolones
- Penicillins
- Vancomycin (for Enterococci)
- Methicillin (for S. aureus)

## Installation

1. Install required packages:
```bash
pip install -r requirements.txt
```

## Usage

### Quick Start - Streamlit Web App (Recommended)

Launch the interactive web application:
```bash
streamlit run app.py
```

This will open a web browser with an interactive dashboard where you can:
- Explore the dataset
- Train ML models
- Compare model performance
- Make predictions

### Command Line Training

Alternatively, run the main training script directly:
```bash
python train_models.py
```

This will:
1. Load and preprocess all Excel files from the dataset
2. Train all four ML models (SVM, XGBoost, Random Forest, Extra Trees)
3. Evaluate and compare model performance
4. Generate visualizations and comparison reports

### Individual Components

#### Data Loading
```python
from data_loader import AMRDataLoader

loader = AMRDataLoader()
X, y = loader.get_processed_data()
```

#### Model Training
```python
from train_models import AMRModelTrainer

trainer = AMRModelTrainer(X, y)
trainer.prepare_data()
trainer.train_all_models()
```

#### Train Individual Models
```python
# Train SVM
svm_model, svm_results = trainer.train_svm(C=1.0, kernel='rbf')

# Train XGBoost
xgb_model, xgb_results = trainer.train_xgboost(n_estimators=100, max_depth=6)

# Train Random Forest
rf_model, rf_results = trainer.train_random_forest(n_estimators=100)

# Train Extra Trees
etc_model, etc_results = trainer.train_extra_trees(n_estimators=100)
```

## Output Files

After running the training script, the following files will be generated:

1. **model_comparison.csv** - Detailed comparison of all models with metrics
2. **model_metrics_comparison.png** - Bar charts comparing accuracy, precision, recall, and F1-score
3. **roc_curves.png** - ROC curves for all models
4. **confusion_matrices.png** - Confusion matrices for all models

## Model Evaluation Metrics

Each model is evaluated using:
- **Accuracy** - Overall correctness
- **Precision** - Positive predictive value
- **Recall** - Sensitivity/True Positive Rate
- **F1-Score** - Harmonic mean of precision and recall
- **ROC-AUC** - Area under the ROC curve
- **Cross-Validation Score** - 5-fold CV accuracy with standard deviation

## Streamlit App Pages

The web application includes 5 main pages:

1. **🏠 Home**: Overview and getting started guide
2. **📊 Data Overview**: 
   - Load and explore the dataset
   - View statistics and distributions
   - Analyze feature information
3. **🤖 Train Models**: 
   - Configure training parameters
   - Select models to train
   - Monitor training progress
4. **📈 Model Comparison**: 
   - View performance metrics table
   - Interactive visualizations (bar charts, ROC curves, confusion matrices)
   - Download comparison results
5. **🔮 Make Predictions**: 
   - Single prediction with feature inputs
   - Batch prediction from CSV file
   - View prediction probabilities

## Project Structure

```
.
├── app.py                 # Streamlit web application
├── data_loader.py         # Data loading and preprocessing module
├── train_models.py        # Main ML training script
├── requirements.txt       # Python dependencies
├── README.md             # This file
├── 2014/                 # 2014 data files
├── 2015/                 # 2015 data files
└── 2013/                 # 2013 data files (if available)
```

## Features

### Web Application (Streamlit)
- **Interactive Dashboard**: User-friendly web interface
- **Data Exploration**: Visualize and analyze the dataset
- **Model Training**: Train models with customizable parameters
- **Performance Comparison**: Interactive charts and metrics
- **Real-time Predictions**: Make predictions on single samples or batch data
- **Visualizations**: ROC curves, confusion matrices, and comparison charts

### Core Features
- **Automatic Data Loading**: Reads all Excel files from the dataset structure
- **Data Preprocessing**: Handles missing values, feature scaling, and target creation
- **Multiple Models**: Implements 4 different ML algorithms
- **Comprehensive Evaluation**: Multiple metrics and visualizations
- **Model Comparison**: Side-by-side comparison of all models
- **Reproducible Results**: Fixed random seeds for consistency

## Customization

### Adjust Model Parameters

You can customize model parameters when training:

```python
# SVM with custom parameters
trainer.train_svm(C=10.0, gamma='auto', kernel='poly')

# XGBoost with custom parameters
trainer.train_xgboost(n_estimators=200, max_depth=8, learning_rate=0.05)

# Random Forest with custom parameters
trainer.train_random_forest(n_estimators=200, max_depth=15, min_samples_split=5)
```

### Change Test/Train Split

```python
trainer.prepare_data(test_size=0.3, random_state=42)
```

## Requirements

- Python 3.8+
- pandas
- numpy
- scikit-learn
- xgboost
- matplotlib
- seaborn
- openpyxl (for reading Excel files)
- streamlit (for web application)

## Notes

- The dataset structure is automatically detected from the folder hierarchy
- Missing values are handled using median imputation
- Features are standardized using StandardScaler for SVM
- Binary classification target is created based on resistance thresholds (>50%)
- All models use stratified train-test split to maintain class distribution

## License

This project is for research and educational purposes.

## Contact

For questions or issues, please refer to the project documentation or create an issue in the repository.

