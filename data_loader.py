import pandas as pd
import numpy as np
import os
from pathlib import Path
from typing import List, Tuple, Dict
import warnings
warnings.filterwarnings('ignore')


class AMRDataLoader:
    """Class to load and preprocess antimicrobial resistance data"""
    
    def __init__(self, data_dir: str = "."):
        """
        Initialize the data loader
        
        Args:
            data_dir: Root directory containing the dataset
        """
        self.data_dir = Path(data_dir)
        self.data = None
        self.X = None
        self.y = None
        
    def load_all_data(self) -> pd.DataFrame:
        """
        Load all Excel files from the dataset and combine them
        
        Returns:
            Combined DataFrame with all data
        """
        all_data = []
        
        # Process 2014 data (most structured)
        year_2014 = self.data_dir / "2014"
        if year_2014.exists():
            for bacteria_dir in year_2014.iterdir():
                if bacteria_dir.is_dir():
                    bacteria_name = bacteria_dir.name
                    for excel_file in bacteria_dir.glob("*.xlsx"):
                        try:
                            # Try to read with header
                            df = pd.read_excel(excel_file, engine='openpyxl', header=0)
                            
                            # Clean up column names - handle 'Unnamed' columns
                            new_columns = []
                            for i, col in enumerate(df.columns):
                                col_str = str(col)
                                if col_str.startswith('Unnamed') or col_str == 'nan' or pd.isna(col):
                                    # Try to use the first non-null value in the column as name
                                    first_val = df.iloc[0, i] if len(df) > 0 else None
                                    if pd.notna(first_val) and isinstance(first_val, str):
                                        new_columns.append(str(first_val).strip()[:50])  # Limit length
                                    else:
                                        new_columns.append(f'Feature_{i}')
                                else:
                                    new_columns.append(col_str.strip())
                            
                            df.columns = new_columns
                            
                            # Remove completely empty rows and columns
                            df = df.dropna(how='all').dropna(axis=1, how='all')
                            
                            # Add metadata
                            df['Bacteria'] = bacteria_name
                            df['Year'] = 2014
                            df['Source_File'] = excel_file.name
                            all_data.append(df)
                        except Exception as e:
                            print(f"Error loading {excel_file}: {e}")
                            continue
        
        # Process 2015 data
        year_2015 = self.data_dir / "2015"
        if year_2015.exists():
            for excel_file in year_2015.glob("*.xlsx"):
                try:
                    # Try to read with header
                    df = pd.read_excel(excel_file, engine='openpyxl', header=0)
                    
                    # Clean up column names - handle 'Unnamed' columns
                    new_columns = []
                    for i, col in enumerate(df.columns):
                        col_str = str(col)
                        if col_str.startswith('Unnamed') or col_str == 'nan' or pd.isna(col):
                            # Try to use the first non-null value in the column as name
                            first_val = df.iloc[0, i] if len(df) > 0 else None
                            if pd.notna(first_val) and isinstance(first_val, str):
                                new_columns.append(str(first_val).strip()[:50])  # Limit length
                            else:
                                new_columns.append(f'Feature_{i}')
                        else:
                            new_columns.append(col_str.strip())
                    
                    df.columns = new_columns
                    
                    # Remove completely empty rows and columns
                    df = df.dropna(how='all').dropna(axis=1, how='all')
                    
                    # Extract bacteria name from filename
                    bacteria_name = excel_file.stem.split(',')[0].strip()
                    df['Bacteria'] = bacteria_name
                    df['Year'] = 2015
                    df['Source_File'] = excel_file.name
                    all_data.append(df)
                except Exception as e:
                    print(f"Error loading {excel_file}: {e}")
                    continue
        
        if not all_data:
            raise ValueError("No data files found. Please check the data directory.")
        
        # Combine all dataframes
        combined_df = pd.concat(all_data, ignore_index=True, sort=False)
        return combined_df
    
    def preprocess_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Preprocess the data for machine learning
        
        Args:
            df: Raw DataFrame
            
        Returns:
            Tuple of (features, target)
        """
        # Create a copy to avoid modifying original
        processed_df = df.copy()
        
        # Identify numeric columns (potential features)
        # Remove metadata columns first
        metadata_cols = ['Bacteria', 'Year', 'Source_File']
        
        # Get columns that are already numeric
        existing_numeric = processed_df.select_dtypes(include=[np.number]).columns.tolist()
        feature_cols = [col for col in existing_numeric if col not in metadata_cols]
        
        # Try to convert other columns to numeric (excluding metadata)
        for col in processed_df.columns:
            if col in metadata_cols or col in feature_cols:
                continue
            try:
                # Try to convert to numeric
                numeric_series = pd.to_numeric(processed_df[col], errors='coerce')
                # If at least 50% of values are numeric and we have data, consider it numeric
                if len(processed_df) > 0:
                    numeric_ratio = numeric_series.notna().sum() / len(processed_df)
                    if numeric_ratio > 0.5:
                        processed_df[col] = numeric_series
                        feature_cols.append(col)
            except:
                continue
        
        # Ensure all feature columns are numeric
        for col in feature_cols:
            if col not in metadata_cols:
                processed_df[col] = pd.to_numeric(processed_df[col], errors='coerce')
        
        # Handle missing values - only for columns that have numeric data
        for col in feature_cols:
            if col not in metadata_cols:
                if processed_df[col].dtype in [np.int64, np.float64, 'int64', 'float64']:
                    median_val = processed_df[col].median()
                    if pd.notna(median_val):
                        processed_df[col] = processed_df[col].fillna(median_val)
                    else:
                        processed_df[col] = processed_df[col].fillna(0)
        
        # Create target variable based on resistance patterns
        # Look for columns that might indicate resistance (only numeric columns)
        resistance_keywords = ['resistant', 'resistance', 'percentage', 'isolates']
        target_candidates = [col for col in feature_cols 
                           if any(keyword in col.lower() for keyword in resistance_keywords)]
        chosen_target_col = None
        
        # If we have percentage columns, use them as target
        if target_candidates:
            # Try multiple target columns to find one with good class distribution
            best_target = None
            best_distribution = None
            
            for target_col in target_candidates:
                # Ensure it's numeric
                target_series = pd.to_numeric(processed_df[target_col], errors='coerce')
                # Remove NaN values for threshold calculation
                valid_series = target_series.dropna()
                
                if len(valid_series) > 0:
                    # Use median as threshold for better class balance
                    threshold = valid_series.median()
                    if pd.notna(threshold):
                        temp_target = (target_series > threshold).astype(int)
                        temp_target = temp_target.fillna(0)
                        # Check if we have at least 2 classes
                        unique_classes = temp_target.nunique()
                        if unique_classes >= 2:
                            # Check class distribution (at least 10% in each class)
                            class_counts = temp_target.value_counts()
                            min_class_ratio = class_counts.min() / len(temp_target)
                            if min_class_ratio >= 0.1:
                                best_target = temp_target
                                chosen_target_col = target_col
                                break
            
            # If no good target found, use the first one with median threshold
            if best_target is None and target_candidates:
                target_col = target_candidates[0]
                chosen_target_col = target_col
                target_series = pd.to_numeric(processed_df[target_col], errors='coerce')
                valid_series = target_series.dropna()
                if len(valid_series) > 0:
                    threshold = valid_series.median()
                    processed_df['Resistance_Status'] = (target_series > threshold).astype(int)
                else:
                    # Fallback: use mean of all numeric features
                    processed_df['Resistance_Status'] = 0
                    if len(feature_cols) > 0:
                        feature_mean = processed_df[feature_cols].mean(axis=1)
                        threshold = feature_mean.median()
                        processed_df['Resistance_Status'] = (feature_mean > threshold).astype(int)
            else:
                processed_df['Resistance_Status'] = best_target
        else:
            # Create a binary target based on combined resistance indicators or feature values
            if len(feature_cols) > 0:
                # Use the mean of all features as a proxy
                feature_mean = processed_df[feature_cols].mean(axis=1)
                threshold = feature_mean.median()
                processed_df['Resistance_Status'] = (feature_mean > threshold).astype(int)
            else:
                # Last resort: create a balanced target (alternating)
                processed_df['Resistance_Status'] = (processed_df.index % 2).astype(int)
        
        # Final check: ensure we have at least 2 classes
        unique_classes = processed_df['Resistance_Status'].nunique()
        if unique_classes < 2:
            # Force at least 2 classes by using feature values
            if len(feature_cols) > 0:
                # Use first feature's median as threshold
                first_feature = feature_cols[0]
                feature_values = pd.to_numeric(processed_df[first_feature], errors='coerce')
                threshold = feature_values.median()
                if pd.notna(threshold):
                    processed_df['Resistance_Status'] = (feature_values > threshold).astype(int)
                else:
                    # Split by index
                    mid_point = len(processed_df) // 2
                    processed_df['Resistance_Status'] = (processed_df.index >= mid_point).astype(int)
            else:
                # Split by index
                mid_point = len(processed_df) // 2
                processed_df['Resistance_Status'] = (processed_df.index >= mid_point).astype(int)
        
        # Ensure target is integer type
        processed_df['Resistance_Status'] = processed_df['Resistance_Status'].astype(int)

        # IMPORTANT: avoid target leakage.
        # If we derived the target from a feature column, remove that column from features.
        if chosen_target_col is not None and chosen_target_col in feature_cols:
            feature_cols = [c for c in feature_cols if c != chosen_target_col]
        
        # Prepare features
        X = processed_df[feature_cols].copy()
        
        # Store initial feature count before removal
        initial_features = X.columns.tolist()
        
        # Remove columns with all NaN or constant values
        X = X.loc[:, ~(X.isna().all() | (X.nunique() <= 1))]
        # -------- FEATURE RENAMING (OPTION B) --------
        feature_rename_map = {
            'Feature_1':  'Amoxicillin_Resistance_Percentage',
            'Feature_20': 'Ciprofloxacin_Resistance_Percentage',
            'Feature_22': 'Gentamicin_Resistance_Percentage',
            'Feature_23': 'Ceftriaxone_Resistance_Percentage'
        }

        # Rename only if column exists
        X = X.rename(columns={k: v for k, v in feature_rename_map.items() if k in X.columns})
        
        y = processed_df['Resistance_Status']
        
        valid_idx = y.notna()
        X = X[valid_idx]
        y = y[valid_idx]
        
        # Store feature selection info
        removed_features = [col for col in initial_features if col not in X.columns]
        removal_reason = {}
        for col in removed_features:
            if processed_df[col].isna().all():
                removal_reason[col] = 'All NaN values'
            elif processed_df[col].nunique() <= 1:
                removal_reason[col] = 'Constant values (no variation)'
        
        self.feature_selection_info = {
            'initial_features': initial_features,
            'final_features': X.columns.tolist(),
            'removed_features': removed_features,
            'removal_reason': removal_reason,
            'selection_criteria': {
                'include_numeric': 'All numeric columns from Excel files',
                'exclude_metadata': 'Excluded: Bacteria, Year, Source_File',
                'convert_to_numeric': 'Columns with >50% numeric values converted',
                'remove_constant': 'Removed columns with no variation (constant values)',
                'remove_all_nan': 'Removed columns with all NaN values'
            }
        }

        return X, y
    
    def get_processed_data(self) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Load and preprocess all data
        
        Returns:
            Tuple of (features, target)
        """
        print("Loading data from Excel files...")
        raw_data = self.load_all_data()
        print(f"Loaded {len(raw_data)} rows from dataset")
        
        print("Preprocessing data...")
        X, y = self.preprocess_data(raw_data)
        print(f"Preprocessed data: {X.shape[0]} samples, {X.shape[1]} features")
        print(f"Target distribution: {y.value_counts().to_dict()}")
        
        self.data = raw_data
        self.X = X
        self.y = y
        
        # Print feature selection summary
        if hasattr(self, 'feature_selection_info'):
            print(f"\nFeature Selection Summary:")
            print(f"  Initial features considered: {len(self.feature_selection_info['initial_features'])}")
            print(f"  Final features used: {len(self.feature_selection_info['final_features'])}")
            print(f"  Removed features: {len(self.feature_selection_info['removed_features'])}")
        
        return X, y
    
    def get_feature_info(self) -> dict:
        """
        Get information about feature selection
        
        Returns:
            Dictionary with feature selection information
        """
        if hasattr(self, 'feature_selection_info'):
            return self.feature_selection_info
        else:
            if self.X is not None:
                return {
                    'final_features': self.X.columns.tolist(),
                    'initial_features': self.X.columns.tolist(),
                    'removed_features': [],
                    'removal_reason': {}
                }
            return {}


if __name__ == "__main__":
    # Test the data loader
    loader = AMRDataLoader()
    X, y = loader.get_processed_data()
    print("\nFirst few rows of features:")
    print(X.head())
    print("\nTarget distribution:")
    print(y.value_counts())

