"""
Analysis modules for intelligent data analysis
Contains statistical, ML, and visualization functions
"""

import pandas as pd
import numpy as np
from typing import Optional, List, Dict, Any
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    mean_squared_error, r2_score, accuracy_score, 
    classification_report, confusion_matrix
)
import warnings
warnings.filterwarnings('ignore')


def statistical_analysis(df: pd.DataFrame) -> Dict[str, Any]:
    """Perform comprehensive statistical analysis on the dataset"""
    
    results = {
        "dataset_info": {
            "shape": df.shape,
            "columns": df.columns.tolist(),
            "dtypes": df.dtypes.astype(str).to_dict()
        },
        "summary_statistics": {},
        "numeric_summary": {},
        "categorical_summary": {}
    }
    
    # Overall dataset statistics
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    
    # Numeric column statistics
    if numeric_cols:
        results["numeric_summary"] = df[numeric_cols].describe().to_dict()
        
        # Additional statistics
        for col in numeric_cols:
            results["summary_statistics"][col] = {
                "mean": float(df[col].mean()),
                "median": float(df[col].median()),
                "std": float(df[col].std()),
                "min": float(df[col].min()),
                "max": float(df[col].max()),
                "skewness": float(df[col].skew()),
                "kurtosis": float(df[col].kurtosis()),
                "missing_values": int(df[col].isna().sum()),
                "missing_percentage": float(df[col].isna().sum() / len(df) * 100)
            }
    
    # Categorical column statistics
    if categorical_cols:
        for col in categorical_cols:
            results["categorical_summary"][col] = {
                "unique_count": int(df[col].nunique()),
                "most_frequent": df[col].mode().iloc[0] if not df[col].mode().empty else None,
                "most_frequent_count": int(df[col].value_counts().iloc[0]) if not df[col].empty else 0,
                "missing_values": int(df[col].isna().sum()),
                "missing_percentage": float(df[col].isna().sum() / len(df) * 100),
                "top_values": df[col].value_counts().head(10).to_dict()
            }
    
    return results


def correlation_analysis(df: pd.DataFrame, method: str = "pearson") -> Dict[str, Any]:
    """Analyze correlation between numeric columns"""
    
    numeric_df = df.select_dtypes(include=[np.number])
    
    if numeric_df.empty:
        return {
            "error": "No numeric columns found in dataset",
            "correlation_matrix": {},
            "strong_correlations": []
        }
    
    correlation_matrix = numeric_df.corr(method=method)
    
    # Find strong correlations (|r| > 0.7)
    strong_correlations = []
    for i, col1 in enumerate(correlation_matrix.columns):
        for j, col2 in enumerate(correlation_matrix.columns):
            if i < j:  # Avoid duplicates and diagonal
                corr_value = correlation_matrix.loc[col1, col2]
                if abs(corr_value) > 0.7:
                    strong_correlations.append({
                        "column1": col1,
                        "column2": col2,
                        "correlation": float(corr_value),
                        "strength": "strong positive" if corr_value > 0.7 else "strong negative"
                    })
    
    return {
        "method": method,
        "correlation_matrix": correlation_matrix.round(4).to_dict(),
        "strong_correlations": strong_correlations,
        "numeric_columns": numeric_df.columns.tolist()
    }


def data_quality_report(df: pd.DataFrame) -> Dict[str, Any]:
    """Generate comprehensive data quality report"""
    
    report = {
        "overall_quality": {},
        "column_quality": {},
        "data_types": {},
        "issues": []
    }
    
    total_cells = df.shape[0] * df.shape[1]
    missing_cells = df.isna().sum().sum()
    
    report["overall_quality"] = {
        "total_rows": int(df.shape[0]),
        "total_columns": int(df.shape[1]),
        "total_cells": int(total_cells),
        "missing_cells": int(missing_cells),
        "completeness_percentage": float((1 - missing_cells / total_cells) * 100) if total_cells > 0 else 100,
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_percentage": float(df.duplicated().sum() / len(df) * 100) if len(df) > 0 else 0
    }
    
    # Column-level quality
    for col in df.columns:
        col_data = df[col]
        missing = col_data.isna().sum()
        duplicates = col_data.duplicated().sum()
        
        issues = []
        if missing > 0:
            issues.append(f"{missing} missing values ({missing/len(df)*100:.2f}%)")
        if duplicates > 0:
            issues.append(f"{duplicates} duplicate values")
        
        report["column_quality"][col] = {
            "dtype": str(col_data.dtype),
            "missing_count": int(missing),
            "missing_percentage": float(missing / len(df) * 100) if len(df) > 0 else 0,
            "unique_count": int(col_data.nunique()),
            "duplicate_count": int(duplicates),
            "issues": issues
        }
        
        if issues:
            report["issues"].extend([f"{col}: {issue}" for issue in issues])
    
    # Detect potential outliers in numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
        if len(outliers) > 0:
            report["column_quality"][col]["outliers"] = int(len(outliers))
            report["issues"].append(f"{col}: {len(outliers)} potential outliers detected")
    
    return report


def predictive_analysis(df: pd.DataFrame, target_column: Optional[str] = None,
                       features: Optional[List[str]] = None, 
                       method: Optional[str] = "auto") -> Dict[str, Any]:
    """Perform predictive analysis using machine learning"""
    
    # Auto-detect target if not provided
    if target_column is None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_cols:
            target_column = numeric_cols[-1]  # Use last numeric column
        else:
            return {"error": "No numeric columns found for prediction"}
    
    if target_column not in df.columns:
        return {"error": f"Target column '{target_column}' not found"}
    
    # Prepare features
    if features is None:
        features = [col for col in df.columns if col != target_column]
    
    # Filter to only numeric features for now
    numeric_features = [f for f in features if f in df.select_dtypes(include=[np.number]).columns]
    
    if len(numeric_features) == 0:
        return {"error": "No numeric features available for prediction"}
    
    # Prepare data
    X = df[numeric_features].fillna(df[numeric_features].mean())
    y = df[target_column]
    
    # Remove rows with missing target
    mask = ~y.isna()
    X = X[mask]
    y = y[mask]
    
    if len(X) == 0:
        return {"error": "No valid data for prediction after removing missing values"}
    
    # Determine if regression or classification
    is_classification = df[target_column].dtype == 'object' or df[target_column].nunique() < 10
    
    # Encode target if classification
    le = None
    if is_classification and y.dtype == 'object':
        le = LabelEncoder()
        y = le.fit_transform(y.astype(str))
    
    # Split data
    if len(X) < 10:
        X_train, X_test, y_train, y_test = X, X, y, y
    else:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    results = {
        "target_column": target_column,
        "features": numeric_features,
        "task_type": "classification" if is_classification else "regression",
        "model_type": method,
        "model_performance": {}
    }
    
    try:
        if is_classification:
            if method == "auto" or method == "random_forest":
                model = RandomForestClassifier(n_estimators=100, random_state=42)
            else:
                model = LogisticRegression(random_state=42, max_iter=1000)
            
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            accuracy = accuracy_score(y_test, y_pred)
            
            results["model_performance"] = {
                "accuracy": float(accuracy),
                "classification_report": classification_report(y_test, y_pred, output_dict=True) if hasattr(classification_report, '__call__') else "N/A"
            }
            
            # Feature importance
            if hasattr(model, 'feature_importances_'):
                results["feature_importance"] = dict(zip(numeric_features, model.feature_importances_.tolist()))
            
        else:
            if method == "auto" or method == "random_forest":
                model = RandomForestRegressor(n_estimators=100, random_state=42)
            else:
                model = LinearRegression()
            
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            mse = mean_squared_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            
            results["model_performance"] = {
                "mean_squared_error": float(mse),
                "r2_score": float(r2),
                "rmse": float(np.sqrt(mse))
            }
            
            # Feature importance
            if hasattr(model, 'feature_importances_'):
                results["feature_importance"] = dict(zip(numeric_features, model.feature_importances_.tolist()))
        
        results["model_type"] = type(model).__name__
        results["training_samples"] = int(len(X_train))
        results["test_samples"] = int(len(X_test))
        
    except Exception as e:
        results["error"] = f"Error during model training: {str(e)}"
    
    return results


def generate_visualization(df: pd.DataFrame, chart_type: str,
                          x_column: Optional[str] = None,
                          y_column: Optional[str] = None,
                          group_by: Optional[str] = None) -> Dict[str, Any]:
    """Generate visualization data/config"""
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    
    results = {
        "chart_type": chart_type,
        "available_columns": {
            "numeric": numeric_cols,
            "categorical": categorical_cols
        },
        "data": {}
    }
    
    try:
        if chart_type == "histogram":
            if x_column is None and numeric_cols:
                x_column = numeric_cols[0]
            if x_column:
                data = df[x_column].dropna()
                results["data"] = {
                    "x": data.tolist(),
                    "bins": 30,
                    "x_label": x_column
                }
        
        elif chart_type == "scatter":
            if x_column is None and numeric_cols:
                x_column = numeric_cols[0]
            if y_column is None and len(numeric_cols) > 1:
                y_column = numeric_cols[1]
            
            if x_column and y_column:
                df_clean = df[[x_column, y_column]].dropna()
                results["data"] = {
                    "x": df_clean[x_column].tolist(),
                    "y": df_clean[y_column].tolist(),
                    "x_label": x_column,
                    "y_label": y_column
                }
        
        elif chart_type == "bar":
            if x_column is None and categorical_cols:
                x_column = categorical_cols[0]
            if y_column is None and numeric_cols:
                y_column = numeric_cols[0]
            
            if x_column:
                if y_column:
                    # Grouped bar chart
                    grouped = df.groupby(x_column)[y_column].mean().reset_index()
                    results["data"] = {
                        "x": grouped[x_column].tolist(),
                        "y": grouped[y_column].tolist(),
                        "x_label": x_column,
                        "y_label": y_column
                    }
                else:
                    # Value counts
                    counts = df[x_column].value_counts().head(20)
                    results["data"] = {
                        "x": counts.index.tolist(),
                        "y": counts.values.tolist(),
                        "x_label": x_column,
                        "y_label": "count"
                    }
        
        elif chart_type == "line":
            if x_column is None and numeric_cols:
                x_column = numeric_cols[0]
            if y_column is None and len(numeric_cols) > 1:
                y_column = numeric_cols[1]
            
            if x_column and y_column:
                df_clean = df[[x_column, y_column]].sort_values(x_column).dropna()
                results["data"] = {
                    "x": df_clean[x_column].tolist(),
                    "y": df_clean[y_column].tolist(),
                    "x_label": x_column,
                    "y_label": y_column
                }
        
        elif chart_type == "box":
            if y_column is None and numeric_cols:
                y_column = numeric_cols[0]
            
            if y_column:
                data = df[y_column].dropna()
                results["data"] = {
                    "y": data.tolist(),
                    "y_label": y_column,
                    "stats": {
                        "q1": float(data.quantile(0.25)),
                        "median": float(data.median()),
                        "q3": float(data.quantile(0.75)),
                        "min": float(data.min()),
                        "max": float(data.max())
                    }
                }
        
        elif chart_type == "correlation_heatmap":
            if numeric_cols:
                corr_matrix = df[numeric_cols].corr()
                results["data"] = {
                    "matrix": corr_matrix.round(4).to_dict(),
                    "columns": numeric_cols
                }
        
        else:
            results["error"] = f"Unsupported chart type: {chart_type}. Supported types: histogram, scatter, bar, line, box, correlation_heatmap"
    
    except Exception as e:
        results["error"] = f"Error generating visualization: {str(e)}"
    
    return results
