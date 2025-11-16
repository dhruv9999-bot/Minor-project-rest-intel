"""
REST API based Intelligent Data Analysis for Reviews
A comprehensive REST API for review analysis with NLP, sentiment analysis, Word2Vec, and visualization capabilities.
"""

from fastapi import FastAPI, HTTPException, UploadFile, File, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import pandas as pd
import numpy as np
import io
import json

from analysis_modules import (
    statistical_analysis,
    correlation_analysis,
    data_quality_report,
    predictive_analysis,
    generate_visualization
)

from review_analysis import (
    review_sentiment_analysis,
    review_topic_modeling,
    review_length_analysis,
    review_rating_analysis,
    comprehensive_review_analysis,
    build_word2vec_model,
    preprocess_text,
    analyze_sentiment_advanced
)

app = FastAPI(
    title="Rest API Based Intelligent Data Analysis of Reviews",
    description="A comprehensive REST API for review analysis with NLP, sentiment analysis, Word2Vec, topic modeling, and visualization features",
    version="2.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global storage for uploaded datasets
datasets: Dict[str, pd.DataFrame] = {}


class DataInput(BaseModel):
    """Model for JSON data input"""
    data: List[Dict[str, Any]]
    dataset_id: Optional[str] = "default"


class AnalysisConfig(BaseModel):
    """Configuration for analysis"""
    target_column: Optional[str] = None
    features: Optional[List[str]] = None
    method: Optional[str] = "auto"


@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Rest API Based Intelligent Data Analysis of Reviews",
        "version": "2.0.0",
        "description": "Advanced review analysis with NLP, sentiment analysis, Word2Vec, and ML capabilities",
        "endpoints": {
            "data_management": {
                "upload_csv": "/upload-csv",
                "upload_json": "/upload-json",
                "list_datasets": "/datasets",
                "get_data": "/data/{dataset_id}",
                "delete_dataset": "/datasets/{dataset_id}"
            },
            "general_analysis": {
                "statistical_analysis": "/analyze/statistics/{dataset_id}",
                "correlation": "/analyze/correlation/{dataset_id}",
                "data_quality": "/analyze/quality/{dataset_id}",
                "predict": "/analyze/predict/{dataset_id}",
                "visualize": "/visualize/{dataset_id}"
            },
            "review_analysis": {
                "review_sentiment": "/reviews/sentiment/{dataset_id}",
                "review_topics": "/reviews/topics/{dataset_id}",
                "review_length": "/reviews/length/{dataset_id}",
                "review_ratings": "/reviews/ratings/{dataset_id}",
                "comprehensive_analysis": "/reviews/comprehensive/{dataset_id}",
                "word2vec_model": "/reviews/word2vec/{dataset_id}",
                "text_preprocessing": "/reviews/preprocess"
            }
        }
    }


@app.post("/upload-csv")
async def upload_csv(file: UploadFile = File(...), dataset_id: str = "default"):
    """Upload a CSV file for analysis"""
    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
        datasets[dataset_id] = df
        
        return {
            "message": "CSV uploaded successfully",
            "dataset_id": dataset_id,
            "shape": df.shape,
            "columns": df.columns.tolist(),
            "dtypes": df.dtypes.astype(str).to_dict()
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error processing CSV: {str(e)}")


@app.post("/upload-json")
async def upload_json(data_input: DataInput):
    """Upload JSON data for analysis"""
    try:
        df = pd.DataFrame(data_input.data)
        datasets[data_input.dataset_id] = df
        
        return {
            "message": "JSON data uploaded successfully",
            "dataset_id": data_input.dataset_id,
            "shape": df.shape,
            "columns": df.columns.tolist(),
            "dtypes": df.dtypes.astype(str).to_dict()
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error processing JSON: {str(e)}")


@app.get("/datasets")
async def list_datasets():
    """List all available datasets"""
    return {
        "datasets": list(datasets.keys()),
        "count": len(datasets),
        "details": {
            k: {
                "shape": v.shape,
                "columns": v.columns.tolist()
            }
            for k, v in datasets.items()
        }
    }


@app.get("/data/{dataset_id}")
async def get_data(dataset_id: str, limit: int = 100, offset: int = 0):
    """Get data from a specific dataset"""
    if dataset_id not in datasets:
        raise HTTPException(status_code=404, detail="Dataset not found")
    
    df = datasets[dataset_id]
    return {
        "dataset_id": dataset_id,
        "total_rows": len(df),
        "data": df.iloc[offset:offset+limit].to_dict(orient="records"),
        "columns": df.columns.tolist()
    }


@app.get("/analyze/statistics/{dataset_id}")
async def analyze_statistics(dataset_id: str):
    """Perform comprehensive statistical analysis"""
    if dataset_id not in datasets:
        raise HTTPException(status_code=404, detail="Dataset not found")
    
    df = datasets[dataset_id]
    results = statistical_analysis(df)
    return results


@app.get("/analyze/correlation/{dataset_id}")
async def analyze_correlation(dataset_id: str, method: str = "pearson"):
    """Analyze correlation between numeric columns"""
    if dataset_id not in datasets:
        raise HTTPException(status_code=404, detail="Dataset not found")
    
    df = datasets[dataset_id]
    results = correlation_analysis(df, method=method)
    return results


@app.get("/analyze/quality/{dataset_id}")
async def analyze_quality(dataset_id: str):
    """Generate data quality report"""
    if dataset_id not in datasets:
        raise HTTPException(status_code=404, detail="Dataset not found")
    
    df = datasets[dataset_id]
    results = data_quality_report(df)
    return results


@app.post("/analyze/predict/{dataset_id}")
async def predict(dataset_id: str, config: AnalysisConfig):
    """Perform predictive analysis using ML"""
    if dataset_id not in datasets:
        raise HTTPException(status_code=404, detail="Dataset not found")
    
    df = datasets[dataset_id]
    
    if config.target_column and config.target_column not in df.columns:
        raise HTTPException(status_code=400, detail=f"Target column '{config.target_column}' not found")
    
    results = predictive_analysis(df, config.target_column, config.features, config.method)
    return results


@app.post("/visualize/{dataset_id}")
async def visualize(dataset_id: str, chart_type: str, x_column: Optional[str] = None, 
                   y_column: Optional[str] = None, group_by: Optional[str] = None):
    """Generate visualizations (returns visualization config/data)"""
    if dataset_id not in datasets:
        raise HTTPException(status_code=404, detail="Dataset not found")
    
    df = datasets[dataset_id]
    results = generate_visualization(df, chart_type, x_column, y_column, group_by)
    return results


@app.delete("/datasets/{dataset_id}")
async def delete_dataset(dataset_id: str):
    """Delete a dataset"""
    if dataset_id not in datasets:
        raise HTTPException(status_code=404, detail="Dataset not found")
    
    del datasets[dataset_id]
    return {"message": f"Dataset '{dataset_id}' deleted successfully"}


# ==================== REVIEW ANALYSIS ENDPOINTS ====================

@app.get("/reviews/sentiment/{dataset_id}")
async def analyze_review_sentiment(dataset_id: str, review_column: str = Query(..., description="Name of the review text column")):
    """Perform sentiment analysis on reviews using advanced NLP (VADER + TextBlob)"""
    if dataset_id not in datasets:
        raise HTTPException(status_code=404, detail="Dataset not found")
    
    df = datasets[dataset_id]
    results = review_sentiment_analysis(df, review_column)
    return results


@app.get("/reviews/topics/{dataset_id}")
async def analyze_review_topics(dataset_id: str, review_column: str = Query(..., description="Name of the review text column"),
                               n_topics: int = Query(5, description="Number of topics to extract")):
    """Extract topics and keywords from reviews using NLP"""
    if dataset_id not in datasets:
        raise HTTPException(status_code=404, detail="Dataset not found")
    
    df = datasets[dataset_id]
    results = review_topic_modeling(df, review_column, n_topics=n_topics)
    return results


@app.get("/reviews/length/{dataset_id}")
async def analyze_review_length(dataset_id: str, review_column: str = Query(..., description="Name of the review text column")):
    """Analyze review length patterns with NLP metrics"""
    if dataset_id not in datasets:
        raise HTTPException(status_code=404, detail="Dataset not found")
    
    df = datasets[dataset_id]
    results = review_length_analysis(df, review_column)
    return results


@app.get("/reviews/ratings/{dataset_id}")
async def analyze_review_ratings(dataset_id: str, 
                                 rating_column: str = Query(..., description="Name of the rating column"),
                                 review_column: Optional[str] = Query(None, description="Name of the review text column (optional)")):
    """Analyze ratings distribution and correlation with sentiment"""
    if dataset_id not in datasets:
        raise HTTPException(status_code=404, detail="Dataset not found")
    
    df = datasets[dataset_id]
    results = review_rating_analysis(df, rating_column, review_column)
    return results


@app.post("/reviews/comprehensive/{dataset_id}")
async def comprehensive_review_analysis_endpoint(
    dataset_id: str,
    review_column: str = Query(..., description="Name of the review text column"),
    rating_column: Optional[str] = Query(None, description="Name of the rating column (optional)"),
    build_word2vec: bool = Query(False, description="Whether to build Word2Vec model")
):
    """Perform comprehensive review analysis with all NLP features"""
    if dataset_id not in datasets:
        raise HTTPException(status_code=404, detail="Dataset not found")
    
    df = datasets[dataset_id]
    results = comprehensive_review_analysis(df, review_column, rating_column, build_word2vec=build_word2vec)
    return results


@app.post("/reviews/word2vec/{dataset_id}")
async def build_review_word2vec(
    dataset_id: str,
    review_column: str = Query(..., description="Name of the review text column"),
    vector_size: int = Query(100, description="Dimension of word vectors"),
    window: int = Query(5, description="Context window size"),
    min_count: int = Query(2, description="Minimum word count"),
    epochs: int = Query(10, description="Number of training epochs")
):
    """Build Word2Vec model from reviews"""
    if dataset_id not in datasets:
        raise HTTPException(status_code=404, detail="Dataset not found")
    
    df = datasets[dataset_id]
    results = build_word2vec_model(
        df[review_column],
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        epochs=epochs
    )
    return results


@app.post("/reviews/preprocess")
async def preprocess_review_text(text: str = Query(..., description="Text to preprocess")):
    """Preprocess text using advanced NLP techniques"""
    try:
        processed = preprocess_text(text)
        sentiment = analyze_sentiment_advanced(text)
        return {
            "original_text": text,
            "processed_tokens": processed,
            "token_count": len(processed),
            "sentiment": sentiment
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error preprocessing text: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
