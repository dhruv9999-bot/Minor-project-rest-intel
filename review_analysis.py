"""
Review-specific analysis modules with advanced NLP
Includes sentiment analysis, Word2Vec, topic modeling, and review insights
"""

import pandas as pd
import numpy as np
import re
from typing import Optional, List, Dict, Any
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# Advanced NLP imports
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from gensim.models import Word2Vec
from gensim.models.phrases import Phrases, Phraser
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Download NLTK data (if not already downloaded)
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)
except:
    pass  # Already downloaded

# Initialize NLP components
lemmatizer = WordNetLemmatizer()
sentiment_analyzer = SentimentIntensityAnalyzer()

# Get stop words
STOPWORDS = set(stopwords.words('english'))


def preprocess_text(text: str, remove_stopwords: bool = True) -> List[str]:
    """Advanced text preprocessing with tokenization and lemmatization"""
    if pd.isna(text) or not isinstance(text, str):
        return []
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www.\S+', '', text)
    
    # Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Tokenize
    tokens = word_tokenize(text)
    
    # Remove punctuation and short words
    tokens = [token for token in tokens if token.isalpha() and len(token) > 2]
    
    # Remove stop words if requested
    if remove_stopwords:
        tokens = [token for token in tokens if token not in STOPWORDS]
    
    # Lemmatization
    tokens = [lemmatizer.lemmatize(token) for token in tokens]
    
    return tokens


def clean_text(text: str) -> str:
    """Clean and normalize text"""
    if pd.isna(text) or not isinstance(text, str):
        return ""
    # Convert to lowercase
    text = text.lower()
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    # Remove special characters but keep basic punctuation
    text = re.sub(r'[^a-z0-9\s.,!?]', '', text)
    return text.strip()


def analyze_sentiment_advanced(text: str) -> Dict[str, Any]:
    """
    Advanced sentiment analysis using VADER and TextBlob
    """
    text = clean_text(text)
    
    if not text:
        return {
            "sentiment": "neutral",
            "compound_score": 0.0,
            "vader_scores": {"neg": 0.0, "neu": 0.0, "pos": 0.0, "compound": 0.0},
            "textblob_polarity": 0.0,
            "textblob_subjectivity": 0.0,
            "confidence": 0.0
        }
    
    # VADER sentiment analysis
    vader_scores = sentiment_analyzer.polarity_scores(text)
    
    # TextBlob sentiment analysis
    blob = TextBlob(text)
    textblob_polarity = blob.sentiment.polarity
    textblob_subjectivity = blob.sentiment.subjectivity
    
    # Determine overall sentiment
    compound_score = vader_scores['compound']
    if compound_score >= 0.05:
        sentiment = "positive"
    elif compound_score <= -0.05:
        sentiment = "negative"
    else:
        sentiment = "neutral"
    
    # Calculate confidence
    confidence = abs(compound_score)
    
    return {
        "sentiment": sentiment,
        "compound_score": float(compound_score),
        "vader_scores": {k: float(v) for k, v in vader_scores.items()},
        "textblob_polarity": float(textblob_polarity),
        "textblob_subjectivity": float(textblob_subjectivity),
        "confidence": float(confidence)
    }


def build_word2vec_model(reviews: pd.Series, vector_size: int = 100, 
                         window: int = 5, min_count: int = 2, 
                         workers: int = 4, epochs: int = 10) -> Dict[str, Any]:
    """
    Build Word2Vec model from reviews
    """
    # Preprocess all reviews
    processed_reviews = []
    for review in reviews.fillna(''):
        tokens = preprocess_text(review)
        if len(tokens) > 0:
            processed_reviews.append(tokens)
    
    if len(processed_reviews) < 2:
        return {"error": "Not enough valid reviews to build Word2Vec model"}
    
    # Build Word2Vec model
    model = Word2Vec(
        sentences=processed_reviews,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        workers=workers,
        sg=1,  # Skip-gram
        epochs=epochs
    )
    
    # Get vocabulary statistics
    vocab_size = len(model.wv)
    
    # Get most similar words examples
    example_words = []
    if len(model.wv.key_to_index) > 0:
        # Pick a random word to show similar words
        sample_word = list(model.wv.key_to_index.keys())[min(0, len(model.wv.key_to_index)-1)]
        if sample_word in model.wv:
            similar = model.wv.most_similar(sample_word, topn=10)
            example_words = [{"word": word, "similarity": float(sim)} for word, sim in similar]
    
    return {
        "model_type": "Word2Vec (Skip-gram)",
        "vocabulary_size": vocab_size,
        "vector_dimensions": vector_size,
        "total_reviews": len(processed_reviews),
        "average_review_length": float(np.mean([len(r) for r in processed_reviews])),
        "example_similar_words": example_words,
        "model_trained": True
    }


def get_word_similarity(model_dict: Dict[str, Any], word: str, top_n: int = 10) -> Dict[str, Any]:
    """
    Get similar words using trained Word2Vec model
    Note: In production, you'd store the actual model
    """
    # This is a placeholder - in production, you'd pass the actual model
    # For now, return instructions
    return {
        "instruction": "To use this feature, store the trained Word2Vec model and query it",
        "word": word,
        "top_n": top_n
    }


def review_sentiment_analysis(df: pd.DataFrame, review_column: str, method: str = "advanced") -> Dict[str, Any]:
    """Perform sentiment analysis on reviews using advanced NLP"""
    
    if review_column not in df.columns:
        return {"error": f"Review column '{review_column}' not found"}
    
    reviews = df[review_column].fillna('')
    
    if method == "advanced":
        sentiments = reviews.apply(analyze_sentiment_advanced)
    else:
        # Fallback to simple method
        sentiments = reviews.apply(lambda x: analyze_sentiment_advanced(str(x)))
    
    # Extract sentiment labels and scores
    sentiment_labels = sentiments.apply(lambda x: x['sentiment'])
    compound_scores = sentiments.apply(lambda x: x.get('compound_score', 0))
    confidence_scores = sentiments.apply(lambda x: x.get('confidence', 0))
    
    # Statistics
    sentiment_counts = sentiment_labels.value_counts().to_dict()
    avg_confidence = confidence_scores.mean()
    
    # Detailed breakdown
    positive_reviews = sentiment_labels == 'positive'
    negative_reviews = sentiment_labels == 'negative'
    neutral_reviews = sentiment_labels == 'neutral'
    
    results = {
        "method": "Advanced NLP (VADER + TextBlob)" if method == "advanced" else "Advanced",
        "overall_sentiment": {
            "distribution": sentiment_counts,
            "total_reviews": len(reviews),
            "average_confidence": float(avg_confidence),
            "average_compound_score": float(compound_scores.mean())
        },
        "by_sentiment": {
            "positive": {
                "count": int(positive_reviews.sum()),
                "percentage": float(positive_reviews.sum() / len(reviews) * 100),
                "average_score": float(compound_scores[positive_reviews].mean()) if positive_reviews.sum() > 0 else 0,
                "sample_reviews": reviews[positive_reviews].head(5).tolist() if positive_reviews.sum() > 0 else []
            },
            "negative": {
                "count": int(negative_reviews.sum()),
                "percentage": float(negative_reviews.sum() / len(reviews) * 100),
                "average_score": float(compound_scores[negative_reviews].mean()) if negative_reviews.sum() > 0 else 0,
                "sample_reviews": reviews[negative_reviews].head(5).tolist() if negative_reviews.sum() > 0 else []
            },
            "neutral": {
                "count": int(neutral_reviews.sum()),
                "percentage": float(neutral_reviews.sum() / len(reviews) * 100),
                "average_score": float(compound_scores[neutral_reviews].mean()) if neutral_reviews.sum() > 0 else 0,
                "sample_reviews": reviews[neutral_reviews].head(5).tolist() if neutral_reviews.sum() > 0 else []
            }
        },
        "detailed_sentiments": sentiments.tolist()[:100]  # Limit to first 100
    }
    
    return results


def extract_keywords_advanced(text: str, n: int = 5) -> List[str]:
    """Extract top keywords from text using NLP preprocessing"""
    tokens = preprocess_text(text, remove_stopwords=True)
    if not tokens:
        return []
    
    # Count tokens and return most frequent
    word_counts = Counter(tokens)
    return [word for word, count in word_counts.most_common(n)]


def review_topic_modeling(df: pd.DataFrame, review_column: str, n_topics: int = 5) -> Dict[str, Any]:
    """Simple topic modeling using keyword extraction with NLP"""
    
    if review_column not in df.columns:
        return {"error": f"Review column '{review_column}' not found"}
    
    reviews = df[review_column].fillna('')
    
    # Extract keywords from all reviews
    all_keywords = []
    for review in reviews:
        all_keywords.extend(extract_keywords_advanced(review, n=10))
    
    # Get most common topics/keywords
    keyword_counts = Counter(all_keywords)
    top_keywords = keyword_counts.most_common(20)
    
    # Group reviews by sentiment to see topic distribution
    sentiments = reviews.apply(analyze_sentiment_advanced)
    sentiment_labels = sentiments.apply(lambda x: x['sentiment'])
    
    # Analyze topics in each sentiment group
    positive_keywords = []
    negative_keywords = []
    neutral_keywords = []
    
    for idx, review in reviews.items():
        keywords = extract_keywords_advanced(review, n=5)
        sentiment = sentiment_labels[idx]
        if sentiment == 'positive':
            positive_keywords.extend(keywords)
        elif sentiment == 'negative':
            negative_keywords.extend(keywords)
        else:
            neutral_keywords.extend(keywords)
    
    return {
        "number_of_topics": n_topics,
        "top_keywords": [{"keyword": word, "frequency": count} 
                         for word, count in top_keywords],
        "keywords_by_sentiment": {
            "positive": [{"keyword": word, "frequency": count} 
                        for word, count in Counter(positive_keywords).most_common(10)],
            "negative": [{"keyword": word, "frequency": count} 
                        for word, count in Counter(negative_keywords).most_common(10)],
            "neutral": [{"keyword": word, "frequency": count} 
                       for word, count in Counter(neutral_keywords).most_common(10)]
        }
    }


def review_length_analysis(df: pd.DataFrame, review_column: str) -> Dict[str, Any]:
    """Analyze review length patterns with NLP metrics"""
    
    if review_column not in df.columns:
        return {"error": f"Review column '{review_column}' not found"}
    
    reviews = df[review_column].fillna('')
    
    # Character and word lengths
    char_lengths = reviews.str.len()
    word_lengths = reviews.str.split().str.len()
    
    # Sentence counts
    sentence_counts = reviews.apply(lambda x: len(sent_tokenize(x)) if isinstance(x, str) else 0)
    
    # Average sentence length
    avg_sentence_lengths = word_lengths / sentence_counts.replace(0, 1)
    
    # Categorize by length
    short_reviews = word_lengths <= 10
    medium_reviews = (word_lengths > 10) & (word_lengths <= 50)
    long_reviews = word_lengths > 50
    
    return {
        "character_stats": {
            "mean": float(char_lengths.mean()),
            "median": float(char_lengths.median()),
            "min": int(char_lengths.min()),
            "max": int(char_lengths.max()),
            "std": float(char_lengths.std())
        },
        "word_stats": {
            "mean": float(word_lengths.mean()),
            "median": float(word_lengths.median()),
            "min": int(word_lengths.min()),
            "max": int(word_lengths.max()),
            "std": float(word_lengths.std())
        },
        "sentence_stats": {
            "mean": float(sentence_counts.mean()),
            "median": float(sentence_counts.median()),
            "min": int(sentence_counts.min()),
            "max": int(sentence_counts.max()),
            "avg_sentence_length": float(avg_sentence_lengths.mean())
        },
        "length_categories": {
            "short": {
                "count": int(short_reviews.sum()),
                "percentage": float(short_reviews.sum() / len(reviews) * 100),
                "avg_words": float(word_lengths[short_reviews].mean()) if short_reviews.sum() > 0 else 0
            },
            "medium": {
                "count": int(medium_reviews.sum()),
                "percentage": float(medium_reviews.sum() / len(reviews) * 100),
                "avg_words": float(word_lengths[medium_reviews].mean()) if medium_reviews.sum() > 0 else 0
            },
            "long": {
                "count": int(long_reviews.sum()),
                "percentage": float(long_reviews.sum() / len(reviews) * 100),
                "avg_words": float(word_lengths[long_reviews].mean()) if long_reviews.sum() > 0 else 0
            }
        }
    }


def review_rating_analysis(df: pd.DataFrame, rating_column: str, review_column: str = None) -> Dict[str, Any]:
    """Analyze ratings distribution and correlation with sentiment"""
    
    if rating_column not in df.columns:
        return {"error": f"Rating column '{rating_column}' not found"}
    
    ratings = df[rating_column]
    ratings_clean = ratings.dropna()
    
    results = {
        "rating_stats": {
            "mean": float(ratings_clean.mean()),
            "median": float(ratings_clean.median()),
            "min": float(ratings_clean.min()),
            "max": float(ratings_clean.max()),
            "std": float(ratings_clean.std())
        },
        "distribution": {str(k): int(v) for k, v in ratings_clean.value_counts().sort_index().items()},
        "rating_labels": {}
    }
    
    # Categorize ratings
    if ratings_clean.max() <= 5:
        # Star rating (1-5)
        results["rating_labels"] = {
            "excellent": int((ratings_clean >= 4.5).sum()),
            "good": int(((ratings_clean >= 3.5) & (ratings_clean < 4.5)).sum()),
            "average": int(((ratings_clean >= 2.5) & (ratings_clean < 3.5)).sum()),
            "poor": int(((ratings_clean >= 1.5) & (ratings_clean < 2.5)).sum()),
            "very_poor": int((ratings_clean < 1.5).sum())
        }
    else:
        # Likert scale or other
        results["rating_labels"] = {
            "high": int((ratings_clean >= ratings_clean.quantile(0.8)).sum()),
            "medium": int(((ratings_clean >= ratings_clean.quantile(0.2)) & 
                      (ratings_clean < ratings_clean.quantile(0.8))).sum()),
            "low": int((ratings_clean < ratings_clean.quantile(0.2)).sum())
        }
    
    # Correlation with sentiment if review column provided
    if review_column and review_column in df.columns:
        reviews = df[review_column].fillna('')
        sentiments = reviews.apply(analyze_sentiment_advanced)
        compound_scores = sentiments.apply(lambda x: x.get('compound_score', 0))
        
        # Merge with ratings
        combined = pd.DataFrame({
            'rating': ratings,
            'sentiment_score': compound_scores
        }).dropna()
        
        if len(combined) > 0:
            correlation = combined['rating'].corr(combined['sentiment_score'])
            results["sentiment_rating_correlation"] = float(correlation) if not pd.isna(correlation) else 0
    
    return results


def comprehensive_review_analysis(df: pd.DataFrame, review_column: str, 
                                  rating_column: str = None,
                                  build_word2vec: bool = False) -> Dict[str, Any]:
    """Perform comprehensive analysis on review dataset with NLP"""
    
    results = {
        "dataset_info": {
            "total_reviews": len(df),
            "columns": df.columns.tolist()
        },
        "sentiment_analysis": review_sentiment_analysis(df, review_column),
        "length_analysis": review_length_analysis(df, review_column),
        "topic_modeling": review_topic_modeling(df, review_column)
    }
    
    if rating_column and rating_column in df.columns:
        results["rating_analysis"] = review_rating_analysis(df, rating_column, review_column)
    
    if build_word2vec:
        print("Building Word2Vec model (this may take a moment)...")
        results["word2vec_model"] = build_word2vec_model(df[review_column])
    
    return results