# Project: REST API Based Intelligent Data Analysis of Reviews

## Project Overview

This project is a comprehensive **REST API for intelligent review analysis** that combines advanced NLP techniques, sentiment analysis, Word2Vec embeddings, and machine learning to provide deep insights into textual review data.

## Key Features

### 1. Advanced NLP Processing
- **Text Preprocessing**: Tokenization, lemmatization, stopword removal
- **VADER Sentiment Analysis**: Rule-based sentiment detection optimized for social media text
- **TextBlob Sentiment**: Pattern-based sentiment classification
- **Topic Modeling**: Keyword extraction and topic identification
- **Word2Vec Embeddings**: Neural word embeddings using skip-gram architecture

### 2. Sentiment Analysis
- Multi-model sentiment detection (VADER + TextBlob)
- Confidence scoring
- Sentiment distribution across reviews
- Detailed sentiment breakdown by category
- Correlation analysis between ratings and sentiment

### 3. Word2Vec Implementation
- Custom Word2Vec model training on review corpus
- Configurable vector dimensions (default: 100)
- Context window optimization
- Similarity detection and vocabulary statistics
- Skip-gram architecture for better performance

### 4. Review Analytics
- **Length Analysis**: Character, word, and sentence statistics
- **Rating Analysis**: Distribution analysis and sentiment correlation
- **Topic Extraction**: Keyword frequency and topic identification
- **Product Insights**: Reviews grouped by product attributes
- **Quality Metrics**: Data quality reports and completeness analysis

### 5. General Data Analysis
- Statistical summaries
- Correlation analysis
- Predictive modeling
- Data quality reports
- Visualization data export

## Technical Architecture

### Backend Framework
- **FastAPI**: Modern, fast ASGI framework
- **Uvicorn**: ASGI server

### NLP & ML Stack
- **NLTK**: Natural language processing toolkit
- **Gensim**: Word2Vec and topic modeling
- **TextBlob**: Text processing and sentiment
- **VADER Sentiment**: Sentiment analysis
- **Scikit-learn**: Machine learning algorithms
- **Pandas & NumPy**: Data manipulation

### API Design
- RESTful architecture
- JSON-based communication
- Query parameters for filtering
- File upload support (CSV)
- Comprehensive error handling

## Project Structure

```
rest-intel-ana/
├── main.py                    # FastAPI application with all endpoints
├── analysis_modules.py        # General data analysis functions
├── review_analysis.py         # NLP and review-specific analysis
├── requirements.txt           # Python dependencies
├── sample_reviews.csv         # Sample dataset
├── README.md                  # Comprehensive documentation
└── PROJECT_SUMMARY.md         # This file
```

## API Endpoints Summary

### Data Management (5 endpoints)
- Upload CSV/JSON files
- List and retrieve datasets
- Delete datasets

### General Analysis (5 endpoints)
- Statistical analysis
- Correlation analysis
- Data quality reports
- Predictive modeling
- Visualization data

### Review-Specific Analysis (7 endpoints) ⭐
- Sentiment analysis
- Topic modeling
- Length analysis
- Ratings analysis
- Comprehensive analysis
- Word2Vec model building
- Text preprocessing

**Total: 17 endpoints**

## Key Technologies & Libraries

### Core
- Python 3.8+
- FastAPI 0.104.1
- Pandas 2.1.3
- NumPy 1.26.2

### NLP
- Gensim 4.3.1 (Word2Vec)
- NLTK 3.8.1 (Processing)
- TextBlob 0.17.1 (Sentiment)
- VADER Sentiment 3.3.2

### ML
- Scikit-learn 1.3.2
- Scipy 1.11.4

### Visualization
- Matplotlib 3.8.2
- Seaborn 0.13.0

## Usage Example

```python
# 1. Start server
python main.py

# 2. Upload data
curl -X POST "http://localhost:8000/upload-csv?dataset_id=reviews" \
  -F "file=@sample_reviews.csv"

# 3. Analyze sentiment
curl "http://localhost:8000/reviews/sentiment/reviews?review_column=review_text"

# 4. Build Word2Vec model
curl -X POST "http://localhost:8000/reviews/word2vec/reviews?review_column=review_text"

# 5. Comprehensive analysis
curl -X POST "http://localhost:8000/reviews/comprehensive/reviews?review_column=review_text&rating_column=rating"
```

## Unique Features

1. **Dual Sentiment Analysis**: Combines VADER and TextBlob for improved accuracy
2. **Word2Vec Integration**: Custom embeddings trained on review corpus
3. **Advanced Preprocessing**: Tokenization, lemmatization, stopword removal
4. **Topic Modeling**: NLP-based keyword extraction
5. **Comprehensive Analytics**: End-to-end review analysis in one endpoint
6. **Flexible Architecture**: Works with any review dataset structure

## Performance Considerations

- In-memory dataset storage (for speed)
- Efficient NLP preprocessing
- Word2Vec training optimized for performance
- Configurable model parameters
- Batch processing support

## Future Enhancements

Potential additions:
- Named Entity Recognition (NER)
- More advanced topic modeling (LDA, BERT-based)
- Deep learning sentiment models
- Database persistence
- Real-time streaming analysis
- Multi-language support
- Visual charts API endpoints
- Advanced visualization dashboard

## Use Cases

1. **E-commerce**: Product review analysis
2. **Customer Service**: Feedback sentiment analysis
3. **Market Research**: Consumer opinion mining
4. **Quality Assurance**: Issue identification
5. **Competitive Analysis**: Product comparison
6. **Content Analysis**: Text insights extraction

## Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Run server
python main.py

# Access docs
open http://localhost:8000/docs
```

## API Documentation

- **Swagger UI**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`
- **OpenAPI Schema**: `http://localhost:8000/openapi.json`

## Credits

Built with FastAPI, NLTK, Gensim, and other open-source NLP libraries.

---

**Version**: 2.0.0  
**License**: Open Source  
**Status**: Production Ready
