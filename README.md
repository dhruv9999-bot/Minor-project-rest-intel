# REST API Based Intelligent Data Analysis of Reviews

A comprehensive REST API for intelligent review analysis with advanced NLP, sentiment analysis, Word2Vec embeddings, topic modeling, and visualization capabilities.

## 🎯 Features

### Advanced NLP Analysis
- **Sentiment Analysis**: VADER + TextBlob sentiment detection
- **Word2Vec**: Build word embeddings from reviews
- **Topic Modeling**: Extract topics and keywords using NLP
- **Text Preprocessing**: Tokenization, lemmatization, stopword removal
- **Length Analysis**: Character, word, and sentence statistics

### General Data Analysis
- **Statistical Analysis**: Comprehensive statistical summaries
- **Correlation Analysis**: Detect relationships between variables
- **Data Quality Reports**: Missing values, duplicates, outliers
- **Predictive Analysis**: Machine learning predictions
- **Visualization**: Multiple chart types for data exploration

### Review-Specific Insights
- **Rating Analysis**: Distribution and sentiment correlation
- **Comprehensive Reviews**: End-to-end review analysis
- **Product Insights**: Analyze reviews by product, date, etc.
- **Performance Metrics**: Detailed sentiment metrics and trends

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup

1. **Clone or navigate to the project directory:**
```bash
cd rest-intel-ana
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Run the API server:**
```bash
python main.py
```

Or using uvicorn directly:
```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`

## 📚 API Endpoints

### Root
- `GET /` - Get API information and available endpoints

### Data Management
- `POST /upload-csv` - Upload a CSV file
  - Parameters: `file` (CSV file), `dataset_id` (optional, default: "default")
- `POST /upload-json` - Upload JSON data
  - Body: `{"data": [...], "dataset_id": "optional_id"}`
- `GET /datasets` - List all available datasets
- `GET /data/{dataset_id}` - Get data from a dataset (with pagination: `limit`, `offset`)
- `DELETE /datasets/{dataset_id}` - Delete a dataset

### General Analysis
- `GET /analyze/statistics/{dataset_id}` - Perform statistical analysis
- `GET /analyze/correlation/{dataset_id}` - Analyze correlations (optional: `method=pearson|kendall|spearman`)
- `GET /analyze/quality/{dataset_id}` - Generate data quality report
- `POST /analyze/predict/{dataset_id}` - Perform predictive analysis
  - Body: `{"target_column": "column_name", "features": [...], "method": "auto|linear|random_forest"}`
- `POST /visualize/{dataset_id}` - Generate visualization data
  - Parameters: `chart_type`, `x_column`, `y_column`, `group_by`

### Review-Specific Analysis ⭐
- `GET /reviews/sentiment/{dataset_id}?review_column=text` - Sentiment analysis on reviews
- `GET /reviews/topics/{dataset_id}?review_column=text&n_topics=5` - Extract topics and keywords
- `GET /reviews/length/{dataset_id}?review_column=text` - Analyze review length patterns
- `GET /reviews/ratings/{dataset_id}?rating_column=rating&review_column=text` - Analyze ratings
- `POST /reviews/comprehensive/{dataset_id}` - Comprehensive review analysis
  - Parameters: `review_column`, `rating_column` (optional), `build_word2vec` (optional)
- `POST /reviews/word2vec/{dataset_id}` - Build Word2Vec model from reviews
  - Parameters: `review_column`, `vector_size`, `window`, `min_count`, `epochs`
- `POST /reviews/preprocess` - Preprocess text using NLP
  - Parameters: `text`

## 🔧 Usage Examples

### 1. Upload Review Data
```bash
# Upload CSV file
curl -X POST "http://localhost:8000/upload-csv?dataset_id=reviews" \
  -F "file=@sample_reviews.csv"

# Upload JSON data
curl -X POST "http://localhost:8000/upload-json" \
  -H "Content-Type: application/json" \
  -d '{
    "dataset_id": "reviews",
    "data": [
      {"review_text": "This product is amazing!", "rating": 5, "product": "Product A"},
      {"review_text": "Not worth the money.", "rating": 2, "product": "Product A"}
    ]
  }'
```

### 2. Sentiment Analysis
```bash
curl "http://localhost:8000/reviews/sentiment/reviews?review_column=review_text"
```

**Response includes:**
- Overall sentiment distribution (positive/negative/neutral)
- Average confidence scores
- Sample reviews by sentiment
- Detailed sentiment breakdown

### 3. Topic Modeling
```bash
curl "http://localhost:8000/reviews/topics/reviews?review_column=review_text&n_topics=5"
```

**Response includes:**
- Top keywords extracted
- Topics grouped by sentiment
- Keyword frequency analysis

### 4. Word2Vec Analysis
```bash
curl -X POST "http://localhost:8000/reviews/word2vec/reviews?review_column=review_text&vector_size=100&window=5&epochs=10"
```

**Response includes:**
- Model statistics
- Vocabulary size
- Vector dimensions
- Example similar words

### 5. Comprehensive Analysis
```bash
curl -X POST "http://localhost:8000/reviews/comprehensive/reviews?review_column=review_text&rating_column=rating&build_word2vec=true"
```

**Response includes:**
- All review analyses combined
- Sentiment, topics, length, ratings
- Optional Word2Vec model

### 6. Preprocess Text
```bash
curl -X POST "http://localhost:8000/reviews/preprocess?text=This%20is%20an%20amazing%20product!"
```

### 7. Statistical Analysis
```bash
curl "http://localhost:8000/analyze/statistics/reviews"
```

### 8. Ratings Analysis
```bash
curl "http://localhost:8000/reviews/ratings/reviews?rating_column=rating&review_column=review_text"
```

## 📊 Sample Dataset

The project includes `sample_reviews.csv` with sample review data containing:
- Review text
- Ratings (1-5)
- Products
- Dates
- Helpful votes

## 🔍 Advanced Features

### NLP Techniques Used
- **VADER Sentiment**: Rule-based sentiment analysis optimized for social media text
- **TextBlob Sentiment**: Pattern-based sentiment classification
- **Word2Vec**: Neural word embeddings using skip-gram architecture
- **NLTK Processing**: Tokenization, lemmatization, stopword removal
- **Keyword Extraction**: Frequency-based topic identification

### Sentiment Analysis Details
- **Positive Sentiment**: Compound score >= 0.05
- **Negative Sentiment**: Compound score <= -0.05
- **Neutral Sentiment**: -0.05 < score < 0.05
- **Confidence**: Absolute value of compound score

### Word2Vec Configuration
- **Vector Size**: Default 100 dimensions
- **Window**: Default 5 words
- **Min Count**: Default 2 occurrences
- **Architecture**: Skip-gram

## 📖 API Documentation

Once the server is running, access interactive API documentation:
- **Swagger UI**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`

## 🛠️ Technologies Used

### Core Framework
- **FastAPI**: Modern, fast web framework for building APIs
- **Uvicorn**: ASGI server implementation

### Data & ML
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computations
- **Scikit-learn**: Machine learning algorithms

### NLP Libraries
- **NLTK**: Natural Language Toolkit
- **Gensim**: Word2Vec and topic modeling
- **TextBlob**: Text processing and sentiment analysis
- **VADER Sentiment**: Valence Aware Dictionary and sEntiment Reasoner

### Visualization (Data Export)
- **Matplotlib**: Plotting and visualization
- **Seaborn**: Statistical data visualization
- **Scipy**: Scientific computing

## 📝 Response Formats

All endpoints return JSON responses with:
- Structured data
- Error messages (when applicable)
- Statistical summaries
- NLP insights
- Visualization data

## 🔐 Notes

- The API stores datasets in memory (lost on server restart)
- For production, consider adding database persistence
- Word2Vec training may take time for large datasets
- Supported chart types: histogram, scatter, bar, line, box, correlation_heatmap

## 🚦 Getting Started Quick

1. Start the server:
```bash
python main.py
```

2. Upload sample data:
```bash
curl -X POST "http://localhost:8000/upload-csv?dataset_id=sample" -F "file=@sample_reviews.csv"
```

3. Run sentiment analysis:
```bash
curl "http://localhost:8000/reviews/sentiment/sample?review_column=review_text"
```

4. View comprehensive analysis:
```bash
curl -X POST "http://localhost:8000/reviews/comprehensive/sample?review_column=review_text&rating_column=rating"
```

## 📈 Use Cases

- **E-commerce**: Analyze product reviews
- **Customer Feedback**: Sentiment analysis on customer comments
- **Market Research**: Topic extraction from user reviews
- **Quality Assurance**: Identify common issues in feedback
- **Competitive Analysis**: Compare sentiment across products
- **Content Analysis**: Extract insights from textual data

## 🤝 Contributing

Feel free to contribute by:
- Adding more NLP features
- Improving sentiment analysis accuracy
- Adding visualization endpoints
- Enhancing Word2Vec capabilities
- Adding more topic modeling algorithms

## 📄 License

This project is open source and available for educational and commercial use.

## 🙋 Support

For issues or questions, please refer to the API documentation at `/docs` when the server is running.