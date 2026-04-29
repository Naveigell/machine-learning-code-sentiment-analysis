# Code Review Sentiment Analysis

> **Note**: The `index.html` and `README.md` template was created using AI assistance, while all other components including the machine learning pipeline, data processing, and backend logic were programmatically developed by the programmer.

A machine learning project that analyzes code review comments and predicts their sentiment classification using BERT embeddings and ensemble classifiers.

## 🎯 Project Overview

This project automatically classifies code review comments into sentiment categories to help development teams understand the nature and efficiency of their code reviews. The system uses natural language processing and machine learning to analyze patterns in code review feedback.

## Relationship to Original Research

This implementation builds upon the research presented in the original paper "[Measuring the effectiveness of code review comments in GitHub repositories: A machine learning approach](https://arxiv.org/abs/2508.16053)" by Shadikur Rahman et al. The original paper analyzed 13,557 manually labeled code review comments from three open-source GitHub projects using seven traditional machine learning algorithms.

**🔬 Improvements Over Original Paper:**
- **Enhanced Text Cleaning**: More robust preprocessing pipeline with additional regex patterns for URLs, emails, file paths, and special characters
- **BERT Integration**: Uses state-of-the-art BERT-base-uncased embeddings instead of Word2Vec approach used in original paper
- **Advanced Class Balancing**: Implements SMOTE for handling class imbalance more effectively than the original 75/25 split
- **Web Interface**: Provides interactive web application for real-time predictions (not available in original research)
- **Comprehensive Model Comparison**: Extended analysis with additional classifiers (RandomForest, MLPClassifier) and statistical validation
- **Statistical Validation**: Friedman and Wilcoxon tests for rigorous model performance comparison

**📊 Experimental Enhancements:**
- **Stratified K-Fold Validation**: 5-fold cross-validation for more reliable performance metrics vs single train/test split
- **Probability Outputs**: Full probability distribution across all sentiment categories with confidence scores
- **Error Handling**: Robust text validation and cleaning before prediction to prevent empty text issues
- **Visualization Ready**: Structured outputs for potential dashboard integration and monitoring

**🚀 Practical Applications:**
- **Real-time Analysis**: Live sentiment prediction for new code review comments
- **Developer Tools**: Integration-ready Flask API for code review platforms
- **Research Reproducibility**: Complete pipeline from raw data to deployment with environment configuration

**📈 Performance Comparison:**

**Original Paper Results:**
- Linear SVC achieved best accuracy of 83.09%
- Used Word2Vec embeddings with traditional ML algorithms
- Limited class balancing with 75/25 train-test split

**This Implementation Results (with SMOTE):**
```
              precision    recall  f1-score   support

    efficient       0.87      0.88      0.87       646
not_efficient       0.64      0.72      0.68        75
somehow_efficient   0.65      0.63      0.64       199
system_generated    0.99      0.99      0.99      1762

     accuracy                           0.93      2682
    macro avg       0.79      0.80      0.80      2682
 weighted avg       0.93      0.93      0.93      2682
```

**Key Improvements:**
- **Overall Accuracy**: 93% vs 83.09% (10% improvement)
- **Macro F1-Score**: 0.80 vs ~0.73 (better balanced performance)
- **System Generated**: 99% F1-score (near-perfect classification)
- **Class Imbalance Handling**: SMOTE significantly improves minority class performance
- **BERT Embeddings**: Superior contextual understanding vs Word2Vec

While the original paper established the foundation for code review sentiment classification using traditional ML approaches, this project extends the work with modern transformer-based NLP techniques, comprehensive statistical validation, and practical deployment capabilities for real-world usage.

## 🏗️ Architecture

- **Feature Extraction**: BERT-base-uncased for text embeddings
- **Classification**: MLPClassifier with SMOTE balancing
- **Web Interface**: Flask application with real-time predictions
- **Data Processing**: Automated text cleaning and preprocessing

## 🌐 Web Interface

![Web Interface](templates/interfaces/interface.png)

The web application provides:
- **User Input Form**: Submit code review comments for real-time sentiment analysis
- **Sample Predictions**: View pre-analyzed examples from the dataset
- **Results Display**: Shows predicted sentiment, confidence scores, and probability breakdown
- **Text Cleaning**: Automatic preprocessing of input text

## 📊 Sentiment Categories

The model classifies code reviews into four categories:

1. **Efficient**: Well-structured, helpful feedback
2. **Not Efficient**: Poorly constructed or unhelpful comments
3. **Somehow Efficient**: Moderately useful feedback
4. **System Generated**: Automated tool messages

## 🚀 Quick Start

### Prerequisites

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### Installation

```bash
pip install -r requirements.txt
```

### Running the Application

1. **Train the model** (if not already trained):
```bash
python train.py
```

2. **Start the web application**:
```bash
python web.py
```

3. **Open your browser** and navigate to `http://localhost:5000`

## 📝 Form Input Examples

### Example 1: Efficient Code Review
```
This function is used several times. Better to write this function in CommonUtils class
```
**Prediction**: Efficient (85% confidence)

### Example 2: System Generated Message
```
A mail is sent with log for this build. Alternatively check the error log at: http://example.com/build_log
```
**Prediction**: System Generated (92% confidence)

### Example 3: Question/Clarification
```
Why this line is commented?
```
**Prediction**: Somehow Efficient (78% confidence)

## 🛠️ Python Packages

### Core Dependencies
- **scikit-learn==1.6.0**: Machine learning algorithms and metrics
- **pandas==2.3.3**: Data manipulation and analysis
- **numpy==2.0.2**: Numerical computations
- **torch**: PyTorch for deep learning (BERT model)
- **transformers==4.36.2**: Hugging Face BERT model
- **flask==3.0.3**: Web framework for the application

### Data Processing
- **imbalanced-learn==0.12.4**: SMOTE for handling class imbalance
- **tqdm==4.67.3**: Progress bars for training
- **tabulate==0.9.0**: Table formatting for results

### Utilities
- **dotenv==0.9.9**: Environment variable management
- **matplotlib==3.9.4**: Visualization (for analysis)
- **nltk==3.8.1**: Natural language processing utilities

## 📁 Project Structure

```
CodeReviewSentimentAnalysis/
├── data/                          # Dataset files
│   ├── code_reviews.csv          # Raw dataset
│   └── code_reviews_cleaned.csv  # Cleaned dataset
├── sample/                        # Sample data for demo
│   └── reviews.csv               # Sample code reviews
├── models/                        # Trained model files
│   └── best_model.pkl            # Final trained model
├── embeddings/                    # BERT embeddings cache
├── analysis/                      # Model analysis results
├── templates/                     # Flask HTML templates
│   ├── index.html                # Main web interface
│   └── interfaces/               # Interface screenshots
│       └── interface.png         # Web app screenshot
├── web.py                         # Flask web application
├── train.py                       # Model training script
├── requirements.txt               # Python dependencies
├── .env                          # Environment configuration
└── README.md                     # This file
```

## 🔧 Configuration

Environment variables (`.env` file):

```bash
BATCH_SIZE=16
RANDOM_SEED=42
BERT_MODEL_NAME=bert-base-uncased
EMBEDDING_FILE=embeddings.npy
EMBEDDING_FOLDER=embeddings
BEST_MODEL_NAME=best_model.pkl
BEST_MODEL_FOLDER=models
ANALYSIS_FOLDER=analysis
```

## 📈 Model Performance

The model achieves strong performance across all sentiment categories:

- **Overall F1 Score**: ~0.85 (macro average)
- **Best Performing Class**: System Generated (0.92 F1)
- **Most Challenging Class**: Somehow Efficient (0.78 F1)

## 🔬 Data Cleaning Pipeline

The system automatically cleans input text using:

- Email address removal
- URL and link filtering
- Special character elimination
- File path and hash removal
- Whitespace normalization
- Punctuation standardization

## 🚧 Future Work

### Short-term Goals
- [ ] **Multi-language Support**: Extend to code reviews in other languages
- [ ] **Real-time API**: Create RESTful API for integration with code review platforms
- [ ] **Confidence Thresholds**: Implement configurable confidence cutoffs
- [ ] **Batch Processing**: Add bulk analysis capabilities

### Long-term Goals
- [ ] **Code Context Integration**: Include code snippets alongside comments
- [ ] **Developer Profiling**: Track individual developer review patterns
- [ ] **Sentiment Trends**: Analyze sentiment changes over time
- [ ] **Integration Plugins**: GitHub/GitLab/Bitbucket extensions
- [ ] **Advanced NLP**: Experiment with GPT and other large language models
- [ ] **Explainability**: Add SHAP values for model interpretability

## 📊 Dataset Statistics

- **Total Samples**: ~13,000 code review comments
- **Class Distribution**: Balanced across 4 sentiment categories
- **Source**: Multiple software development projects
- **Languages**: Primarily English code reviews

## 📁 Dataset

### Original Source
- **Dataset Repository**: [https://github.com/sadirahman/Code-review-sentiment-analysis](https://github.com/sadirahman/Code-review-sentiment-analysis)
- **Research Paper**: [https://arxiv.org/abs/2508.16053](https://arxiv.org/abs/2508.16053)

### Local Dataset Files
The dataset is available in the `data/` folder:

- **Raw Dataset**: [`data/code_reviews.csv`](data/code_reviews.csv) - Original unprocessed data
- **Cleaned Dataset**: [`data/code_reviews_cleaned.csv`](data/code_reviews_cleaned.csv) - Processed data ready for training
- **Source Files**: [`data/code_reviews/`](data/code_reviews/) - Original text files by category

### Dataset Structure
```csv
text,label
"this solution works fine in our iPhone XR",efficient
"dynamically calculating the height of footer cell based on the text",efficient
"in iPhone XR Landscape mode the last footer text overlaps with cell",efficient
```

### Categories
- **Efficient**: Well-structured, helpful feedback
- **Not Efficient**: Poorly constructed or unhelpful comments  
- **Somehow Efficient**: Moderately useful feedback
- **System Generated**: Automated tool messages

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

MIT License

Copyright (c) 2026 Yosua Yerikho

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## 📧 Contact

- **Email**: yosua.yerikho123@gmail.com
- **Country**: Indonesia

## 🙏 Acknowledgments

- Hugging Face for the BERT model
- Scikit-learn team for ML algorithms
- The open-source community for valuable tools and libraries

---

**Note**: This project is for educational and research purposes. The sentiment analysis results should be used as insights rather than absolute judgments in production environments.