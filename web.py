import os
import pickle
import warnings

warnings.filterwarnings("ignore", category=FutureWarning, module='sklearn.*')
warnings.filterwarnings("ignore", category=FutureWarning, module='transformers.utils.generic')
warnings.filterwarnings("ignore", category=FutureWarning, module='huggingface_hub.*')

import numpy as np
import pandas as pd
import torch
from flask import Flask, render_template, request
from dotenv import load_dotenv
from transformers import AutoTokenizer, AutoModel

load_dotenv()

BATCH_SIZE = int(os.getenv('BATCH_SIZE', 16))
RANDOM_SEED = int(os.getenv('RANDOM_SEED', 42))
EMBEDDING_FILE = os.getenv('EMBEDDING_FILE', 'embeddings.npy')
EMBEDDING_FOLDER = os.getenv('EMBEDDING_FOLDER', 'embeddings')
ANALYSIS_FOLDER = os.getenv('ANALYSIS_FOLDER', 'analysis')
BEST_MODEL_NAME = os.getenv('BEST_MODEL_NAME', 'best_model.pkl')
BEST_MODEL_FOLDER = os.getenv('BEST_MODEL_FOLDER', 'models')
NAME = os.getenv('BERT_MODEL_NAME', 'bert-base-uncased')


def extract_text_embeddings(texts, model_name=NAME):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.mps.is_available() else "cpu")
    model.to(device)
    model.eval()

    all_embeddings = []

    with torch.no_grad():
        inputs = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        ).to(device)

        outputs = model(**inputs)
        embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        all_embeddings.append(embeddings)

    return np.vstack(all_embeddings)

with open(BEST_MODEL_FOLDER + '/' + BEST_MODEL_NAME, 'rb') as f:
    model = pickle.load(f)

app = Flask(__name__)

def clean_text(text):
    """Clean text data using the same logic as training"""
    import re
    text = re.sub(r'<[\w\.-]+@[\w\.-]+\.\w+>', '', text)
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    text = re.sub(r'@\S+', '', text)
    text = re.sub(r'\b[\w/-]{10,}\b', '', text)  # Any path with 10+ characters
    text = re.sub(r'\b[a-f0-9]{40}\b', '', text)
    text = text.replace('\n', ' ')
    text = text.replace('(', '')
    text = text.replace(')', '')
    text = text.replace('"', '')
    text = text.replace('/', '')
    text = text.replace('?', '')
    text = text.replace('!', '')
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    return text

def predict_sentiment(text):
    # Clean text before prediction
    cleaned_text = clean_text(text)
    
    # Only proceed if text is not empty after cleaning
    if not cleaned_text.strip():
        return {
            'text': text,
            'prediction': 'invalid',
            'confidence': 0.0,
            'probabilities': {},
            'error': 'Text became empty after cleaning'
        }
    
    embeddings = extract_text_embeddings([cleaned_text])
    prediction = model.predict(embeddings)[0]
    probabilities = model.predict_proba(embeddings)[0]
    confidence = max(probabilities)
    
    return {
        'text': text,
        'cleaned_text': cleaned_text,
        'prediction': prediction,
        'confidence': confidence,
        'probabilities': dict(zip(model.classes_, probabilities))
    }

@app.route('/', methods=['GET', 'POST'])
def index():
    user_prediction = None
    
    if request.method == 'POST' and 'user_text' in request.form:
        user_text = request.form['user_text']
        if user_text.strip():
            user_prediction = predict_sentiment(user_text)
    
    # Load sample reviews
    try:
        sample_df = pd.read_csv('sample/reviews.csv')
        sample_predictions = []
        for text in sample_df['text'].dropna():
            pred = predict_sentiment(text)
            sample_predictions.append(pred)
    except FileNotFoundError:
        sample_predictions = []
    
    return render_template('index.html', 
                         user_prediction=user_prediction,
                         sample_predictions=sample_predictions)

if __name__ == '__main__':
    app.run(debug=True)


