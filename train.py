import ast
import os
import pickle
import warnings

warnings.filterwarnings("ignore", category=FutureWarning, module='sklearn.*')
warnings.filterwarnings("ignore", category=FutureWarning, module='transformers.utils.generic')

import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from imblearn.over_sampling import SMOTE
from scipy.stats import friedmanchisquare, wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from tabulate import tabulate
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel

load_dotenv()

BATCH_SIZE = int(os.getenv('BATCH_SIZE', 16))
RANDOM_SEED = int(os.getenv('RANDOM_SEED', 42))
EMBEDDING_FILE = os.getenv('EMBEDDING_FILE', 'embeddings.npy')
EMBEDDING_FOLDER = os.getenv('EMBEDDING_FOLDER', 'embeddings')
ANALYSIS_FOLDER = os.getenv('ANALYSIS_FOLDER', 'analysis')
BEST_MODEL_NAME = os.getenv('BEST_MODEL_NAME', 'best_model.pkl')
BEST_MODEL_FOLDER = os.getenv('BEST_MODEL_FOLDER', 'models')

tqdm.pandas(desc="Extracting features with BERT")

def read_txt(filename):
    df = pd.read_csv(f'data/code_reviews/{filename}', header=None, usecols=[0])
    df.columns = ['text']

    return df

print("Reading files...")
df_efficient = read_txt('Efficient.txt')
df_not_efficient = read_txt('NotEfficient.txt')
df_somehow_efficient = read_txt('SomeHowEfficient.txt')
df_system_generated = read_txt('SystemGenerated.txt')

print("Concatenating files...")
df = pd.concat([
    df_efficient.assign(label='efficient'),
    df_not_efficient.assign(label='not_efficient'),
    df_somehow_efficient.assign(label='somehow_efficient'),
    df_system_generated.assign(label='system_generated'),
])
print("Dataset count before duplicates :")
print(df['label'].value_counts())
print("Drop duplicates...")
df.drop_duplicates(inplace=True)
print("Dataset count after duplicates :")
print(df['label'].value_counts())

def clean_text(df):
    df['text'] = (
        df['text']
        .str.replace(r'<[\w\.-]+@[\w\.-]+\.\w+>', '', regex=True)
        .str.replace(r'http\S+', '', regex=True)
        .str.replace(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', regex=True)
        .str.replace(r'[^a-zA-Z0-9\s]', '', regex=True)
        .str.replace(r'@\S+', '', regex=True)
        .str.replace(r'\b[\w/-]{10,}\b', '', regex=True)  # Any path with 10+ characters
        .str.replace(r'\b[a-f0-9]{40}\b', '', regex=True)
        .str.replace('\n', ' ')
        .str.replace('(', '')
        .str.replace(')', '')
        .str.replace('"', '')
        .str.replace('/', '')
        .str.replace('?', '')
        .str.replace('!', '')
        .str.replace(r'\s+', ' ', regex=True)
        .str.strip()
    )

    return df

print("Saving raw dataset and cleaned dataset...")
print("Ensuring folder is exists...")
if not os.path.exists('data'):
    os.makedirs('data')
df.to_csv('data/code_reviews.csv')

print("Cleaning dataset...")
df = clean_text(df)
df = df[df['text'].str.len() > 0]
df = df.sample(frac=1, random_state=RANDOM_SEED)
df.reset_index(drop=True, inplace=True)
df.to_csv('data/code_reviews_cleaned.csv')
print("New dataset saved.")

print("Label distribution :")
print(df['label'].value_counts())

print("Extracting features with bert...")
print("Ensure embeddings folder exists...")
if not os.path.exists(EMBEDDING_FOLDER):
    os.makedirs(EMBEDDING_FOLDER)

def extract_features():
    NAME = os.getenv('BERT_MODEL_NAME', 'bert-base-uncased')

    print(f"Use {NAME} as model")
    tokenizer = AutoTokenizer.from_pretrained(NAME)
    model = AutoModel.from_pretrained(NAME)

    # Move model to GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.mps.is_available() else "cpu")
    print(f"Using device: {device}")
    model.to(device)
    model.eval()

    all_embeddings = []
    texts = df['text'].tolist()

    for i in tqdm(range(0, len(texts), BATCH_SIZE), desc="Extracting BERT Embeddings"):
        batch_texts = texts[i: i + BATCH_SIZE]

        inputs = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs)

        embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        all_embeddings.append(embeddings)

    final_embeddings = np.vstack(all_embeddings)

    np.save(EMBEDDING_FOLDER + '/' + EMBEDDING_FILE, final_embeddings)

    print(f"\nSuccess! Saved {final_embeddings.shape[0]} embeddings to embeddings.npy")
    print(f"Shape: {final_embeddings.shape}")  # Expect (100, 768)

if not os.path.exists(EMBEDDING_FOLDER + '/' + EMBEDDING_FILE):
    extract_features()
else:
    print("BERT embeddings already extracted.")

sentences_embeddings = np.load(EMBEDDING_FOLDER + '/' + EMBEDDING_FILE)

models = [
    ("GaussianNB", GaussianNB()),
    ("RandomForest", RandomForestClassifier()),
    ("SVM", SVC(class_weight='balanced')),
    ("MLPClassifier", MLPClassifier()),
]

x = sentences_embeddings
y = df['label']

tabulate_body = []
tabulate_header = ["Model", "F1 Mean Score", "Standard Deviation", "F1 Scores"]

def stratified_k_fold(name, model):
    split = 5
    skfold = StratifiedKFold(n_splits=split, shuffle=True, random_state=RANDOM_SEED)

    f1_scores = []

    print(f"Running stratified k fold for {name}...")
    for train_index, test_index in skfold.split(x, y):
        x_train, x_test = x[train_index], x[test_index]
        y_train, y_test = y.iloc[train_index], y.iloc[test_index]

        model.fit(x_train, y_train)

        y_pred = model.predict(x_test)

        f1 = f1_score(y_test, y_pred, average='macro')
        f1_scores.append(f1)

        print(f"Got {f1} f1 score in fold - {len(f1_scores)}/{split}")

    mean = np.mean(f1_scores)
    std  = np.std(f1_scores)

    print(f"{name} - F1 Score: {mean:.4f} (std: {std:.4f})")

    tabulate_body.append([name, mean, std, f1_scores])

if not os.path.exists(ANALYSIS_FOLDER + '/analysis.csv'):
    for name, model in models:
        stratified_k_fold(name, model)

    print(tabulate(tabulate_body, headers=tabulate_header, tablefmt="grid"))

    print("Saving analysis...")
    if not os.path.exists(ANALYSIS_FOLDER):
        os.makedirs(ANALYSIS_FOLDER)
    df_tabulate = pd.DataFrame.from_records(tabulate_body, columns=tabulate_header)
    df_tabulate.to_csv(f'{ANALYSIS_FOLDER}/analysis.csv', index=False)
    print("Analysis saved.")
else:
    print("Analysis already extracted.")
    df_tabulate = pd.read_csv(f'{ANALYSIS_FOLDER}/analysis.csv')
    print(tabulate(df_tabulate, headers='keys', tablefmt='grid'))

def friedman_analysis():
    df = pd.read_csv(f'{ANALYSIS_FOLDER}/analysis.csv')
    f1_scores = df['F1 Scores'].tolist()

    f1_arrays = [np.array(ast.literal_eval(score_str)) for score_str in f1_scores]

    stat, p_value = friedmanchisquare(*f1_arrays)
    print(f"Friedman stat: {stat}")
    print(f"p-value: {p_value}")

    def get_f1_scores(model_name):
        scores = [np.array(ast.literal_eval(score_str)) for score_str in df[df['Model'] == model_name]['F1 Scores']]

        return np.concatenate(scores)

    gaussian_nb    = get_f1_scores('GaussianNB')
    random_forest  = get_f1_scores('RandomForest')
    svm            = get_f1_scores('SVM')
    mlp_classifier = get_f1_scores('MLPClassifier')

    pairs = {
        "MLP vs SVM": (mlp_classifier, svm),
        "MLP vs RF": (mlp_classifier, random_forest),
        "SVM vs RF": (svm, random_forest),
    }

    alpha = 0.05 / len(pairs)
    print("Alpha set to: ", alpha)

    tabulate_body = []
    tabulate_header = ['Pair', 'Stat', 'p-value', 'Result']

    for name, (first, second) in pairs.items():

        result = wilcoxon(first, second)

        stat, p_value = result[0], result[1]

        tabulate_body.append([name, stat, p_value, "SIGNIFICANT" if p_value < alpha else "NOT SIGNIFICANT"])

    print("\nWilcoxon analysis:")
    print(tabulate(tabulate_body, headers=tabulate_header, tablefmt="grid"))

friedman_analysis()

print("Splitting data...")

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=RANDOM_SEED)

smote = SMOTE()
x_train_smote, y_train_smote = smote.fit_resample(x_train, y_train)

if not os.path.exists(BEST_MODEL_FOLDER + '/' + BEST_MODEL_NAME):
    print("\nTraining model...")

    print("Training model using MLPClassifier...")
    model = MLPClassifier()
    model.fit(x_train_smote, y_train_smote)

    y_pred = model.predict(x_test)

    print("Model training completed.")
    print("Saving model...")

    with open(BEST_MODEL_FOLDER + '/' + BEST_MODEL_NAME, 'wb') as f:
        pickle.dump(model, f)

    print("Model saved.")

else:
    print("Loading model...")
    with open(BEST_MODEL_FOLDER + '/' + BEST_MODEL_NAME, 'rb') as f:
        model = pickle.load(f)

    y_pred = model.predict(x_test)

print("Report :")
print(classification_report(y_test, y_pred))






