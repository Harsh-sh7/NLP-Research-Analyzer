import os

import certifi
import nltk

# Some Python installs ship without CA certificates; point them at certifi's bundle.
os.environ.setdefault("SSL_CERT_FILE", certifi.where())

from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet

# Inside the project, so data fetched at build time is still there at runtime.
NLTK_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".model_cache", "nltk")
nltk.data.path.insert(0, NLTK_DIR)

NLTK_DATA = {
    "stopwords": "corpora/stopwords",
    "punkt_tab": "tokenizers/punkt_tab",
    "wordnet": "corpora/wordnet",
    "averaged_perceptron_tagger_eng": "taggers/averaged_perceptron_tagger_eng",
}

def download_nltk_data():
    """Download the NLTK datasets that are not already on disk."""
    for package, path in NLTK_DATA.items():
        try:
            nltk.data.find(path)
        except LookupError:
            try:
                nltk.data.find(f"{path}.zip")
            except LookupError:
                nltk.download(package, download_dir=NLTK_DIR, quiet=True)

download_nltk_data()

import re
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

STOPWORDS = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def get_wordnet_pos(treebank_tag):
    """Map POS tag to first character used by WordNetLemmatizer"""
    if treebank_tag.startswith('J'):
        return wordnet.ADJ
    elif treebank_tag.startswith('V'):
        return wordnet.VERB
    elif treebank_tag.startswith('N'):
        return wordnet.NOUN
    elif treebank_tag.startswith('R'):
        return wordnet.ADV
    else:
        return wordnet.NOUN # Default

def sanitize_text(text, preserve_numeric=True):
    """Clean raw text by removing URLs, emails, and special characters.
    Optionally preserves numeric values, decimals, and percentage symbols."""
    text = str(text).lower()
    # Remove URLs
    text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\(\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
    # Remove email addresses
    text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '', text)
    
    # Replace hyphens with spaces to split hyphenated words
    text = text.replace('-', ' ')
    
    if preserve_numeric:
        # Step 1: Keep letters, digits, whitespace, dot and %
        text = re.sub(r'[^a-z0-9\s.%]', ' ', text)

        # Step 2: Remove dots not between digits (avoid stray periods)
        text = re.sub(r'(?<!\d)\.(?!\d)', ' ', text)

        # Step 3: Remove % not directly attached to a digit
        text = re.sub(r'(?<!\d)%', ' ', text)
    else:
        # Remove all numbers and symbols
        text = re.sub(r'[^a-z\s]', ' ', text)
        
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def tokenize_text(text):
    """Split text into word tokens using NLTK word tokenizer."""
    return word_tokenize(text)

def remove_stopwords(tokens):
    """Remove common English stopwords from a list of tokens."""
    return [t for t in tokens if t not in STOPWORDS]

def lemmatize_tokens(tokens):
    """Apply POS-aware lemmatization using WordNet and Treebank POS tags."""
    pos_tags = nltk.pos_tag(tokens)
    return [lemmatizer.lemmatize(word, get_wordnet_pos(tag)) for word, tag in pos_tags]

def execute_preprocessing_pipeline(text, preserve_numeric=True):
    """Run the full NLP pipeline: sanitize, tokenize, lemmatize, remove stopwords."""
    cleaned = sanitize_text(text, preserve_numeric)
    tokens = tokenize_text(cleaned)
    tokens = lemmatize_tokens(tokens)
    tokens = remove_stopwords(tokens)
    return " ".join(tokens)

def prepare_text_for_summary(text, preserve_numeric=True):
    """Light text cleaner that preserves sentence structure, punctuation,
    and casing so extractive summaries remain human-readable."""
    # Remove URLs
    text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
    # Remove email addresses
    text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '', text)
    
    # Rejoin words that were hyphen-split across line breaks
    text = re.sub(r'-\s*\n\s*', '', text)
    
    if preserve_numeric:
        # Keep letters, digits, whitespace, essential punctuation, and hyphens
        text = re.sub(r'[^a-zA-Z0-9\s.%!?,\"\'-]', ' ', text)
        # Remove standalone dots (not decimal points)
        text = re.sub(r'(?<!\d)\.(?!\d)(?!\s)', ' ', text)
        # Remove stray percent signs not attached to digits
        text = re.sub(r'(?<!\d)%', ' ', text)
    else:
        # Strip numbers but keep essential punctuation and hyphens
        text = re.sub(r'[^a-zA-Z\s.!?,\"\'-]', ' ', text)
        
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text