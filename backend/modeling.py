import logging

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, LatentDirichletAllocation, TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize
import numpy as np

from backend.agent.tools.retrieval import default_mode, embed_texts

logger = logging.getLogger(__name__)


def _lsa(raw_docs):
    X, _ = extract_tfidf_features(raw_docs)
    return normalize(apply_dimensionality_reduction(X, n_components=2))


def compute_semantic_embeddings(raw_docs, chunk_size=384):
    """Encode documents as chunk-averaged MiniLM vectors, then reduce them with PCA.

    Returns (matrix, method). method is "lsa" when TF-IDF + SVD was used instead, because
    the model could not be loaded or RETRIEVAL_MODE=tfidf keeps it off to save memory.
    """
    if default_mode() == "tfidf":
        return _lsa(raw_docs), "lsa"

    try:
        doc_vectors = []
        for text in raw_docs:
            chunks = [text[i:i+chunk_size] for i in range(0, min(len(text), 10_000), chunk_size)] or [text]
            vectors = embed_texts(chunks)
            # Exponential-decay weighting: earlier chunks (abstract, intro) matter more
            weights = np.exp(-np.arange(len(vectors)) * 0.15)
            doc_vectors.append(np.average(vectors, axis=0, weights=weights))
    except Exception as exc:
        logger.warning("Embedding model unavailable (%s); using TF-IDF + SVD", exc)
        return _lsa(raw_docs), "lsa"

    matrix = normalize(np.array(doc_vectors))
    if len(raw_docs) < 3:
        return matrix, "minilm"  # too few documents for a 2D projection
    return normalize(PCA(n_components=2, random_state=42).fit_transform(matrix)), "minilm"


def dynamic_max_features(docs):
    """Calculate optimal TF-IDF vocabulary size as 60% of unique tokens, bounded [50, 3000]."""
    all_tokens = " ".join(docs).split()
    unique_vocab = len(set(all_tokens))
    
    # Keep 60% of unique vocabulary for richer representation
    max_features = int(0.6 * unique_vocab)
    
    max_features = max(50, max_features)    # lower bound
    max_features = min(3000, max_features)  # upper bound

    return max_features



def extract_tfidf_features(docs):
    """Build a TF-IDF matrix with dynamic vocabulary, bigrams, and sublinear TF scaling."""
    n_docs = len(docs)

    if n_docs < 3:
        min_df = 1
        max_df = 1.0
    else:
        min_df = 1
        max_df = 0.85  # remove overly common words
    max_features = dynamic_max_features(docs)

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df= min_df,
        max_df = max_df,
        max_features= max_features,
        sublinear_tf=True,
        use_idf=True,
        norm='l2'
    )
    X = vectorizer.fit_transform(docs)

    return X, vectorizer

def calculate_cosine_similarity(X):
    """Compute pairwise cosine similarity matrix for the given feature matrix."""
    return cosine_similarity(X)

def perform_kmeans_clustering(X, k=3):
    """Run K-Means++ clustering and return cluster labels for each document."""
    if k == 1:
        return np.zeros(X.shape[0], dtype=int)
    model = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42)
    labels = model.fit_predict(X)
    return labels

def calculate_optimal_clusters(X, max_k=10):
    """Evaluate silhouette scores for k=2..max_k and return (best_k, scores_dict)."""
    n_docs = X.shape[0]

    # We need at least 2 clusters and at most n_docs - 1
    upper_bound = min(max_k, n_docs - 1)

    best_k = 2
    best_score = -1
    scores_per_k = {}

    if n_docs < 3:
        # Silhouette requires at least 3 samples for meaningful range
        return best_k, scores_per_k

    for k in range(2, upper_bound + 1):
        try:
            model = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42)
            labels = model.fit_predict(X)

            # Guard against degenerate single-label clustering
            if len(set(labels)) > 1:
                score = silhouette_score(X, labels, metric='cosine')
            else:
                score = -1

            scores_per_k[k] = round(float(score), 4)

            if score > best_score:
                best_score = score
                best_k = k
        except Exception:
            scores_per_k[k] = -1.0

    return best_k, scores_per_k

def identify_top_keywords(vectorizer, X, top_n=10):
    """Extract the top-N highest TF-IDF terms for each document vector."""
    feature_names = np.array(vectorizer.get_feature_names_out())
    keywords = []

    for doc_vector in X:
        sorted_indices = doc_vector.toarray().flatten().argsort()[-top_n:]
        keywords.append(feature_names[sorted_indices])

    return keywords

def perform_lda_modeling(X, n_topics=3):
    """Fit a Latent Dirichlet Allocation model and return it for topic extraction."""
    lda = LatentDirichletAllocation(n_components=n_topics, random_state=42, max_iter=20, learning_method='batch')
    lda.fit(X)
    return lda

def apply_dimensionality_reduction(X, n_components=2):
    """Reduce feature matrix to n_components dimensions using Truncated SVD."""
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    return svd.fit_transform(X)
