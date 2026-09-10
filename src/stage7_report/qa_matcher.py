"""
Stage 7 — QA Matcher
=====================
Matches a doctor's free-text question to a fixed set of pre-written answers
using TF-IDF cosine similarity. No external API. No LLM.
"""
from __future__ import annotations

import logging
from typing import List, Tuple

import yaml

logger = logging.getLogger(__name__)


def _load_config(config_path: str = "config/config.yaml") -> dict:
    if not Path(config_path).exists():
        config_path = "config/Config.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# ── Fixed Q&A knowledge base ─────────────────────────────────────────────────
# Extend this list as needed. Format: (question_category, canonical_answer)
QA_PAIRS: List[Tuple[str, str]] = [
    (
        "what is GBM grade 4 glioblastoma",
        "Glioblastoma (GBM, WHO Grade IV) is the most aggressive primary brain "
        "tumor. Median survival is 14–16 months with standard treatment "
        "(surgery + temozolomide + radiotherapy). Early surgical intervention "
        "is typically recommended.",
    ),
    (
        "what is LGG low grade glioma",
        "Low-Grade Glioma (LGG, WHO Grade II/III) grows more slowly than GBM. "
        "5-year survival exceeds 70% in IDH-mutant cases. "
        "Watch-and-wait or maximal safe resection are common strategies.",
    ),
    (
        "what does priority score mean urgent moderate routine",
        "The NeuroScan score (0–100) integrates grade, survival risk, tumor "
        "location, and segmentation uncertainty. Urgent (≥80): immediate surgical "
        "review advised. Moderate (50–79): timely evaluation needed. "
        "Routine (<50): standard follow-up protocol.",
    ),
    (
        "what is the uncertainty score entropy",
        "Segmentation uncertainty is the mean predictive entropy from Monte Carlo "
        "Dropout across 20 forward passes. High entropy (>0.15) indicates the "
        "model is less confident; manual radiologist review is recommended.",
    ),
    (
        "what does survival probability 1 year mean",
        "The 1-year survival probability estimates the likelihood the patient "
        "survives beyond 365 days based on radiomic features and a Random Survival "
        "Forest trained on the BraTS survival dataset. It is a statistical estimate "
        "and must not replace clinical judgment.",
    ),
    (
        "what are radiomic features radiomics",
        "Radiomic features are quantitative descriptors extracted from the MRI "
        "tumor region: shape (volume, sphericity), intensity statistics "
        "(mean, skewness), and texture features (GLCM, GLRLM). They capture "
        "sub-visual patterns correlated with tumor biology.",
    ),
    (
        "what is SHAP explanation feature importance",
        "SHAP (SHapley Additive exPlanations) assigns each radiomic feature a "
        "contribution value to the model's prediction. Positive SHAP = pushes "
        "prediction toward GBM/high-risk; negative = toward LGG/low-risk.",
    ),
    (
        "what brain region location tumor critical",
        "Critical regions (Motor Cortex, Brainstem, Thalamus, Hippocampus) are "
        "areas where tumor infiltration significantly increases surgical risk and "
        "urgency. The atlas lookup uses the Harvard-Oxford atlas via nilearn.",
    ),
    (
        "how accurate is this AI system limitations",
        "NeuroPriority is an academic prototype. Grade prediction AUC and risk "
        "C-index are reported from k-fold cross-validation on TCGA/BraTS data. "
        "Results must be verified by a qualified neurosurgeon. Do not use for "
        "clinical decisions without expert oversight.",
    ),
    (
        "next steps treatment recommendation surgery",
        "Treatment decisions depend on tumor grade, location, patient age, and "
        "functional status. This report provides a priority tier to guide triage. "
        "Consult a multidisciplinary tumor board before proceeding.",
    ),
]


def build_tfidf_index(config_path: str = "config/config.yaml"):
    """Build and return a fitted TfidfVectorizer + transformed matrix."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    cfg = _load_config(config_path)
    max_features = cfg["qa_matcher"]["tfidf_max_features"]

    questions = [q for q, _ in QA_PAIRS]
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        stop_words="english",
    )
    tfidf_matrix = vectorizer.fit_transform(questions)
    return vectorizer, tfidf_matrix


def answer_question(
    query: str,
    config_path: str = "config/config.yaml",
) -> str:
    """
    Match a free-text doctor question to the closest pre-written answer.

    Parameters
    ----------
    query : str — the doctor's question

    Returns
    -------
    answer : str — the best-matching canned answer, or a default message.
    """
    import numpy as np
    from sklearn.metrics.pairwise import cosine_similarity

    cfg = _load_config(config_path)
    top_k = cfg["qa_matcher"]["top_k_answers"]

    vectorizer, tfidf_matrix = build_tfidf_index(config_path)
    query_vec = vectorizer.transform([query])
    scores = cosine_similarity(query_vec, tfidf_matrix).flatten()

    best_idx = int(np.argmax(scores))
    best_score = float(scores[best_idx])

    if best_score < 0.10:
        return (
            "I don't have a specific answer for that question. "
            "Please consult the patient's full clinical record and a neurosurgeon."
        )

    answer = QA_PAIRS[best_idx][1]
    logger.info("QA match: score=%.3f  category='%s'", best_score, QA_PAIRS[best_idx][0])
    return answer


