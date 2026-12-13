"""
ml_utils.py : fonctions communes aux notebooks ML (gravité, vecteur d'attaque, familles de CWE).

Règles du cahier des charges respectées ici :
  - jamais cvss / severity / cvss_band en entrée ; aucune variable du processus KEV ;
  - l'entrée du modèle est UNIQUEMENT la description textuelle (nom + description) ;
  - validation par groupes de descriptions similaires (aucune quasi-copie entre apprentissage et validation) ;
  - validation temporelle par date de publication ;
  - intervalles de confiance par bootstrap (rééchantillonnage des groupes) ;
  - jeu de test utilisé une seule fois, pour le modèle retenu.
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

warnings.filterwarnings('ignore')

RS = 42                              # graine aléatoire : résultats reproductibles
DATA_FILE = 'cisa_kev_clean.csv'
SIM_THRESHOLD = 0.60                 # deux descriptions de similarité cosinus >= 0,6 sont dans le même groupe
CUTOFF_DATE = '2021-01-01'           # validation temporelle : apprentissage avant, test à partir de cette date

# ───────────────────────── Familles de CWE (règle explicite) ─────────────────────────
CWE_FAMILIES = {
    'Mémoire':          ['CWE-787', 'CWE-119', 'CWE-416', 'CWE-843', 'CWE-125', 'CWE-120', 'CWE-134',
                         'CWE-415', 'CWE-190', 'CWE-193', 'CWE-129', 'CWE-189', 'CWE-704'],
    'Injection':        ['CWE-78', 'CWE-77', 'CWE-94', 'CWE-89', 'CWE-74', 'CWE-502', 'CWE-917',
                         'CWE-79', 'CWE-611'],
    'Accès / Auth.':    ['CWE-269', 'CWE-287', 'CWE-264', 'CWE-863', 'CWE-306', 'CWE-284', 'CWE-862',
                         'CWE-290', 'CWE-522', 'CWE-798', 'CWE-521', 'CWE-285', 'CWE-732', 'CWE-281',
                         'CWE-640', 'CWE-693'],
    'Entrées / Fichiers': ['CWE-20', 'CWE-22', 'CWE-59', 'CWE-434', 'CWE-552', 'CWE-918', 'CWE-352',
                           'CWE-668'],
    'Info. / Crypto':   ['CWE-200', 'CWE-326', 'CWE-295', 'CWE-330', 'CWE-312', 'CWE-347', 'CWE-494'],
}
FAMILY_OTHER = 'Autres'              # tout autre CWE informatif (ressources, concurrence, logique…)
_CWE_TO_FAMILY = {cwe: fam for fam, lst in CWE_FAMILIES.items() for cwe in lst}


def cwe_family(cwe):
    return _CWE_TO_FAMILY.get(cwe, FAMILY_OTHER)


# ───────────────────────── Données ─────────────────────────
def build_groups(texts, threshold=SIM_THRESHOLD):
    """Groupes de descriptions similaires (composantes connexes du graphe de similarité cosinus)."""
    X = TfidfVectorizer(stop_words='english', sublinear_tf=True).fit_transform(texts)
    adj = csr_matrix(cosine_similarity(X) >= threshold)
    _, groups = connected_components(adj, directed=False)
    return groups


def load_labeled(path=DATA_FILE):
    """CVE disposant d'un score CVSS v3 (les autres sont exclues de l'apprentissage supervisé)."""
    df = pd.read_csv(path, parse_dates=['date_added', 'due_date', 'pub_date'])
    df['text'] = df['vulnerability_name'].fillna('') + '. ' + df['short_description'].fillna('')
    lab = df[df['cvss'].notna()].reset_index(drop=True)
    lab['group'] = build_groups(lab['text'])
    unl = df[df['cvss'].isna()].reset_index(drop=True)
    return df, lab, unl


def task_dataset(lab, task):
    """Retourne (sous-ensemble, y) pour une tâche : 'gravite', 'vecteur' ou 'familles'."""
    if task == 'gravite':
        sub = lab.copy(); y = (sub['severity'] == 'CRITICAL').astype(int)
    elif task == 'vecteur':
        sub = lab[lab['vector'].isin(['NETWORK', 'LOCAL'])].copy()
        y = (sub['vector'] == 'NETWORK').astype(int)          # 1 = NETWORK, 0 = LOCAL
    elif task == 'familles':
        sub = lab[lab['cwe_informative']].copy()
        y = sub['cwe_main'].map(cwe_family)
    else:
        raise ValueError(task)
    return sub, y


def group_split(y, groups, test_fraction=0.20):
    """Découpe apprentissage / test stratifiée ET par groupes (aucun groupe sur les deux côtés)."""
    n = int(round(1 / test_fraction))
    sgkf = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=RS)
    train_idx, test_idx = next(sgkf.split(np.zeros(len(y)), y, groups))
    return train_idx, test_idx


# ───────────────────────── Modèles ─────────────────────────
def tfidf():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, stop_words='english',
                           sublinear_tf=True, max_features=5000)


def get_models():
    """Baseline + 4 modèles. Même pré-traitement pour tous : TF-IDF sur la description."""
    return {
        'Baseline (classe majoritaire)': DummyClassifier(strategy='prior'),
        'Régression logistique': LogisticRegression(max_iter=3000, class_weight='balanced', C=3),
        'SVM linéaire': LinearSVC(class_weight='balanced', C=0.5),
        'Naive Bayes (Complement)': ComplementNB(alpha=0.3),
        'Forêt aléatoire': RandomForestClassifier(n_estimators=300, class_weight='balanced_subsample',
                                                  random_state=RS, n_jobs=-1),
    }


def make_pipe(model):
    return Pipeline([('tfidf', tfidf()), ('clf', model)])


def with_probabilities(name, model):
    """Le SVM n'a pas de probabilités : on le calibre pour l'export (les autres sont inchangés)."""
    if name.startswith('SVM'):
        return CalibratedClassifierCV(LinearSVC(class_weight='balanced', C=0.5), cv=3)
    return model


# ───────────────────────── Évaluation ─────────────────────────
def cv_compare(X, y, groups, scoring, n_splits=5):
    """Compare tous les modèles par validation croisée stratifiée par groupes."""
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=RS)
    rows = {}
    for name, model in get_models().items():
        r = cross_validate(make_pipe(model), X, y, groups=groups, cv=cv, scoring=scoring, n_jobs=-1)
        row = {}
        for k in scoring:
            row[k] = r[f'test_{k}'].mean()
            row[k + '_std'] = r[f'test_{k}'].std()
        rows[name] = row
    return pd.DataFrame(rows).T


def score_of(pipe, X):
    """Score continu pour la classe positive (binaire) : probabilité ou fonction de décision."""
    if hasattr(pipe, 'predict_proba'):
        return pipe.predict_proba(X)[:, 1]
    return pipe.decision_function(X)


def bootstrap_ci(metric_fn, groups, n_boot=1000, alpha=0.05):
    """Intervalle de confiance bootstrap en rééchantillonnant les GROUPES (pas les lignes isolées).
    metric_fn(idx) -> valeur de la métrique sur les lignes d'indices idx."""
    rng = np.random.default_rng(RS)
    groups = np.asarray(groups)
    members = {g: np.where(groups == g)[0] for g in np.unique(groups)}
    keys = list(members)
    vals = []
    for _ in range(n_boot):
        picked = rng.choice(len(keys), size=len(keys), replace=True)
        idx = np.concatenate([members[keys[i]] for i in picked])
        try:
            vals.append(metric_fn(idx))
        except ValueError:          # tirage sans une des classes : on l'ignore
            continue
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return metric_fn(np.arange(len(groups))), lo, hi


def fmt_ci(t):
    return f'{t[0]:.3f} [{t[1]:.3f} ; {t[2]:.3f}]'


def binary_metrics_ci(y_true, score, pred, groups, n_boot=1000):
    """Rappel, précision, ROC-AUC, PR-AUC et exactitude équilibrée, chacun avec son IC 95 %."""
    y_true = np.asarray(y_true); score = np.asarray(score); pred = np.asarray(pred)
    fns = {
        'Rappel': lambda i: recall_score(y_true[i], pred[i], zero_division=0),
        'Précision': lambda i: precision_score(y_true[i], pred[i], zero_division=0),
        'Exactitude équilibrée': lambda i: balanced_accuracy_score(y_true[i], pred[i]),
        'ROC-AUC': lambda i: roc_auc_score(y_true[i], score[i]),
        'PR-AUC': lambda i: average_precision_score(y_true[i], score[i]),
    }
    return pd.Series({k: fmt_ci(bootstrap_ci(f, groups, n_boot)) for k, f in fns.items()})


def multiclass_metrics_ci(y_true, pred, groups, n_boot=1000):
    y_true = np.asarray(y_true); pred = np.asarray(pred)
    fns = {
        'F1 macro': lambda i: f1_score(y_true[i], pred[i], average='macro', zero_division=0),
        'Exactitude équilibrée': lambda i: balanced_accuracy_score(y_true[i], pred[i]),
    }
    return pd.Series({k: fmt_ci(bootstrap_ci(f, groups, n_boot)) for k, f in fns.items()})


def temporal_split(sub):
    """Apprentissage : publiées avant CUTOFF_DATE ; test : publiées à partir de CUTOFF_DATE."""
    before = (sub['pub_date'] < pd.Timestamp(CUTOFF_DATE)).values
    return np.where(before)[0], np.where(~before)[0]


# ───────────────────────── Sauvegardes ─────────────────────────
def ensure_dirs():
    for d in ['models', 'resultats', 'fiches_modeles', 'figures_ml']:
        Path(d).mkdir(exist_ok=True)


def pretty_table(res, cols, rename=None):
    """Tableau 'moyenne ± écart-type' prêt à afficher."""
    rename = rename or {}
    return pd.DataFrame({rename.get(c, c): [f"{res.loc[m, c]:.3f} ± {res.loc[m, c + '_std']:.3f}" for m in res.index]
                         for c in cols}, index=res.index)


def md_table(df):
    """DataFrame -> tableau Markdown (sans dépendre du paquet 'tabulate')."""
    df = df.copy()
    head = '| ' + ' | '.join([''] + [str(c) for c in df.columns]) + ' |'
    sep = '|' + '---|' * (len(df.columns) + 1)
    rows = ['| ' + ' | '.join([str(i)] + [str(v) for v in r]) + ' |' for i, r in zip(df.index, df.values)]
    return '\n'.join([head, sep] + rows)
