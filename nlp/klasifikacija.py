from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import cross_val_predict
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from .morfologija import predobrada

KLASIFIKATORI = {
    "Naive Bayes": MultinomialNB,
    "SVM": LinearSVC,
}


def napravi_model(ime):
    vektorizator = TfidfVectorizer(tokenizer=predobrada, lowercase=False, token_pattern=None)
    return make_pipeline(vektorizator, KLASIFIKATORI[ime]())


def tekst_oglasa(df):
    return (df["naslov"] + ". " + df["tekst"]).tolist()


def evaluiraj(df, kolona, folds=4):
    """Unakrsna validacija: svaki oglas se predviđa modelom koji ga nije video pri treniranju."""
    X, y = tekst_oglasa(df), df[kolona].tolist()
    rezultati = {}
    for ime in KLASIFIKATORI:
        predikcije = cross_val_predict(napravi_model(ime), X, y, cv=folds)
        rezultati[ime] = {
            "tačnost": round(accuracy_score(y, predikcije), 3),
            "makro F1": round(f1_score(y, predikcije, average="macro"), 3),
        }
    return rezultati


def treniraj(df, kolona, ime="SVM"):
    return napravi_model(ime).fit(tekst_oglasa(df), df[kolona].tolist())
