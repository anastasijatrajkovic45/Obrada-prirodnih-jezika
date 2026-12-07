import numpy as np
from gensim.models import Word2Vec
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import cross_val_predict

from .morfologija import STOP_RECI, podeli_na_recenice, tokenizuj
from .recnik import OBLIK_U_TEHNOLOGIJU


def pripremi_reci(recenica):
    """Tokenizacija, bez stop reči. Svi oblici jedne tehnologije ("reacta", "reactom")
    postaju jedna reč ("react"), da bi model video dovoljno primera za nju."""
    reci = []
    for t in tokenizuj(recenica):
        if t in STOP_RECI:
            continue
        reci.append(OBLIK_U_TEHNOLOGIJU[t].lower() if t in OBLIK_U_TEHNOLOGIJU else t)
    return reci


def recenice_za_ucenje(tekstovi):
    """Word2Vec uči iz rečenica: lista rečenica, svaka rečenica je lista reči."""
    return [pripremi_reci(r) for tekst in tekstovi for r in podeli_na_recenice(tekst)]


def treniraj_word2vec(tekstovi):
    return Word2Vec(
        recenice_za_ucenje(tekstovi),
        vector_size=50,  # dužina vektora svake reči
        window=3,        # koliko reči levo i desno gledamo kao "komšije"
        min_count=2,     # reči koje se javljaju samo jednom ignorišemo
        sg=1,            # skip-gram: iz reči predviđamo njene komšije
        epochs=200,      # malo podataka -> više prolaza kroz tekst
        seed=42,
        workers=1,       # jedna nit, da rezultat bude isti pri svakom pokretanju
    )


def slicne_reci(model, rec, n=5):
    rec = rec.lower()
    if rec not in model.wv.key_to_index:
        return []
    return [(r, round(float(s), 3)) for r, s in model.wv.most_similar(rec, topn=n)]


def vektor_oglasa(model, tekst):
    """Oglas predstavljamo kao prosek vektora svih njegovih reči koje model zna."""
    reci = [t for t in pripremi_reci(tekst) if t in model.wv.key_to_index]
    if not reci:
        return np.zeros(model.vector_size)
    return np.mean([model.wv[t] for t in reci], axis=0)


def evaluiraj_word2vec(df, kolona, model, folds=4):
    """Klasifikacija sa Word2Vec vektorima (logistička regresija), unakrsna validacija."""
    X = np.array([vektor_oglasa(model, n + ". " + t) for n, t in zip(df["naslov"], df["tekst"])])
    y = df[kolona].tolist()
    predikcije = cross_val_predict(LogisticRegression(max_iter=1000), X, y, cv=folds)
    return {
        "tačnost": round(accuracy_score(y, predikcije), 3),
        "makro F1": round(f1_score(y, predikcije, average="macro"), 3),
    }
