"""
Konfuzione matrice za SVM klasifikator (oblast oglasa i nivo pozicije).

Pokretanje (iz glavnog foldera projekta, sa aktivnim venv-om):
    python konfuziona_matrica.py

Rezultat: slika konfuziona_matrica.png u glavnom folderu projekta.

Koristi isti model i istu unakrsnu validaciju u 4 dela kao stranica
"Evaluacija modela" u aplikaciji, pa se brojevi slažu sa tačnošću tamo.
"""
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import cross_val_predict

from nlp.klasifikacija import napravi_model, tekst_oglasa

ZADACI = [
    ("oblast", ["backend", "frontend", "data", "qa"], "Oblast oglasa"),
    ("nivo", ["junior", "medior", "senior"], "Nivo pozicije"),
]

df = pd.read_csv("data/oglasi.csv")
fig, ose = plt.subplots(1, 2, figsize=(9, 3.8))

for osa, (kolona, klase, naslov) in zip(ose, ZADACI):
    # svaki oglas predviđa model koji ga nije video pri treniranju (unakrsna validacija u 4 dela)
    predikcije = cross_val_predict(napravi_model("SVM"), tekst_oglasa(df), df[kolona], cv=4)
    # redovi = stvarna klasa, kolone = predviđena klasa
    matrica = confusion_matrix(df[kolona], predikcije, labels=klase)

    tacno = matrica.trace()
    print(f"{naslov}: tačno {tacno} od {len(df)} ({tacno / len(df):.1%})")
    print(pd.DataFrame(matrica, index=klase, columns=klase), "\n")

    osa.imshow(matrica, cmap="Blues")
    for i in range(len(klase)):
        for j in range(len(klase)):
            boja = "white" if matrica[i, j] > matrica.max() / 2 else "black"
            osa.text(j, i, matrica[i, j], ha="center", va="center", color=boja)
    osa.set_xticks(range(len(klase)), klase)
    osa.set_yticks(range(len(klase)), klase)
    osa.set_xlabel("Predviđena klasa")
    osa.set_ylabel("Stvarna klasa")
    osa.set_title(naslov)

plt.tight_layout()
plt.savefig("konfuziona_matrica.png", dpi=200)
print("Sačuvano: konfuziona_matrica.png")
