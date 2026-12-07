import math
from collections import Counter

from .morfologija import podeli_na_recenice, tokenizuj

POCETAK, KRAJ, NEPOZNATA = "<s>", "</s>", "<UNK>"


class BigramModel:
    def fit(self, tekstovi):
        recenice = [tokenizuj(r) for t in tekstovi for r in podeli_na_recenice(t)]
        self.recnik = {w for r in recenice for w in r} | {KRAJ, NEPOZNATA}
        self.unigrami = Counter()
        self.bigrami = Counter()
        for r in recenice:
            r = [POCETAK] + r + [KRAJ]
            self.unigrami.update(r)
            self.bigrami.update(zip(r, r[1:]))
        self.V = len(self.recnik)
        return self

    def _zameni_nepoznate(self, reci):
        return [w if w in self.recnik else NEPOZNATA for w in reci]

    def verovatnoca(self, prethodna, rec):
        """P(rec | prethodna) sa dodaj-1 zaglađivanjem."""
        return (self.bigrami[(prethodna, rec)] + 1) / (self.unigrami[prethodna] + self.V)

    def perpleksija(self, tekst):
        """PP = exp(-1/N * sum log P). Manja perpleksija = model bolje 'očekuje' tekst."""
        log_suma, N = 0.0, 0
        for recenica in podeli_na_recenice(tekst):
            r = [POCETAK] + self._zameni_nepoznate(tokenizuj(recenica)) + [KRAJ]
            for prethodna, rec in zip(r, r[1:]):
                log_suma += math.log(self.verovatnoca(prethodna, rec))
                N += 1
        return math.exp(-log_suma / N) if N else float("inf")

    def predlozi_sledecu(self, rec, n=5):
        """Najverovatnije reči posle date reči (kao autocomplete)."""
        rec = rec.lower()
        kandidati = [(b, c) for (a, b), c in self.bigrami.items() if a == rec and b != KRAJ]
        kandidati.sort(key=lambda x: -x[1])
        return [(b, round(self.verovatnoca(rec, b), 4)) for b, _ in kandidati[:n]]
