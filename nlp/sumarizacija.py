import math

import networkx as nx

from .morfologija import STOP_RECI, podeli_na_recenice, stem, tokenizuj


def _reci(recenica):
    return {stem(t) for t in tokenizuj(recenica) if t not in STOP_RECI}


def slicnost(a, b):
    zajednicke = len(a & b)
    if zajednicke == 0 or len(a) < 2 or len(b) < 2:
        return 0.0
    return zajednicke / (math.log(len(a)) + math.log(len(b)))


def textrank(tekst, broj_recenica=2):
    recenice = podeli_na_recenice(tekst)
    if len(recenice) <= broj_recenica:
        return recenice

    skupovi = [_reci(r) for r in recenice]
    graf = nx.Graph()
    graf.add_nodes_from(range(len(recenice)))
    for i in range(len(recenice)):
        for j in range(i + 1, len(recenice)):
            s = slicnost(skupovi[i], skupovi[j])
            if s > 0:
                graf.add_edge(i, j, weight=s)

    rang = nx.pagerank(graf, weight="weight")
    najbolje = sorted(rang, key=rang.get, reverse=True)[:broj_recenica]
    return [recenice[i] for i in sorted(najbolje)]
