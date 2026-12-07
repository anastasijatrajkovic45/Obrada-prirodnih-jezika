import re

from .morfologija import (
    ispravi_rec, izdvoj_iskustvo, izdvoj_platu, podeli_na_recenice, stem, tokenizuj,
)
from .recnik import OBLIK_U_TEHNOLOGIJU, TEHNOLOGIJE
from .sintaksa import parsiraj

GRADOVI = ["Beograd", "Novi Sad", "Niš", "Kragujevac", "Subotica", "Čačak", "Kraljevo"]

POZELJNO = ("poželjn", "prednost", "plus")
NACIN_RADA = {
    "remote": r"rad od kuće|remote|na daljinu",
    "hibridno": r"hibrid",
}


def pronadji_tehnologije(recenica):
    reci = tokenizuj(recenica)
    reci = [ispravi_rec(r, OBLIK_U_TEHNOLOGIJU.keys()) for r in reci]
    nadjene = []
    for r in reci:
        naziv = OBLIK_U_TEHNOLOGIJU.get(r)
        if naziv and naziv not in nadjene:
            nadjene.append(naziv)
    return nadjene


def izdvoj_informacije(tekst):
    """Popunjava šablon oglasa (template filling)."""
    obavezne, pozeljne = [], []
    for recenica in podeli_na_recenice(tekst):
        tehnologije = pronadji_tehnologije(recenica)
        stablo = parsiraj(recenica)
        if stablo:
            je_pozeljno = stablo["zahtev"] == "poželjno"
        else:
            je_pozeljno = any(k in recenica.lower() for k in POZELJNO)
        cilj = pozeljne if je_pozeljno else obavezne
        cilj.extend(t for t in tehnologije if t not in obavezne + pozeljne)

    nacin_rada = "u kancelariji"
    for naziv, obrazac in NACIN_RADA.items():
        if re.search(obrazac, tekst, re.IGNORECASE):
            nacin_rada = naziv

    return {
        "gradovi": [g for g in GRADOVI if g.lower() in tekst.lower()],
        "obavezne_tehnologije": obavezne,
        "pozeljne_tehnologije": pozeljne,
        "iskustvo_godina": izdvoj_iskustvo(tekst),
        "plata": izdvoj_platu(tekst),
        "nacin_rada": nacin_rada,
    }

POZITIVNE = {stem(r) for r in [
    "fleksibilno", "prijatnom", "prijatnu", "mentorstvo", "edukacije", "obuku", "napredovanja",
    "odlični", "konkurentnu", "bonuse", "osiguranje", "zanimljivim", "stabilan", "stabilnoj",
    "plaćenu", "plaćene", "dobre", "timske",
]}
NEGATIVNE = {stem(r) for r in [
    "prekovremeni", "stres", "pritisak", "hitno", "obavezno", "strogo", "dinamično",
]}


def ton_oglasa(tekst):
    """Skor = (broj pozitivnih - broj negativnih) / broj reči sa sentimentom."""
    osnove = [stem(t) for t in tokenizuj(tekst)]
    poz = [o for o in osnove if o in POZITIVNE]
    neg = [o for o in osnove if o in NEGATIVNE]
    ukupno = len(poz) + len(neg)
    skor = (len(poz) - len(neg)) / ukupno if ukupno else 0.0
    oznaka = "pozitivan" if skor > 0.2 else "negativan" if skor < -0.2 else "neutralan"
    return {"skor": round(skor, 2), "ton": oznaka, "pozitivne": poz, "negativne": neg}
