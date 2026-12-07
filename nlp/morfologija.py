import re

CIR_LAT = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "ђ": "đ", "е": "e", "ж": "ž",
    "з": "z", "и": "i", "ј": "j", "к": "k", "л": "l", "љ": "lj", "м": "m", "н": "n",
    "њ": "nj", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "ћ": "ć", "у": "u",
    "ф": "f", "х": "h", "ц": "c", "ч": "č", "џ": "dž", "ш": "š",
}


def normalizuj(tekst):
    """Prebacuje tekst u mala slova i ćirilicu u latinicu."""
    tekst = tekst.lower()
    return "".join(CIR_LAT.get(slovo, slovo) for slovo in tekst)

TOKEN_REGEX = re.compile(r"[\w#+.]+(?:-\w+)*")

def tokenizuj(tekst):
    """Deli tekst na reči (tokene)."""
    tokeni = TOKEN_REGEX.findall(normalizuj(tekst))
    tokeni = [t.rstrip(".") for t in tokeni]
    return [t for t in tokeni if t]


def podeli_na_recenice(tekst):
    """Rečenica se završava sa . ! ili ? iza kojih ide razmak."""
    recenice = re.split(r"(?<=[.!?])\s+", tekst.strip())
    return [r for r in recenice if r]

STOP_RECI = {
    "i", "u", "na", "je", "sa", "za", "od", "do", "se", "da", "su", "ili", "a",
    "kao", "koji", "koja", "koje", "biti", "će", "smo", "ste", "sam", "iz", "o",
    "po", "pri", "kod", "ka", "uz", "nam", "vam", "naš", "naše", "mi", "vi",
}

NASTAVCI = sorted([
    "ovima", "evima", "ama", "ima", "om", "em", "og", "eg", "oj", "ih", "im",
    "ove", "eve", "ova", "eva", "ski", "ska", "sko", "nog", "nom", "nim",
    "a", "e", "i", "o", "u",
], key=len, reverse=True)


def stem(rec):
    """Odseca najduži nastavak, ali tako da ostane bar 3 slova osnove."""
    for nastavak in NASTAVCI:
        if rec.endswith(nastavak) and len(rec) - len(nastavak) >= 3:
            return rec[: -len(nastavak)]
    return rec


def predobrada(tekst):
    """Tokenizacija + izbacivanje stop reči + stemovanje. Koristi se za klasifikaciju."""
    return [stem(t) for t in tokenizuj(tekst) if t not in STOP_RECI]

PLATA_REGEX = re.compile(
    r"(?:od\s+)?(\d[\d.]*)\s*(?:-|do)\s*(\d[\d.]*)\s*(eur|€|rsd|din)", re.IGNORECASE
)

ISKUSTVO_REGEX = re.compile(r"(\d+)\+?\s*(?:godin\w*|years?)", re.IGNORECASE)


def izdvoj_platu(tekst):
    m = PLATA_REGEX.search(tekst)
    if not m:
        return None
    od = int(m.group(1).replace(".", ""))
    do = int(m.group(2).replace(".", ""))
    valuta = "EUR" if m.group(3).lower() in ("eur", "€") else "RSD"
    return {"od": od, "do": do, "valuta": valuta}


def izdvoj_iskustvo(tekst):
    m = ISKUSTVO_REGEX.search(tekst)
    return int(m.group(1)) if m else None

def levenshtein(a, b):
    """Minimalan broj umetanja, brisanja i zamena da se a pretvori u b (dinamičko programiranje)."""
    d = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        d[i][0] = i
    for j in range(len(b) + 1):
        d[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cena = 0 if a[i - 1] == b[j - 1] else 1
            d[i][j] = min(
                d[i - 1][j] + 1,        
                d[i][j - 1] + 1,         
                d[i - 1][j - 1] + cena,  
            )
    return d[len(a)][len(b)]


def ispravi_rec(rec, recnik, max_rastojanje=2):
    """Ako reč nije u rečniku, vraća najbližu reč iz rečnika (ako je dovoljno blizu).
    Kratke reči ne ispravljamo, a kandidat mora da počinje istim slovom,
    inače bi npr. "baza" postala "java"."""
    if rec in recnik or len(rec) < 5:
        return rec
    kandidati = [r for r in recnik if r[0] == rec[0]]
    if not kandidati:
        return rec
    najbliza = min(kandidati, key=lambda r: levenshtein(rec, r))
    return najbliza if levenshtein(rec, najbliza) <= max_rastojanje else rec
