from .recnik import OBLIK_U_TEHNOLOGIJU
from .morfologija import ispravi_rec, stem, tokenizuj

RECNIK_ETIKETA = {
    "MOD_OB": ["potrebno", "neophodno", "obavezno", "potrebna", "potrebn"],
    "MOD_POZ": ["poželjno", "poželjna", "poželjn"],
    "AUX": ["je", "su"],
    "N": ["poznavanje", "poznavanja", "iskustvo", "iskustva", "znanje", "znanja",
          "razumevanje", "osnove", "osnova"],
    "ADJ": ["osnovno", "dobro", "odlično", "napredno", "solidno", "minimum", "bar"],
    "P": ["sa", "u", "iz"],
    "CONJ": ["i", "ili"],
    "GOD": ["godine", "godina", "godinu"],
    "TIP": ["framework", "frameworka", "frameworkom", "jezik", "jezika", "jezikom",
            "baza", "baze", "bazom", "bazama", "podataka", "alat", "alata", "alatom",
            "alatima", "platforma", "platforme", "platformom", "biblioteka",
            "bibliotekom", "tehnologijom", "servisima", "boot-om", "boot", "server", "bi"],
}
REC_U_ETIKETU = {rec: etiketa for etiketa, reci in RECNIK_ETIKETA.items() for rec in reci}


def etiketiraj(recenica):
    """Vraća listu parova (reč, etiketa). Nepoznate reči dobijaju etiketu '?'."""
    rezultat = []
    for rec in tokenizuj(recenica):
        if rec in REC_U_ETIKETU:
            etiketa = REC_U_ETIKETU[rec]
        elif rec.isdigit():
            etiketa = "NUM"
        elif ispravi_rec(rec, OBLIK_U_TEHNOLOGIJU.keys()) in OBLIK_U_TEHNOLOGIJU:
            etiketa = "TEH"
        elif stem(rec) in REC_U_ETIKETU:
            etiketa = REC_U_ETIKETU[stem(rec)]
        else:
            etiketa = "?"
        rezultat.append((rec, etiketa))
    return rezultat


BINARNA_PRAVILA = [            
    ("S", "MA", "NP"),         
    ("S", "MA", "VNP"),        
    ("MA", "MOD", "Aux"),
    ("VNP", "VREME", "NP"),
    ("VREME", "Num", "God"),
    ("VREME", "Adj", "VREME"),    
    ("NP", "Adj", "NP"),
    ("NP", "Nn", "TEHS"),
    ("NP", "Nn", "PP"),
    ("NP", "NP", "KNP"),       
    ("KNP", "Conj", "NP"),
    ("PP", "Prep", "TEHS"),
    ("TEHS", "TEHS", "Tip"),
    ("TEHS", "TEHS", "KT"),    
    ("KT", "Conj", "TEHS"),
    ("TEHS", "TEHS", "TEHS"),  
]

LEKSICKA_PRAVILA = {          
    "MOD_OB": ["MOD"], "MOD_POZ": ["MOD"], "AUX": ["Aux"],
    "N": ["Nn", "NP"],          
    "ADJ": ["Adj"], "P": ["Prep"], "CONJ": ["Conj"], "NUM": ["Num"],
    "GOD": ["God"], "TEH": ["TEHS"], "TIP": ["Tip"],
}


def cky(etikete):
    """
    CKY algoritam. tabela[i][j] sadrži sve simbole koji mogu da pokriju
    reči od pozicije i do pozicije j (trougaona matrica n x n).
    Za svaki simbol pamtimo i 'odakle je došao' da bismo posle napravili stablo.
    """
    n = len(etikete)
    tabela = [[{} for _ in range(n)] for _ in range(n)]

    for i, etiketa in enumerate(etikete):
        for simbol in LEKSICKA_PRAVILA.get(etiketa, []):
            tabela[i][i][simbol] = ("reč", i)

    for duzina in range(2, n + 1):
        for i in range(n - duzina + 1):
            j = i + duzina - 1
            for k in range(i, j):  
                for A, B, C in BINARNA_PRAVILA:
                    if B in tabela[i][k] and C in tabela[k + 1][j] and A not in tabela[i][j]:
                        tabela[i][j][A] = (B, C, k)
    return tabela


def napravi_stablo(tabela, reci, simbol, i, j):
    """Pravi stablo u obliku zagrada: (S (MA (MOD potrebno) (Aux je)) ...)."""
    zapis = tabela[i][j][simbol]
    if zapis[0] == "reč":
        return f"({simbol} {reci[i]})"
    B, C, k = zapis
    levo = napravi_stablo(tabela, reci, B, i, k)
    desno = napravi_stablo(tabela, reci, C, k + 1, j)
    return f"({simbol} {levo} {desno})"


def parsiraj(recenica):
    """
    Vraća rečnik sa etiketama, stablom i vrstom zahteva,
    ili None ako rečenica ne odgovara gramatici.
    """
    oznacene = etiketiraj(recenica)
    if not oznacene:
        return None
    reci = [r for r, _ in oznacene]
    etikete = [e for _, e in oznacene]

    tabela = cky(etikete)
    n = len(reci)
    if "S" not in tabela[0][n - 1]:
        return None

    return {
        "etikete": oznacene,
        "stablo": napravi_stablo(tabela, reci, "S", 0, n - 1),
        "zahtev": "poželjno" if etikete[0] == "MOD_POZ" else "obavezno",
        "tehnologije": [r for r, e in oznacene if e == "TEH"],
    }
