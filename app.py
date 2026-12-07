import html
import math
import re
from collections import Counter

import pandas as pd
import streamlit as st

from nlp.ekstrakcija import izdvoj_informacije, ton_oglasa
from nlp.klasifikacija import evaluiraj, treniraj
from nlp.morfologija import podeli_na_recenice, predobrada, tokenizuj
from nlp.ngram import BigramModel
from nlp.recnik import OBLIK_U_TEHNOLOGIJU
from nlp.sintaksa import etiketiraj, parsiraj
from nlp.sumarizacija import textrank

try:
    from nlp.embeddings import evaluiraj_word2vec, slicne_reci, treniraj_word2vec
    IMA_GENSIM = True
except ImportError:
    IMA_GENSIM = False

st.set_page_config(page_title="Analiza IT oglasa", layout="wide")

BOJE_OBLASTI = {"backend": "#6E56CF", "frontend": "#0E9384", "data": "#DC6803", "qa": "#D9366F"}

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700;12..96,800&family=Onest:wght@400;500;600&display=swap');
@import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@24,500,1,0');

/* ---------- osnovno ---------- */
html, body, .stApp, p, li, label, input, textarea, button, td, th,
[data-testid="stMarkdownContainer"] { font-family: 'Onest', sans-serif !important; }
.ikona { font-family: 'Material Symbols Rounded' !important; font-weight: normal; font-style: normal;
         line-height: 1; display: inline-block; -webkit-font-smoothing: antialiased; }
.stApp { background: #F4F5F7; }
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li { font-size: 1.1rem; line-height: 1.7; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"], footer, #MainMenu { visibility: hidden; }
.block-container { max-width: 1600px; padding: 2rem 2.5rem 2rem 2.5rem; }

/* ---------- naslovi ---------- */
h1, h2, h3, [data-testid="stMetricValue"] { font-family: 'Bricolage Grotesque', sans-serif !important; }
h3 { font-size: 1.45rem !important; font-weight: 700 !important; letter-spacing: -0.015em; color: #141A24; margin-top: 1.2rem !important; }
.zaglavlje { display: flex; align-items: center; gap: 1.1rem; margin-bottom: 0.6rem; }
.zaglavlje .plocica { width: 52px; height: 52px; border-radius: 18px; display: flex; align-items: center;
                      justify-content: center; background: #2F5BEA; color: #FFFFFF; flex-shrink: 0; }
.zaglavlje .plocica .ikona { font-size: 28px; }
.zaglavlje .naslov { font-family: 'Bricolage Grotesque', sans-serif; font-size: 2.4rem; font-weight: 800;
                     letter-spacing: -0.035em; line-height: 1.05; color: #141A24; }
.opis { color: #5B6475; font-size: 1.2rem !important; line-height: 1.6; max-width: 70ch; margin: 0.2rem 0 1.4rem 0; }
.tiho { color: #5B6475; font-size: 1rem !important; }

/* ---------- tamni bočni meni ---------- */
[data-testid="stSidebar"] { background: #141A24; }
[data-testid="stSidebar"] * { color: #C9CFDA; }
[data-testid="stSidebar"] .logo { font-family: 'Bricolage Grotesque', sans-serif; font-size: 1.7rem; font-weight: 800;
    letter-spacing: -0.02em; color: #FFFFFF !important; line-height: 1.1; margin-top: 0.5rem; }
[data-testid="stSidebar"] .logo-pod { color: #8A93A5 !important; margin: 0.4rem 0 1.8rem 0; font-size: 0.98rem; }
[data-testid="stSidebar"] [role="radiogroup"] { gap: 0.25rem; }
[data-testid="stSidebar"] [role="radiogroup"] label { padding: 0.7rem 0.9rem; border-radius: 12px; width: 100%; cursor: pointer; }
[data-testid="stSidebar"] [role="radiogroup"] label p { font-size: 1.08rem !important; font-weight: 500; }
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background: #1F2733; }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { background: #2F5BEA; }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) * { color: #FFFFFF !important; font-weight: 600; }
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child,
[data-testid="stSidebar"] [role="radiogroup"] label > div:has(> input[type="radio"]),
[data-testid="stSidebar"] [data-baseweb="radio"] > div:first-child:not(:last-child) { display: none !important; }

/* ---------- unos i dugmad ---------- */
[data-testid="stWidgetLabel"] p { font-size: 1rem !important; font-weight: 600; color: #141A24; }
textarea, input { border-radius: 12px !important; font-size: 1.08rem !important; }
textarea { line-height: 1.65 !important; }
.stButton button { border-radius: 12px; font-weight: 600; font-size: 1.08rem; padding: 0.7rem 1.6rem; }
.stButton button[kind="primary"] { background: #2F5BEA; border-color: #2F5BEA; }
.stButton button[kind="primary"]:hover { background: #2449C8; border-color: #2449C8; }

/* ---------- pločice sa brojkama ---------- */
[data-testid="stMetric"] { background: #FFFFFF; border: 1px solid #E3E6EC; border-radius: 16px; padding: 1.1rem 1.3rem; }
[data-testid="stMetricLabel"] p { color: #5B6475; font-size: 0.95rem !important; }
[data-testid="stMetricValue"] { font-size: 1.9rem !important; font-weight: 700; color: #141A24; letter-spacing: -0.02em; }
.kartica { background: #FFFFFF; border: 1px solid #E3E6EC; border-radius: 16px; padding: 1.1rem 1.3rem; height: 100%; }
.kartica .k { color: #5B6475; font-size: 0.95rem; display: flex; align-items: center; gap: 0.4rem; }
.kartica .k .ikona { font-size: 20px; color: #2F5BEA; }
.kartica .v { font-family: 'Bricolage Grotesque', sans-serif; font-size: 1.45rem; font-weight: 700;
              letter-spacing: -0.02em; color: #141A24; margin-top: 0.3rem; }
.mreza { display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.8rem; margin: 1rem 0 1rem 0; }
@media (max-width: 700px) { .mreza { grid-template-columns: 1fr 1fr; } }

/* skala nivoa: junior / medior / senior */
.skala { display: flex; gap: 6px; margin-top: 0.7rem; }
.skala span { flex: 1; height: 10px; border-radius: 5px; background: #E4E7EC; }
.skala span.da { background: #2F5BEA; }

/* ---------- expander i tabele ---------- */
[data-testid="stExpander"] { background: #FFFFFF; border: 1px solid #E3E6EC; border-radius: 14px; }
[data-testid="stExpander"] summary p { font-size: 1.05rem !important; font-weight: 600; }

/* ---------- oglas kao papir obeležen markerom ---------- */
.papir { background: #FFFFFF; border: 1px solid #E3E6EC; border-radius: 16px; padding: 1.8rem 2rem;
         font-size: 1.08rem; line-height: 1.85; color: #141A24; }
mark.obavezno { background: linear-gradient(transparent 42%, #BFCEFF 42%); color: inherit; padding: 0 2px; border-radius: 2px; }
mark.pozeljno { background: linear-gradient(transparent 42%, #FFDB6E 42%); color: inherit; padding: 0 2px; border-radius: 2px; }
.legenda { font-size: 0.98rem; color: #5B6475; margin-top: 0.8rem; }
.legenda mark { margin-right: 1.2rem; }

/* ---------- sažetak ---------- */
.istaknuto { font-family: 'Bricolage Grotesque', sans-serif; font-size: 1.45rem; font-weight: 500;
             line-height: 1.45; letter-spacing: -0.01em; color: #141A24; }

/* ---------- čipovi tehnologija ---------- */
.cipovi { display: flex; flex-wrap: wrap; gap: 0.4rem; }
.cip { font-size: 0.88rem; font-weight: 500; padding: 0.25rem 0.65rem; border-radius: 999px;
       background: #EEF2FF; color: #2449C8; }
.cip.pozeljan { background: #FFF6D6; color: #8A5A00; }

/* ---------- kartice oglasa ---------- */
.oglasi { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; }
@media (max-width: 700px) { .oglasi { grid-template-columns: 1fr; } }
.oglas { background: #FFFFFF; border: 1px solid #E3E6EC; border-radius: 16px; padding: 1.2rem 1.3rem;
         border-top: 6px solid var(--boja); }
.oglas .oznaka { font-size: 0.85rem; font-weight: 600; color: var(--boja); }
.oglas .naslov { font-family: 'Bricolage Grotesque', sans-serif; font-size: 1.3rem; font-weight: 700;
                 letter-spacing: -0.01em; color: #141A24; margin: 0.2rem 0; line-height: 1.2; }
.oglas .meta { color: #5B6475; font-size: 0.95rem; margin-bottom: 0.8rem; display: flex; align-items: center; gap: 0.3rem; }
.oglas .meta .ikona { font-size: 18px; }

/* raspodela oblasti */
.raspodela { display: flex; height: 18px; border-radius: 9px; overflow: hidden; margin: 0.6rem 0 0.7rem 0; }
.raspodela-legenda { display: flex; flex-wrap: wrap; gap: 1.2rem; font-size: 0.98rem; color: #5B6475; }
.raspodela-legenda i { display: inline-block; width: 12px; height: 12px; border-radius: 4px; margin-right: 0.4rem; vertical-align: -1px; }

/* ---------- etikete reči ---------- */
.reci { display: flex; flex-wrap: wrap; gap: 0.6rem; margin: 0.6rem 0 1.2rem 0; }
.rec { background: #FFFFFF; border: 1px solid #E3E6EC; border-radius: 12px; padding: 0.55rem 0.9rem; text-align: center; font-size: 1.1rem; }
.rec .t { font-size: 0.78rem; color: #2F5BEA; font-weight: 600; margin-top: 0.15rem; }
.rec.nepoznata { border-style: dashed; background: transparent; }
.rec.nepoznata .t { color: #B42318; }

/* ---------- trake ---------- */
.traka { display: grid; grid-template-columns: 10rem 1fr 4rem; align-items: center; gap: 1rem; margin: 0.55rem 0; font-size: 1.08rem; }
.traka .pozadina { background: #E4E7EC; height: 12px; border-radius: 6px; }
.traka .puna { background: #2F5BEA; height: 12px; border-radius: 6px; }
.traka .broj { color: #5B6475; font-size: 0.98rem; text-align: right; font-variant-numeric: tabular-nums; }

</style>
""", unsafe_allow_html=True)


def html_blok(sadrzaj):
    st.markdown(sadrzaj, unsafe_allow_html=True)


def tiho(tekst):
    html_blok(f'<p class="tiho">{tekst}</p>')


def ikona(ime):
    return f'<span class="ikona">{ime}</span>'


def naslov_stranice(naslov, opis, ime_ikone):
    html_blok(
        f'<div class="zaglavlje"><div class="plocica">{ikona(ime_ikone)}</div>'
        f'<div class="naslov">{naslov}</div></div><p class="opis">{opis}</p>'
    )


def kartica(naziv, vrednost, ime_ikone, dodatak=""):
    return (f'<div class="kartica"><div class="k">{ikona(ime_ikone)}{naziv}</div>'
            f'<div class="v">{html.escape(str(vrednost))}</div>{dodatak}</div>')


def skala_nivoa(nivo):
    koraci = {"junior": 1, "medior": 2, "senior": 3}.get(nivo, 0)
    return '<div class="skala">' + "".join(
        f'<span class="{"da" if i < koraci else ""}"></span>' for i in range(3)) + "</div>"


def cipovi(obavezne, pozeljne=()):
    return '<div class="cipovi">' + "".join(
        [f'<span class="cip">{html.escape(t)}</span>' for t in obavezne]
        + [f'<span class="cip pozeljan">{html.escape(t)}</span>' for t in pozeljne]) + "</div>"


# regularni izraz koji pronalazi bilo koji oblik bilo koje tehnologije iz rečnika
TEHNOLOGIJA_REGEX = re.compile(
    r"(?<![\w#+.])("
    + "|".join(re.escape(o) for o in sorted(OBLIK_U_TEHNOLOGIJU, key=len, reverse=True))
    + r")(?![\w#+])",
    re.IGNORECASE,
)


def oznaci_tehnologije(tekst, obavezne, pozeljne):
    """Obeležava tehnologije u tekstu: plavo obavezne, žuto poželjne."""
    delovi, poslednji = [], 0
    for pogodak in TEHNOLOGIJA_REGEX.finditer(tekst):
        naziv = OBLIK_U_TEHNOLOGIJU[pogodak.group(1).lower()]
        klasa = "obavezno" if naziv in obavezne else "pozeljno" if naziv in pozeljne else None
        if klasa:
            delovi.append(html.escape(tekst[poslednji:pogodak.start()]))
            delovi.append(f'<mark class="{klasa}">{html.escape(pogodak.group(1))}</mark>')
            poslednji = pogodak.end()
    delovi.append(html.escape(tekst[poslednji:]))
    return (f'<div class="papir">{"".join(delovi)}</div>'
            '<div class="legenda"><mark class="obavezno">obavezno</mark><mark class="pozeljno">poželjno</mark></div>')


def trake(parovi, maks=None, format_broja="{:.2f}"):
    """Horizontalne trake: [(ime, broj), ...]"""
    maks = maks or max(b for _, b in parovi) or 1
    html_blok("".join(
        f'<div class="traka"><div>{html.escape(str(ime))}</div>'
        f'<div class="pozadina"><div class="puna" style="width:{max(b, 0) / maks * 100:.0f}%"></div></div>'
        f'<div class="broj">{format_broja.format(b)}</div></div>'
        for ime, b in parovi
    ))


def stablo_u_graf(stablo):
    """Pretvara stablo iz zagrada '(S (MA ...) ...)' u Graphviz DOT zapis za crtanje."""
    tokeni = re.findall(r"\(|\)|[^\s()]+", stablo)
    cvorovi, grane, brojac = [], [], [0]

    def citaj(poz):
        oznaka = tokeni[poz + 1]
        moj_id = f"n{brojac[0]}"
        brojac[0] += 1
        cvorovi.append(f'{moj_id} [label="{oznaka}"]')
        poz += 2
        while tokeni[poz] != ")":
            if tokeni[poz] == "(":
                dete_id, poz = citaj(poz)
            else:  # list stabla = reč iz rečenice
                dete_id = f"n{brojac[0]}"
                brojac[0] += 1
                cvorovi.append(f'{dete_id} [label="{tokeni[poz]}", shape=plaintext, '
                               f'fontcolor="#141A24", fontsize=15, style=""]')
                poz += 1
            grane.append(f"{moj_id} -> {dete_id}")
        return moj_id, poz + 1

    citaj(0)
    return (
        'digraph { bgcolor="transparent"; nodesep=0.25; ranksep=0.35; '
        'node [shape=box, style="rounded,filled", fillcolor="#EEF2FF", color="#C7D4FF", '
        'fontcolor="#2449C8", fontname="Helvetica", fontsize=12, height=0.3]; '
        'edge [color="#AEB6C4", arrowhead=none]; '
        + "; ".join(cvorovi + grane) + " }"
    )


def orbita(rec, slicne):
    """Crta traženu reč u centru i slične reči oko nje: što sličnije, to bliže."""
    sirina, visina, cx, cy = 680, 440, 340, 220
    delovi = [f'<svg viewBox="0 0 {sirina} {visina}" width="100%" style="font-family:Onest,sans-serif">']
    for r in (90, 150, 205):
        delovi.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="#E1E5EC" stroke-dasharray="4 6"/>')
    tacke = []
    for i, (druga, s) in enumerate(slicne):
        ugao = -math.pi / 2 + i * 2 * math.pi / len(slicne)
        r = 80 + (1 - max(min(s, 1), 0)) * 140
        x, y = cx + r * math.cos(ugao) * 1.25, cy + r * math.sin(ugao)
        tacke.append((druga, s, x, y))
        delovi.append(f'<line x1="{cx}" y1="{cy}" x2="{x:.0f}" y2="{y:.0f}" stroke="#C7D4FF" stroke-width="{1 + 3 * max(s, 0):.1f}"/>')
    for druga, s, x, y in tacke:
        sirina_mehura = 16 + 9 * len(druga)
        delovi.append(
            f'<rect x="{x - sirina_mehura / 2:.0f}" y="{y - 17:.0f}" width="{sirina_mehura}" height="34" rx="17" '
            f'fill="#FFFFFF" stroke="#C7D4FF"/>'
            f'<text x="{x:.0f}" y="{y + 5:.0f}" text-anchor="middle" font-size="15" fill="#141A24">{html.escape(druga)}</text>'
            f'<text x="{x:.0f}" y="{y + 32:.0f}" text-anchor="middle" font-size="12" fill="#5B6475">{s:.2f}</text>'
        )
    sirina_centra = 40 + 13 * len(rec)
    delovi.append(
        f'<rect x="{cx - sirina_centra / 2:.0f}" y="{cy - 26}" width="{sirina_centra}" height="52" rx="26" fill="#2F5BEA"/>'
        f'<text x="{cx}" y="{cy + 7}" text-anchor="middle" font-size="21" font-weight="700" fill="#FFFFFF">{html.escape(rec)}</text>'
        "</svg>"
    )
    return "".join(delovi)

@st.cache_data
def ucitaj_oglase():
    df = pd.read_csv("data/oglasi.csv")
    info = df["tekst"].apply(izdvoj_informacije)
    df["obavezne"] = info.apply(lambda i: i["obavezne_tehnologije"])
    df["pozeljne"] = info.apply(lambda i: i["pozeljne_tehnologije"])
    df["tehnologije"] = df["obavezne"] + df["pozeljne"]
    df["nacin_rada"] = info.apply(lambda i: i["nacin_rada"])
    df["ton"] = df["tekst"].apply(lambda t: ton_oglasa(t)["ton"])
    return df


@st.cache_resource
def modeli(df):
    return {
        "oblast": treniraj(df, "oblast"),
        "nivo": treniraj(df, "nivo"),
        "bigram": BigramModel().fit(df["tekst"]),
        "word2vec": treniraj_word2vec(df["tekst"]) if IMA_GENSIM else None,
    }


@st.cache_data
def rezultati_klasifikacije(df, kolona):
    rezultati = evaluiraj(df, kolona)
    if IMA_GENSIM:
        rezultati["Word2Vec"] = evaluiraj_word2vec(df, kolona, modeli(df)["word2vec"])
    return pd.DataFrame(rezultati).T


df = ucitaj_oglase()
m = modeli(df)


STRANICE = {
    "Analiza oglasa": ":material/document_scanner:",
    "Svi oglasi": ":material/dashboard:",
    "Sintaksna analiza": ":material/account_tree:",
    "Word2Vec": ":material/hub:",
    "Evaluacija modela": ":material/monitoring:",
}

st.sidebar.markdown(
    f'<div class="logo">Analiza IT oglasa</div><div class="logo-pod">{len(df)} oglasa u bazi</div>',
    unsafe_allow_html=True,
)
stranica = st.sidebar.radio(
    "Stranica", list(STRANICE), format_func=lambda s: f"{STRANICE[s]} {s}", label_visibility="collapsed"
)

if stranica == "Analiza oglasa":
    naslov_stranice("Analiza oglasa",
                    "Nalepi tekst oglasa i sistem će izdvojiti tehnologije, uslove i suštinu.", "document_scanner")
    levo, desno = st.columns([1, 1.2], gap="large")

    with levo:
        primer = df.iloc[0]["naslov"] + ". " + df.iloc[0]["tekst"]
        tekst = st.text_area("Tekst oglasa", primer, height=190)
        analiziraj = st.button("Analiziraj oglas", type="primary", icon=":material/auto_awesome:")

    if analiziraj and tekst.strip():
        info = izdvoj_informacije(tekst)
        ton = ton_oglasa(tekst)
        plata = info["plata"]
        oblast = m["oblast"].predict([tekst])[0]
        nivo = m["nivo"].predict([tekst])[0]

        with levo:
            html_blok('<div class="mreza">'
                      + kartica("Oblast", oblast, "category")
                      + kartica("Nivo", nivo, "stairs", skala_nivoa(nivo))
                      + kartica("Način rada", info["nacin_rada"], "home_work")
                      + kartica("Iskustvo", f"{info['iskustvo_godina']} god." if info["iskustvo_godina"] else "—", "history")
                      + kartica("Plata", f"{plata['od']}–{plata['do']} {plata['valuta']}" if plata else "—", "payments")
                      + kartica("Ton oglasa", ton["ton"], "sentiment_satisfied")
                      + "</div>")
            with st.expander("Morfološka analiza", icon=":material/text_fields:"):
                st.write("**Tokeni:**", ", ".join(tokenizuj(tekst)))
                st.write("**Bez stop reči, posle stemovanja:**", ", ".join(predobrada(tekst)))
                st.write("**Broj rečenica:**", len(podeli_na_recenice(tekst)))
            with st.expander("Popunjen šablon", icon=":material/data_object:"):
                st.json(info)
            with st.expander("Analiza sentimenta", icon=":material/mood:"):
                st.write(f"**Skor:** {ton['skor']}")
                st.write("**Pozitivne reči:**", ", ".join(ton["pozitivne"]) or "nema")
                st.write("**Negativne reči:**", ", ".join(ton["negativne"]) or "nema")

        with desno:
            st.markdown("### Sažetak")
            html_blok(f'<div class="istaknuto">{html.escape(" ".join(textrank(tekst, 2)))}</div>')
            st.markdown("### Tražene tehnologije")
            html_blok(cipovi(info["obavezne_tehnologije"], info["pozeljne_tehnologije"]))
            st.write("")
            html_blok(oznaci_tehnologije(tekst, info["obavezne_tehnologije"], info["pozeljne_tehnologije"]))
    else:
        with desno:
            tiho("Rezultat analize pojaviće se ovde kada klikneš „Analiziraj oglas”.")


elif stranica == "Svi oglasi":
    naslov_stranice("Svi oglasi", "Pregled oglasa, oblasti i najtraženijih tehnologija.", "dashboard")
    levo, desno = st.columns([1, 1.6], gap="large")

    with levo:
        grad = st.selectbox("Grad", ["Svi gradovi"] + sorted(df["grad"].unique()))
        c1, c2 = st.columns(2)
        nivo = c1.selectbox("Nivo", ["Svi nivoi", "junior", "medior", "senior"])
        tehnologija = c2.selectbox("Tehnologija", ["Sve tehnologije"] + sorted({t for ts in df["tehnologije"] for t in ts}))

    f = df
    if grad != "Svi gradovi":
        f = f[f["grad"] == grad]
    if nivo != "Svi nivoi":
        f = f[f["nivo"] == nivo]
    if tehnologija != "Sve tehnologije":
        f = f[f["tehnologije"].apply(lambda ts: tehnologija in ts)]

    if f.empty:
        with desno:
            tiho("Nijedan oglas ne odgovara filterima. Promeni grad, nivo ili tehnologiju.")
    else:
        with levo:
            st.markdown(f"### Oblasti ({len(f)} oglasa)")
            broj_po_oblasti = f["oblast"].value_counts()
            html_blok(
                '<div class="raspodela">' + "".join(
                    f'<div style="width:{n / len(f) * 100:.1f}%; background:{BOJE_OBLASTI.get(o, "#98A2B3")}"></div>'
                    for o, n in broj_po_oblasti.items()) + "</div>"
                '<div class="raspodela-legenda">' + "".join(
                    f'<span><i style="background:{BOJE_OBLASTI.get(o, "#98A2B3")}"></i>{o} ({n})</span>'
                    for o, n in broj_po_oblasti.items()) + "</div>"
            )
            st.markdown("### Najtraženije tehnologije")
            trake(Counter(t for ts in f["tehnologije"] for t in ts).most_common(8), format_broja="{:.0f}")

        with desno:
            with st.container(height=560, border=False):
                html_blok('<div class="oglasi">' + "".join(
                    f'<div class="oglas" style="--boja:{BOJE_OBLASTI.get(o.oblast, "#98A2B3")}">'
                    f'<div class="oznaka">{o.oblast} · {o.nivo}</div>'
                    f'<div class="naslov">{html.escape(o.naslov)}</div>'
                    f'<div class="meta">{ikona("apartment")} {html.escape(o.kompanija)} &nbsp; '
                    f'{ikona("location_on")} {html.escape(o.grad)}</div>'
                    f'{cipovi(o.obavezne, o.pozeljne)}</div>'
                    for o in f.itertuples()) + "</div>")

elif stranica == "Sintaksna analiza":
    naslov_stranice("Sintaksna analiza", "Etiketiranje reči i crtanje sintaksnog stabla CKY algoritmom.", "account_tree")
    levo, desno = st.columns([1, 1.4], gap="large")

    with levo:
        recenica = st.text_input("Rečenica iz oglasa", "Potrebno je 3 godine iskustva sa Javom i Springom.")
        rezultat = parsiraj(recenica) if recenica.strip() else None

        if recenica.strip():
            st.markdown("### Etiketiranje reči")
            html_blok('<div class="reci">' + "".join(
                f'<div class="rec{" nepoznata" if e == "?" else ""}"><div>{html.escape(r)}</div>'
                f'<div class="t">{e}</div></div>'
                for r, e in etiketiraj(recenica)) + "</div>")
            if rezultat:
                st.markdown(f"Zahtev je **{rezultat['zahtev']}**. Tehnologije: {', '.join(rezultat['tehnologije'])}.")

        zahtevi = [r for t in df["tekst"] for r in podeli_na_recenice(t)
                   if r.lower().startswith(("potrebn", "poželjn"))]
        uspesno = sum(1 for r in zahtevi if parsiraj(r))
        st.markdown("### Uspešnost parsera")
        html_blok('<div class="mreza" style="grid-template-columns:1fr 1fr">'
                  + kartica("Parsirane rečenice", f"{uspesno} / {len(zahtevi)}", "check_circle")
                  + kartica("Procenat", f"{100 * uspesno / len(zahtevi):.0f}%", "percent")
                  + "</div>")

    with desno:
        st.markdown("### Sintaksno stablo")
        if rezultat:
            st.graphviz_chart(stablo_u_graf(rezultat["stablo"]), use_container_width=True)
            with st.expander("Stablo u obliku zagrada", icon=":material/code:"):
                st.code(rezultat["stablo"], language=None)
        elif recenica.strip():
            tiho("Rečenica ne odgovara gramatici. Reči sa oznakom ? nisu u rečniku, pa parser ne može da ih smesti u stablo.")

elif stranica == "Word2Vec":
    naslov_stranice("Word2Vec", "Reči koje se javljaju u sličnom okruženju dobijaju slične vektore. "
                                "Što je reč bliže centru, to je sličnija.", "hub")

    if not IMA_GENSIM:
        tiho("Paket gensim nije instaliran. Instaliraj ga komandom pip install gensim (potreban je Python 3.12).")
    else:
        levo, desno = st.columns([1, 1.6], gap="large")
        with levo:
            rec = st.text_input("Reč ili tehnologija", "react")
            slicne = slicne_reci(m["word2vec"], rec, n=8)
            if slicne:
                st.markdown("### Najsličnije reči")
                trake(slicne, maks=1.0)
            else:
                tiho("Model ne zna ovu reč, jer se u oglasima javlja manje od 2 puta.")
        with desno:
            if slicne:
                html_blok(orbita(rec.lower(), slicne))

elif stranica == "Evaluacija modela":
    naslov_stranice("Evaluacija modela", "Koliko dobro sistem radi na postojećim oglasima.", "monitoring")
    levo, desno = st.columns(2, gap="large")

    with levo:
        st.markdown("### Klasifikacija")
        tiho("Tačnost uz unakrsnu validaciju u 4 dela: TF-IDF (Naive Bayes, SVM) u poređenju sa Word2Vec vektorima.")
        for kolona, naslov in [("oblast", "Oblast oglasa"), ("nivo", "Nivo pozicije")]:
            rezultati = rezultati_klasifikacije(df, kolona)
            st.markdown(f"**{naslov}**")
            trake(list(zip(rezultati.index, rezultati["tačnost"])), maks=1.0, format_broja="{:.0%}")
        with st.expander("Sve metrike (tačnost i makro F1)", icon=":material/table:"):
            st.dataframe(rezultati_klasifikacije(df, "oblast"), use_container_width=True)
            st.dataframe(rezultati_klasifikacije(df, "nivo"), use_container_width=True)

    with desno:
        st.markdown("### Bigram model jezika")
        pola = len(df) * 3 // 4
        model = BigramModel().fit(df["tekst"][:pola])
        html_blok('<div class="mreza" style="grid-template-columns:1fr 1fr">'
                  + kartica("Perpleksija, trening", round(model.perpleksija(" ".join(df["tekst"][:pola])), 1), "school")
                  + kartica("Perpleksija, test", round(model.perpleksija(" ".join(df["tekst"][pola:])), 1), "quiz")
                  + "</div>")
        tiho(f"Model je treniran na {pola} oglasa, a testiran na {len(df) - pola}. Manja perpleksija je bolja.")

        st.markdown("### Predlog sledeće reči")
        rec = st.text_input("Reč", "poželjno")
        predlozi = m["bigram"].predlozi_sledecu(rec)
        if predlozi:
            trake(predlozi, format_broja="{:.3f}")
        else:
            tiho("Model nije video ovu reč u oglasima.")