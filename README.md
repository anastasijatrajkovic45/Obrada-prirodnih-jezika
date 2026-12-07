Analiza IT oglasa za posao (projekat iz Obrade prirodnih jezika)

Sistem čita oglase za posao i iz njih izvlači: oblast i nivo pozicije, tražene tehnologije (obavezne i poželjne), iskustvo, platu, način rada, ton oglasa i kratak sažetak.

Pokretanje
bash
pip install -r requirements.txt
streamlit run app.py

Aplikacija se otvara u browseru (http://localhost:8501).

Struktura
oglasi-nlp/
├── app.py                  # frontend (Streamlit)
├── data/oglasi.csv         # oglasi (trenutno 24 primera za testiranje)
└── nlp/
    ├── morfologija.py      # 1. tokenizacija, stemer, regex, Levenštajn
    ├── ngram.py            # 2. bigram model jezika, perpleksija
    ├── klasifikacija.py    # 3. TF-IDF + Naive Bayes / SVM
    ├── ekstrakcija.py      # 4. izdvajanje informacija + sentiment (leksikon)
    ├── sumarizacija.py     # 5. TextRank
    ├── sintaksa.py         # 6. etiketiranje reči + CKY parser
    ├── embeddings.py       # 7. Word2Vec
    └── recnik.py           # rečnik tehnologija (koriste ga 4. i 6.)
Šta radi svaki deo
1. Morfološka analiza (morfologija.py)
Normalizacija: mala slova, ćirilica u latinicu.
Tokenizacija: regularni izraz [\w#+.]+(?:-\w+)* deli tekst na reči tako da c#, .net, node.js i sql-a ostanu celi.
Stemer: odseca najduži nastavak sa liste (developera → developer), uz uslov da ostanu bar 3 slova. Ovo je pohlepan stemer zasnovan na pravilima, kao na predavanju.
Regularni izrazi za izdvajanje: plata (od 900 do 1200 EUR) i godine iskustva (5 godina).
Ispravljanje grešaka: Levenštajnovo rastojanje (dinamičko programiranje). Reč koja nije u rečniku zamenjuje se najbližom ako je rastojanje ≤ 2 (pyhton → python).
2. Model jezika (ngram.py)
Bigram model: verovatnoća reči zavisi samo od prethodne reči (Markovljeva pretpostavka).
Dodaj-1 zaglađivanje: P(w | w_prev) = (C(w_prev, w) + 1) / (C(w_prev) + V), da bigram koji nije viđen ne bi imao verovatnoću 0.
<UNK>: nepoznate reči.
Perpleksija: meri koliko je model "iznenađen" test tekstom. Manja je bolja. Na test skupu je veća nego na trening skupu, što je očekivano.
3. Klasifikacija (klasifikacija.py)
Oglas se predstavlja kao bag of words vektor sa TF-IDF težinama (posle stop reči i stemovanja).
Porede se Naive Bayes i SVM (scikit-learn).
Evaluacija unakrsnom validacijom (4 dela) jer je oglasa malo: tačnost i makro F1.
4. Izdvajanje informacija i sentiment (ekstrakcija.py)
Prepoznavanje entiteta pomoću rečnika: svaka tehnologija ima listu oblika (Pythona, Pythonom...).
Obavezne ili poželjne: ako parser (deo 6) razume rečenicu, vrsta zahteva se čita iz sintaksnog stabla. Ako ne razume, koristi se rezervno pravilo: rečenica sa "poželjno", "prednost" ili "plus" je poželjna, inače obavezna.
Popunjavanje šablona: rezultat je rečnik sa poljima tehnologije, iskustvo, plata, način rada.
Sentiment pomoću leksikona: mali domenski leksikon pozitivnih i negativnih reči. Skor = (poz − neg) / (poz + neg).
5. Sumarizacija (sumarizacija.py)
TextRank: rečenice su čvorovi grafa, a težina grane je sličnost |zajedničke reči| / (log|Si| + log|Sj|). PageRank rangira rečenice i uzimaju se dve najbolje.
6. Sintaksna analiza (sintaksa.py)
Etiketiranje reči (POS tagging): svaka reč dobija oznaku vrste (imenica N, pridev ADJ, predlog P, veznik CONJ, tehnologija TEH...) pomoću rečnika. Ovo je tagger zasnovan na pravilima. Nepoznate reči dobijaju ?.
Gramatika: kontekstno slobodna gramatika za rečenice o zahtevima ("Potrebno je poznavanje SQL-a", "Poželjno je iskustvo sa Djangom"):
S     -> MOD AUX NP | MOD AUX VREME NP
VREME -> NUM GOD | ADJ VREME
NP    -> N | ADJ NP | N TEHS | N PP | NP CONJ NP
PP    -> P TEHS
TEHS  -> TEH | TEHS TIP | TEHS CONJ TEHS | TEHS TEHS

U kodu je prepisana u normalnu formu Čomskog (desna strana: dva neterminala ili jedan terminal), jer to CKY zahteva. 3. CKY parser (sopstvena implementacija): popunjava trougaonu matricu odozdo nagore (bottom-up). Polje [i][j] sadrži sve fraze koje pokrivaju reči od i do j. Ako na kraju polje [0][n-1] sadrži S, rečenica je gramatički ispravna, i iz zapamćenih koraka se pravi stablo. 4. Primena: iz stabla se vidi da li je zahtev obavezan ili poželjan.

Parser razume oko 75% rečenica sa zahtevima. Ostale sadrže opšte reči kojih nema u rečniku ("oblasti", "testiranja"). To je poznato ograničenje pristupa zasnovanog na pravilima: svaka nova reč i konstrukcija mora ručno da se doda.

7. Word embeddings (embeddings.py)
Word2Vec (skip-gram, gensim): svaka reč dobija vektor od 50 brojeva. Model uči tako što iz reči predviđa njene "komšije" (prozor od 3 reči), pa reči sa sličnim okruženjem dobijaju slične vektore.
Svi oblici jedne tehnologije ("reacta", "reactom") pretvaraju se u jednu reč ("react"), da bi model video dovoljno primera.
Slične reči: kosinusna sličnost vektora (stranica "Word2Vec" u aplikaciji).
Klasifikacija: oglas = prosek vektora njegovih reči, klasifikator je logistička regresija. Rezultat se poredi sa TF-IDF pristupom.
Napomena: Word2Vec treba mnogo teksta. Sa malo oglasa vektori su nepouzdani, pa se očekuje da TF-IDF bude bolji. To je i jedan od zaključaka za izveštaj.
Rezultati na primer podacima (24 oglasa)
Zadatak	Naive Bayes	SVM
Oblast (tačnost)	0.667	0.917
Nivo (tačnost)	0.583	0.792

Word2Vec rezultat se vidi na stranici "Evaluacija modela" (zavisi od treniranja). Bigram perpleksija: oko 68 na trening, oko 90 na test skupu. Parser: 39 od 52 rečenice sa zahtevima.

Sledeći koraci
Pravi podaci. data/oglasi.csv su izmišljeni primeri za testiranje. Treba ih zameniti stvarnim oglasima (ručno kopiranim ili prikupljenim scraperom), sa istim kolonama: id, naslov, kompanija, grad, oblast, nivo, tekst. Cilj je bar 100 oglasa.
Proširiti rečnik tehnologija i leksikon sentimenata za nove oglase.
Proširiti rečnik etiketa u sintaksa.py za rečenice koje parser ne razume.