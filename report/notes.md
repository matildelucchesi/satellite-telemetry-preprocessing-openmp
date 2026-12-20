# Appunti per la relazione

Raccolta progressiva delle informazioni utili alla relazione, organizzata secondo le sezioni della traccia.
Legenda: **[deciso]** scelta presa · **[ipotesi]** da verificare con le misure · **[da fare]** informazione ancora da raccogliere.

**Stato al 2026-12-17** (pulizia delle voci aperte): tutte le voci **[da fare]** e **[da decidere]** delle fasi di sviluppo sono chiuse (fatte, decise o escluse, con il motivo accanto). Le **[ipotesi]** sono segnate come *confermate*, *superate* o *non verificabili* (WSL 2 nasconde la topologia e non ha `perf`): quelle non verificabili vanno presentate in relazione come ipotesi. README con citazione BibTeX fatto il 2026-12-18 (punto 6). Restano solo: relazione (punto 7) e presentazione (punto 8).

---

## Abstract / Introduction
- Corso: *Parallel Programming for Machine Learning* (UniFi), mid-term; traccia "Normalization + pre-processing".
- Obiettivo: pipeline di pre-processing di una matrice N × D (campioni × feature) in C++, versione sequenziale e parallela con OpenMP + SIMD; misura e spiegazione dello speedup.
- Motivazione applicativa: telemetria satellitare (righe = istanti, colonne = sensori).
  - statistiche per colonna → comportamento "normale" di ogni sensore;
  - normalizzazione → sensori con unità e scale diverse resi confrontabili (senza, i sensori con valori grandi dominano covarianza e PCA);
  - covarianza → quali sensori/sottosistemi variano insieme;
  - prima componente principale → modo di variazione dominante (es. ciclo orbitale luce/ombra);
  - extra: errore di ricostruzione come punteggio di anomalia.
- È il pre-processing tipico prima di un modello di anomaly detection (contesto del benchmark ESA-ADB).

## Dataset
- ESA Anomaly Dataset, Mission1 — Zenodo 12528695, licenza CC BY 3.0 IGO; benchmark: github.com/kplabs-pl/ESA-ADB. Citazione completa (BibTeX ufficiale di Zenodo, DOI 10.5281/zenodo.12528696, più l'articolo ESA-ADB su DMLR 2026) **[fatto]**: nel `README.md`, da riusare nella relazione.
- 76 canali, ~14 anni; timestamp irregolari → ricampionamento su griglia fissa (zero-order hold, 1 campione ogni 30 s, come ESA-ADB), fatto una volta in Python, non incluso nei tempi.
- Dimensione reale dopo il ricampionamento: **N = 14 728 320 righe × D = 76** → 8,95 GB in double (`data/esa_mission1.bin`, D8). Gestione della memoria: z-score in-place + caricamento senza page cache (P14).
- Sviluppo su matrice sintetica 10⁶ × 100 double = 10⁸ elementi × 8 B = **800 MB** (1,6 GB con una seconda matrice per l'output normalizzato).

### Dati sintetici
- Scopo: validare il **codice** (statistiche, normalizzazione, covarianza/PCA; versione parallela = versione sequenziale), perché il risultato giusto è noto in anticipo; sviluppare prima di avere i dati ESA; scegliere liberamente la dimensione (piccola per il debug, grande per i tempi, variabile per lo scaling).
- Generati da uno script Python in `scripts/`, salvati nello stesso formato binario dei dati ESA (vedi D2).
- **Ingrediente 1 – sensori con scale diverse [deciso]**: ogni colonna ha un centro (media) e un'ampiezza (dev. std) propri, scelti a caso in intervalli larghi; valori estratti da una distribuzione normale; **seme fisso** per la riproducibilità.
  - Motivo: riproduce la telemetria reale (unità e scale diverse) e rende verificabile la normalizzazione (dopo lo z-score ogni colonna deve avere media 0 e dev. std 1).
- **Ingrediente 2 – una colonna costante [deciso]** (sensore spento/bloccato).
  - Motivo: dev. std = 0 e max − min = 0 → z-score e min-max dividono per zero → NaN, che si propaga a covarianza e PCA. Obbliga a gestire il caso nel codice e lo fa emergere subito in sviluppo invece che sui dati ESA.
  - → **risolto** (D4, P15): regola di scikit-learn per le colonne costanti; la colonna costante diventa 0 sia nello z-score sia nel min-max, nessun NaN.
- **Ingrediente 3 – una colonna con centro enorme (~10⁸) e ampiezza 1 [deciso]**.
  - Motivo: la formula a una passata `var = E[x²] − (E[x])²` sottrae due numeri enormi e quasi uguali (~10¹⁶) per ottenere ~1 → cancellazione catastrofica: con le ~16 cifre significative del `double` (~7 del `float`) il risultato può essere del tutto sbagliato, anche negativo.
  - Serve a mostrare il confronto richiesto dalla traccia: formula ingenua vs **due passate** (precisa, ma legge i dati due volte) vs **Welford** (precisa con una passata); e `float` vs `double` (con `float` il problema compare con centri molto più piccoli).
  - Dev. std vera nota (~1) → errore misurabile.
- **Ingrediente 4 – un gruppo di sensori correlati [deciso]** (~10 colonne).
  - Un segnale nascosto comune (onda lenta, come il ciclo luce/ombra dell'orbita) sommato a ogni colonna del gruppo con un peso diverso (anche negativo), più il rumore proprio di ogni colonna; le altre colonne restano indipendenti.
  - Motivo: riproduce sensori guidati da una causa comune (temperatura dei pannelli, corrente, tensione della batteria); la covarianza deve mostrare il gruppo e la prima componente principale deve ritrovare il segnale comune → risultato atteso noto per validare covarianza e power iteration (oltre al confronto con scikit-learn).

#### Come abbiamo costruito la ricetta (processo)
- Punto di partenza: chiarito che i dati sintetici **non** sostituiscono i dati ESA e **non** servono a validare la matrice (che è solo un contenitore), ma a validare **i calcoli** del programma, perché solo su dati costruiti da noi il risultato giusto è noto in anticipo.
- Criterio guida: **ogni ingrediente corrisponde a uno stadio della pipeline da verificare** (o a un caso che lo può rompere):
  - statistiche + normalizzazione → ingrediente 1 (scale diverse);
  - divisione per zero nella normalizzazione → ingrediente 2 (colonna costante);
  - precisione numerica della varianza (punto 4 della traccia) → ingrediente 3 (centro enorme);
  - covarianza + PCA → ingrediente 4 (gruppo correlato).
- Ordine: dal caso più semplice al più complesso; un ingrediente alla volta, ognuno approvato prima di passare al successivo e implementato subito nello script.

#### Scelte di implementazione dello script (`scripts/generate_synthetic.py`) **[deciso]**
- Generatore NumPy `np.random.default_rng(seed)` con seme fisso (42).
- Posizione delle colonne speciali, fissa: colonna 0 = costante (7,0); colonna 1 = centro 10⁸, ampiezza 1; colonne 2…11 = gruppo correlato; le altre = solo ingrediente 1. Servono quindi D ≥ 12 (D = 16 nelle prove).
- Centri ~ uniformi in [−1000, 1000]; ampiezze = 10^u con u uniforme in [−2, 2] (da 0,01 a 100).
  - Motivo: scegliere a caso l'**esponente** distribuisce le ampiezze su più ordini di grandezza; con un'uniforme diretta quasi tutte sarebbero dello stesso ordine.
- Segnale nascosto: `sin(2π t / 180)`, con t = indice di riga; 180 righe = un'orbita bassa di ~90 min campionata ogni 30 s.
- Pesi del gruppo: `peso_j = segno_j · r_j · ampiezza_j`, con r_j uniforme in [2, 5] e segno ±1 a caso.
  - Motivo del fattore `ampiezza_j`: le colonne hanno scale molto diverse; un peso fisso sarebbe invisibile nei sensori con rumore grande ed enorme in quelli con rumore piccolo. Così il segnale è 2-5 volte il rumore proprio in **ogni** sensore del gruppo.
  - Motivo del segno: sensori reali che scendono quando altri salgono (correlazione negativa).
- Somma al gruppo con `X[:, 2:12] += np.outer(signal, weights)` (tabella N × 10 con elemento (i, j) = segnale_i · peso_j).
- **Verifica del generatore** (N = 10⁵, D = 16, dopo z-score):
  - correlazioni dentro il gruppo ≈ ±0,7-0,8 (segno coerente con i pesi); tra gruppo e altre colonne |r| ≤ 0,006;
  - autovalori della covarianza: 8,5 per il primo, ≈ 1 per i successivi;
  - prima componente principale con pesi ≈ ±0,3 solo sulle colonne 2…11 e ≈ 0 altrove → la PCA ritrova esattamente il gruppo costruito.
- Nota: con N piccolo media e dev. std campionarie si discostano da quelle impostate (es. colonna 1 con N = 5: dev. std 0,59 invece di 1); con N grande convergono. Le verifiche quantitative vanno fatte con N grande.
- Parametri da terminale (nessuna modifica al codice per cambiare dimensione): `--rows` (N, default 10⁶), `--cols` (D, default 100, minimo 12 per le colonne speciali), `--seed` (default 42), `--out` (default `data/synthetic.bin`), `--show` (stampa la matrice, solo per prove piccole). Esempio di debug: `python3 scripts/generate_synthetic.py --rows 5 --cols 16 --show --out data/synthetic_small.bin`.
  - Motivo: per gli esperimenti di scaling serviranno matrici di dimensioni diverse; con i parametri si rigenerano senza toccare il codice, e il seme rende ogni file riproducibile.
- Generazione della matrice di sviluppo 10⁶ × 100: file di 800 MB, ~3,7 s (generazione + scrittura + rilettura di controllo), picco di memoria ~1,7 GB (matrice + copia riletta per il confronto).
- **Primo risultato numerico (anteprima per la relazione)** sulla matrice 10⁶ × 100, colonna 1 (centro 10⁸, dev. std vera ≈ 1,0004, varianza ≈ 1,0009):
  - formula a una passata `E[x²] − (E[x])²` in `double` → varianza **0,0** (tutte le cifre utili perse);
  - stessa formula in `float` → varianza **−3,2·10⁹** (negativa, impossibile);
  - conferma che l'ingrediente 3 fa emergere la cancellazione catastrofica; da confrontare con due passate e Welford nel codice C++.
- Verifica sulla matrice grande: colonna 0 dev. std = 0 esatta; colonna 1 media 10⁸, dev. std 1,0004; primo autovalore della covarianza (dopo z-score, senza la colonna costante) 8,24, i successivi ≈ 1,02.

### D8 – Dati ESA: download e ricampionamento (`scripts/prepare_esa.py`) **[deciso]**
- **Download**: `ESA-Mission1.zip` (3,78 GB) dal record Zenodo **12528696** (la versione 1.0; 12528695 è il DOI "concetto" che punta sempre all'ultima versione), salvato in `data/esa/` (fuori da git). **MD5 verificato** contro quello pubblicato da Zenodo: `80750189d171f5f398fb3d96c49df12b`.
- **Contenuto**: `channels/channel_1.zip … channel_76.zip` (un file per canale), `channels.csv` (sottosistema, unità fisica, gruppo, se è un canale "target" del benchmark), `labels.csv` e `anomaly_types.csv` (anomalie annotate), `telecommands/` (699 telecomandi: **non usati**, la traccia chiede la tabella dei sensori).
  - Ogni canale è una serie pandas di `float32` con timestamp irregolari: per esempio channel_12 ha 14,3 milioni di campioni, passo mediano 0,375 s, ma con buchi fino a ~6 ore (21 330 s). Periodo: 2000-01-01 → 2013-12-31.
  - I valori sono **già scalati da ESA** (anonimizzati) in [0, 1]: le unità fisiche vere non sono note.
- **Metodo = quello di ESA-ADB** (letto nel loro `notebooks/data-prep/Mission1_semisupervised_prep_from_raw.py`), per poter dire "stessa preparazione del benchmark":
  - griglia fissa **ogni 30 s**, dal primo campione (arrotondato per difetto ai 30 s) all'ultimo;
  - **zero-order hold**: il valore in un istante della griglia è l'ultimo campione originale preso in quell'istante o prima (il sensore "tiene" il valore finché non arriva il successivo). Prima del primo campione di un canale si usa il suo primo valore (ESA-ADB: `iloc[0] = param_df.iloc[0]`);
  - i canali **4–11** sono contatori monotoni (crescono sempre): come ESA-ADB, si sostituiscono con la **differenza** tra campioni consecutivi. Senza questo, un contatore che cresce per 14 anni dominerebbe varianza e PCA senza dire nulla sul comportamento del satellite. Colonna `derivative` nel file dei metadati.
  - Implementazione dello ZOH: per ogni istante della griglia, `np.searchsorted` trova l'indice dell'ultimo campione ≤ t (ricerca binaria) → un'operazione vettoriale per canale, senza cicli Python.
- **Memoria dello script**: la tabella finale è 9 GB e la RAM di WSL ~15 GiB. Lo script ricampiona **un canale alla volta** in un file temporaneo per colonna (118 MB ciascuno), poi copia le colonne nel file finale per righe **a blocchi di 2²⁰ righe** (riga per riga = row-major, D1). Così in memoria ci sono solo un canale e un blocco. (Il picco di "memoria residente" misurato, 11 GB, conta anche le pagine dei file mappati in memoria, che il sistema può liberare.)
- **Output**: `data/esa_mission1.bin`, stesso formato dei sintetici (D2), **N = 14 728 320, D = 76, 8,95 GB**; `data/esa_mission1.columns.csv` (indice colonna → canale, sottosistema, unità, gruppo, target, derivata). Opzioni `--step`, `--start`, `--end` per griglie diverse o sottoinsiemi di anni (utile per il punto 8).
- **Controlli**:
  - dimensione del file = 16 + 8·N·D; header (N, D) corretto; **0 NaN**;
  - **controllo indipendente con pandas**: per alcuni canali scelti a caso, il ricampionamento di pandas (`reindex(method="ffill")`, quello di ESA-ADB) dà valori **identici bit per bit** (`np.array_equal`). Prova su un mese (gennaio 2000): **tutti i 76 canali identici**; tabella completa: 5 canali a caso identici;
  - il lettore C++ (`build/check_load`) legge il file: N, D corretti, blocco allineato a 64 B.
  - Processo: alla prima prova un canale (channel_74) differiva **solo nella prima riga**: lì pandas lascia NaN e `bfill` copia il valore ricampionato successivo, mentre lo script (come ESA-ADB) usa il primo campione originale. Abbiamo tenuto la regola di ESA-ADB e reso il controllo esplicito su quel caso.
- **Tempo**: ~3,5 minuti (fuori dai tempi misurati, come richiesto).
- **Prime osservazioni sui dati** (campione di 1 riga ogni 97):
  - nessuna colonna esattamente costante, ma deviazioni standard da **1,6·10⁻⁸** a 0,35: alcuni canali sono **quasi costanti** (es. pochi valori distinti, 2–17). Lo z-score di questi canali divide per un numero minuscolo → valori enormi dove il canale cambia. Analisi e decisione in P15: sono i canali 4–11 (differenze dei contatori), **non** costanti; lo z-score li tratta normalmente.
  - molti canali hanno pochi valori distinti (sensori quantizzati o di stato): normale per la telemetria.
- Il pickle (formato dei file ESA) può eseguire codice quando si apre: lo script lo usa come ESA-ADB, ma solo sull'archivio ufficiale con MD5 controllato (scritto anche nel commento dello script).

## Algorithm description

### D1 – Layout dei dati in memoria **[deciso]**
- Blocco contiguo unico di N·D `double`, **row-major**: elemento (i, j) in `X[i*D + j]`.
- Alternative scartate: `double**` (righe allocate separatamente), `std::vector<std::vector<double>>`.
- Motivi:
  - località spaziale: la cache trasferisce cache line da 64 B = 8 double; leggendo in sequenza si usa tutta la linea;
  - il prefetcher hardware anticipa gli accessi sequenziali;
  - i caricamenti SIMD richiedono elementi contigui;
  - nessuna indirezione (con `double**` ogni accesso richiede prima la lettura del puntatore alla riga);
  - con il parallelismo per righe, ogni thread riceve un blocco contiguo di memoria e lo legge in sequenza.
- Accesso per colonna in row-major: stride di D elementi (D = 76 → 608 B) → ogni accesso in una cache line diversa, 7/8 dei byte trasferiti sprecati. Per questo le statistiche si calcolano scorrendo per righe e aggiornando tutte le D colonne insieme. → **misurato** (P7, P12, misure finali in Fase 7: per colonne 19× più lento in sequenziale).
- Indici di tipo `std::size_t` (64 bit): N·D·8 B ≈ 9·10⁹ supera il massimo di un `int` (≈ 2,1·10⁹); attenzione all'overflow di `i*D` se i fattori sono `int`.
- Base del blocco allineata a 64 B (inizio di una cache line). Le righe successive non sono allineate (608 B non è multiplo di 64); padding delle righe = possibile esperimento extra.

### D2 – Provenienza dei dati e formato del file **[deciso]**
- Catena: file ESA grezzi → script Python in `scripts/` (ricampionamento, una volta sola) → file binario in `data/` → programma C++ che lo carica nel blocco di D1.
- La trasformazione dei dati (timestamp irregolari → tabella N × D) la fa solo Python; il C++ riceve sempre una tabella già pronta.
- Formato del file: **binario**, non CSV.
  - Un `double` occupa sempre 8 B; in testo ~20 caratteri (matrice 10⁶ × 100: 800 MB contro ~2 GB).
  - Nessuna conversione da testo a numero in lettura; nessuna perdita di precisione.
- **Header all'inizio del file: N (righe) e D (colonne)**, poi gli N·D `double` riga per riga (row-major).
  - Motivo: dalla sola dimensione del file non si ricava la forma della tabella (10⁸ valori = 10⁶ × 100 oppure 10⁷ × 10…).
  - Alternative scartate: file di metadati separato (può separarsi dal file dati), dimensioni nel nome del file (fragile).
- Il file viene letto **prima** di far partire il cronometro (nessun I/O nei tempi).
- Lo **stesso file** viene letto da NumPy per la validazione → C++ e NumPy lavorano sugli stessi identici numeri; eventuali differenze vengono solo dal calcolo.
- I dati sintetici di sviluppo usano lo stesso formato: il programma C++ non distingue tra dati ESA e sintetici.
- **Come ci siamo arrivati (processo):**
  1. Prima confusione da chiarire: i dati ESA **non** si danno direttamente al C++. La trasformazione (ricampionamento) la fa uno script Python, che produce un file intermedio; la matrice in RAM è la copia in memoria di quel file.
  2. Scelta testo vs binario: confronto di dimensione, velocità di lettura e precisione → binario.
  3. Domanda chiave: *se il file contiene solo numeri in fila, il C++ può ricavare N e D dalla dimensione del file?* No: lo stesso numero totale di valori corrisponde a forme diverse (10⁸ = 10⁶ × 100 = 10⁷ × 10…). Quindi la forma va scritta esplicitamente.
  4. Confronto di tre modi per scriverla (header, file di metadati, nome del file) → header, perché il file si descrive da solo e non può "perdere" le sue dimensioni. Analogia usata: l'etichetta sulla scatola.
  5. Il tipo degli interi dell'header è stato lasciato aperto e fissato solo al momento di scrivere il codice di salvataggio (int64).
- Header: N e D come **interi a 64 bit** (`int64` in NumPy, `std::int64_t` in C++) → 16 B, poi i `double` (8 B ciascuno). **[deciso]**
  - Motivo: N per i dati ESA (~15·10⁶) e N·D richiedono interi grandi; un tipo a dimensione fissa garantisce che Python e C++ leggano/scrivano gli stessi byte.
  - Dimensione attesa del file: 16 + 8·N·D byte (controllo semplice dopo la scrittura).
- La cartella `data/` è esclusa da git (`.gitignore`).
- **Implementazione Python [deciso]**: lettura e scrittura del formato in un modulo unico, `scripts/matrix_io.py` (`write_matrix`, `read_matrix`), importato da tutti gli script (generatore sintetico, poi ricampionamento ESA e validazione).
  - Motivo: il formato è definito in un solo punto; se cambia, si modifica un solo file e tutti gli script restano coerenti.
  - `read_matrix` controlla che la dimensione del file sia 16 + 8·N·D byte prima di leggere: un file troncato o corrotto dà un errore chiaro invece di numeri sbagliati (verificato con un file troncato di 8 byte).
  - Il generatore, dopo il salvataggio, rilegge il file e verifica che sia **identico bit per bit** alla matrice generata (`np.array_equal`, confronto esatto): prova che il formato non perde informazione.
- **Implementazione C++ [deciso]** (`src/matrix.hpp`, `src/matrix.cpp`):
  - `struct Matrix { rows, cols, data }`: `rows`/`cols` di tipo `std::size_t`; `data` è un `std::unique_ptr<double[]>` con deleter `std::free` → la memoria si libera da sola (niente `free` dimenticati).
  - `allocate_matrix`: `std::aligned_alloc(64, …)` → blocco che inizia su una cache line (D1); la dimensione viene arrotondata a un multiplo di 64 B, come richiede `aligned_alloc`. Controllo di overflow su N·D·8 prima di allocare.
  - `load_matrix`: `fopen`/`fread` in binario; legge l'header (`std::int64_t` × 2), controlla N, D > 0 e che la dimensione del file sia 16 + 8·N·D (stesso controllo del lato Python), poi un'unica `fread` di N·D double direttamente nel blocco allineato. Ogni errore → eccezione con messaggio chiaro (file mancante, header corto, file troncato).
  - Accesso all'elemento: `m.at(i, j)` = `data[i * cols + j]` (row-major, D1).
- **Verifica lettore C++ vs NumPy**: `build/check_load` stampa N, D, l'allineamento e 7 elementi scelti (inizio, metà, fine, colonne speciali) con 17 cifre significative (precisione completa di un `double`); stampati gli stessi elementi da NumPy → **output identici** su `synthetic_small.bin` (5 × 16) e `synthetic.bin` (10⁶ × 100); blocco allineato a 64 B: sì. Testati anche file mancante e file troncato (errore corretto).
- Build: CMake (≥ 3.20), C++20, default `Release` con `-O3 -march=native -Wall -Wextra`; codice comune in una libreria statica `matrix`, ogni programma la usa. Cartella `build/` esclusa da git.
  ```
  cmake -S . -B build
  cmake --build build
  ./build/check_load data/synthetic.bin
  ```

### D3 – Stadio 1: statistiche per colonna **[deciso]**
- Output: per ogni colonna media, dev. std, min, max (4 vettori di D valori), usati dalla normalizzazione.
- Scansione **per righe** (D1): D accumulatori aperti, ogni riga aggiorna tutte le colonne.
- Dev. std **di popolazione** (divisione per N, non N − 1), come `numpy.std` di default e `StandardScaler`.
- Metodi per la varianza:
  - **principale: due passate** (passata 1: somma, min, max → media; passata 2: somma di (x − media)²). Preciso, semplice da verificare, e ogni passata è una somma → riduzione parallela standard in OpenMP.
  - **aggiornamento [deciso]: due passate *corrette*** (Chan, Golub, LeVeque 1983), `stats_two_pass_corrected_seq`, usate da `stats` e `normalize`. Nella passata 2 si somma anche c = Σ(x − media): sarebbe 0 se la media fosse esatta, quindi è l'errore di arrotondamento della media. Correzioni: media += c/N; var = (Σ(x − media)² − c²/N)/N. Costo: un'addizione in più per elemento. Motivo: vedi D4 (lo z-score amplifica l'errore della media).
  - **confronto: Welford** (una passata, aggiornamento incrementale di media e M2): richiesto dalla traccia (punto 4).
  - **confronto: `float` vs `double`**: richiesto dalla traccia (punto 4).
- **Implementazione sequenziale (due passate)** in `src/stats.cpp` (`stats_two_pass_seq`), programma `build/stats <matrice> [risultati]`:
  - ciclo esterno sulle righe, interno sulle colonne; puntatori `__restrict`; min/max inizializzati con la prima riga; `1/N` precalcolato.
  - Il tempo misura **solo il calcolo** (`std::chrono::steady_clock`); il caricamento del file è fuori dalla misura.
  - I risultati (4 × D: media, dev. std, min, max) si salvano con `save_matrix` nello **stesso formato binario** dei dati → letti da Python con `read_matrix`.
- **Validazione** (`scripts/validate_stats.py`): confronto con `numpy.mean/std/min/max` e `sklearn.preprocessing.StandardScaler` (`mean_`, `sqrt(var_)`; si usa `var_` perché `scale_` vale 1 per le colonne costanti), tolleranza relativa 10⁻¹⁰.
  - 10⁶ × 100: errore relativo massimo 2,2·10⁻¹⁶ (media), 2,6·10⁻¹⁴ (std vs NumPy), 3,8·10⁻¹³ (std vs scikit-learn); min e max identici. Differenze dovute solo all'ordine delle somme (NumPy usa la somma a coppie).
  - Colonna 0 (costante): dev. std **esattamente 0**. Colonna 1 (centro 10⁸): dev. std 1,000439 (corretta, contro 0,0 della formula veloce).
- **Primo tempo** (sequenziale, `-O3 -march=native`, 10⁶ × 100): **0,10 s** per le due passate.
  - **[ipotesi]** 2 passate × 800 MB in 0,10 s ≈ 16 GB/s letti: ordine di grandezza della banda di memoria → stadio limitato dalla memoria; da confrontare con STREAM. → verificato in P9: un core legge 14–20 GB/s.
  - **[risolto → D7]** il requisito "sequenziale ≥ ~10 s" è lontano: servirà una matrice più grande (ESA completa) e/o la pipeline completa (covarianza è molto più costosa); da decidere quando la pipeline è completa. Le misure vere vanno ripetute ≥ 5 volte con warm-up.
- **Esperimento numerico (traccia, punto 4)**: `build/stats_precision <matrice> <cartella>` + `scripts/precision_stats.py`.
  - Implementazione: `stats_two_pass_seq<T, Acc>` e `stats_welford_seq<T, Acc>` sono template su tipo dei dati `T` e tipo degli accumulatori `Acc`; istanziati per (double, double), (float, float), (float, double). La matrice `float` è una copia arrotondata dei dati double (`to_float`), creata fuori dalla misura.
  - Welford riga per riga: tutte le colonne hanno visto lo stesso numero di valori → **una divisione per riga** (`1/(i+1)`) e poi solo moltiplicazioni, invece di una divisione per elemento.
  - Riferimento "esatto": due passate in `numpy.longdouble` (80 bit, ~19 cifre) sui dati double.
  - Risultati (10⁶ × 100, errori relativi rispetto al riferimento). Le due righe "corrette" sono state **rimisurate dopo l'aggiunta di Kahan** (P15, 2026-12-14); prima erano: double/double col. 1 std 3,8e-14, altre std 3,4e-14; float/float col. 1 media 1,7e-5, altre media 1,0e-4, altre std 6,1e+1. Le altre righe non cambiano (codice non toccato).

    | variante (dati / accumulatori) | col. 1 media | col. 1 std | col. 1 std (valore) | altre col. media (max) | altre col. std (max) | tempo (1 run) |
    |---|---|---|---|---|---|---|
    | due passate double/double | 8,6e-15 | 4,1e-13 | 1,000439 | 8,4e-14 | 3,4e-14 | 0,11 s |
    | **due passate corrette double/double** (con Kahan, P15) | **4,0e-17** | **5,5e-17** | 1,000439 | **1,2e-16** | **1,2e-16** | 0,09 s |
    | due passate corrette float/float (con Kahan, P15) | 2,7e-12 | 1,0 | 0,000000 | 5,2e-8 | 4,0e-3 | 0,04 s |
    | due passate corrette float/double | 2,6e-12 | 0,94 | 0,0645 | 6,8e-11 | 1,5e-6 | 0,06 s |
    | Welford double/double | 1,9e-14 | 3,0e-11 | 1,000439 | 6,3e-14 | 2,0e-12 | 0,13 s |
    | due passate float/float | 5,2e-3 | 5,1e+5 | 512 197 | 1,2e-2 | 4,3e+2 | 0,07 s |
    | Welford float/float | 2,7e-12 | 0,94 | 0,0645 | 4,5e-5 | 1,8e-3 | 0,04 s |
    | due passate float/double | 2,6e-12 | 0,94 | 0,0645 | 6,8e-11 | 1,5e-6 | 0,07 s |
    | Welford float/double | 7,7e-12 | 0,94 | 0,0645 | 6,8e-11 | 1,5e-6 | 0,11 s |

  - Interpretazione:
    - **In double** entrambi i metodi sono precisi (12-16 cifre corrette); le due passate sono leggermente più precise di Welford sulla colonna difficile (4·10⁻¹³ vs 3·10⁻¹¹).
    - **Accumulatori float + due passate = disastro**: la somma di 10⁶ valori in float cresce fino a numeri grandi, a cui i nuovi valori piccoli non si "attaccano" più (~7 cifre) → media sbagliata dello 0,5 % sulla colonna 1 → scarti enormi → std 512 197 invece di 1. Anche le altre colonne hanno std sbagliate fino a 430 volte.
    - **Welford in float** è molto più robusto delle due passate in float (aggiorna la media con piccole correzioni invece di accumulare una somma enorme): errore sulle std normali 1,8·10⁻³ invece di 4·10²; ma resta ~1000 volte peggio degli accumulatori double.
    - **Dati salvati in float**: la colonna 1 perde l'informazione *prima* di qualsiasi calcolo. Intorno a 10⁸ i float consecutivi distano 8, quindi oscillazioni di ±1 vengono arrotondate a pochi valori (99 999 992, 100 000 000, 100 000 008): la std "esatta" dei dati arrotondati è 0,0645 invece di 1. Nessun algoritmo può recuperarla → distinguere **precisione di memorizzazione** (tipo dei dati) da **precisione di accumulo** (tipo degli accumulatori).
    - **float/double** (dati float, accumulatori double) è il compromesso classico: dimezza i byte letti dalla memoria e dà ~6 cifre corrette sulle colonne normali (limite della memorizzazione in float).
    - Tempi (indicativi, 1 run): il float è più veloce perché legge metà dei byte (400 MB invece di 800) → coerente con uno stadio limitato dalla banda di memoria. Welford in double è leggermente più lento delle due passate pur leggendo i dati una volta sola: più operazioni per elemento e dipendenza tra aggiornamento della media e di M2.
  - **[deciso]** la pipeline resta in **double** con due passate (corrette, vedi sopra): la colonna 1 mostra che il float non è adatto a sensori con valore grande e variazioni piccole (situazione reale in telemetria).
  - Due passate corrette (righe aggiunte dopo, stessa matrice): in double la media diventa ~200 volte più precisa (colonna 1: 8,6·10⁻¹⁵ → 4·10⁻¹⁷; altre colonne 8,4·10⁻¹⁴ → 1,2·10⁻¹⁶, cioè quasi l'arrotondamento di un singolo double) e la std della colonna 1 ~10 volte. In float/float la correzione **non basta**: anche c è accumulato in float e quindi impreciso (std colonna 1 = 0, altre colonne sbagliate fino a 61 volte, meglio delle 430 senza correzione ma inutilizzabile). Tempo: nessuna differenza misurabile (stadio limitato dalla memoria: l'addizione in più è "gratis").
  - → **fatto**: protocollo dei tempi in Fase 5 (warm-up + 5 run, mediana), report di vettorizzazione in P6 (`results/vectorization_report.txt`).
- **Processo**: proposti tre metodi (formula veloce, due passate, Welford). Chiarito che il confronto principale del progetto è seriale vs parallelo (tempi), mentre la traccia aggiunge al punto 4 un confronto di **precisione** (due passate vs Welford, float vs double). Scelta: coprire tutto ciò che la traccia richiede; la formula veloce `E[x²] − E[x]²` non è richiesta e non viene implementata nel C++ (resta come motivazione, con il risultato NumPy già annotato nella sezione Dati sintetici).

### D4 – Stadio 2: normalizzazione z-score e min-max **[deciso]**
- Formule: z = (x − media) / std (media 0, std 1); m = (x − min) / (max − min) (valori in [0, 1]). Lo z-score è quello usato da covarianza e PCA.
- **Colonne costanti** (std = 0, max = min): output **0**, come `StandardScaler` e `MinMaxScaler` di scikit-learn.
  - Implementazione **senza test nel ciclo**: prima del ciclo si calcola per ogni colonna `inv_std = 1/std` (o `1/(max−min)`), messo a **0** se std = 0 → `(x − media) · 0 = 0`. Il ciclo resta uguale per tutte le colonne (più semplice da vettorizzare).
  - Una divisione per colonna fuori dal ciclo, solo moltiplicazioni dentro.
  - **Processo**: la colonna costante è nei dati sintetici per scelta nostra e non sappiamo se i dati ESA ne conterranno; scelta comunque di gestire sempre i casi particolari (un sensore spento o bloccato è plausibile in telemetria).
  - Test iniziale: std esattamente 0. **Sostituito** (P15) con la regola di scikit-learn (varianza sotto il limite dell'errore di arrotondamento delle due passate) → vedi P15 per motivi e prove.
- **Output in una seconda matrice** (out-of-place): l'input resta intatto, così dalla stessa matrice si calcolano z-score e min-max e il controllo è più semplice. Costo: memoria doppia (1,6 GB sui sintetici). Con i dati ESA (~9 GB) due matrici non stanno nei ~15 GiB → aggiunta la versione **in-place** (P14).
- Codice: `src/normalize.cpp` (`zscore_seq`, `minmax_seq`, un unico ciclo comune `out = (x − offset) · scale`, per righe, puntatori `__restrict`), programma `build/normalize <matrice> [--csv FILE] [--save PREFISSO]` (vedi P3), validazione `scripts/validate_normalize.py`.
- **Validazione** contro scikit-learn (10⁶ × 100): tutte le verifiche superate; colonna costante = 0 esatto; nessun NaN; z-score con media 0 e std 1 (|std − 1| ≤ 4·10⁻¹³); min-max con min 0 e max 1.
  - **Tolleranza dipendente dal condizionamento**: un errore relativo ε nell'offset (media o min) diventa un errore assoluto ≈ ε · |offset| / ampiezza nel risultato. Per la colonna 1 il fattore è |media|/std ≈ 10⁸, quindi differenze di 10⁻⁸–10⁻⁶ sono attese. Tolleranza per colonna: 10⁻¹² + 10⁻¹³ · fattore.
  - Colonna 1, confronto con un riferimento in `longdouble`: **min-max del C++ esatto (10⁻¹⁶)**, scikit-learn sbaglia di 1,8·10⁻⁹ (calcola `x·scale + min_`, con cancellazione); **z-score del C++ sbaglia di 8,6·10⁻⁷**, scikit-learn di 4·10⁻⁹. Causa: la media del C++ ha errore relativo 8,6·10⁻¹⁵ (somma sequenziale di 10⁶ valori ~10⁸, totale ~10¹⁴), mentre NumPy usa la somma a coppie (pairwise), più precisa; l'errore è amplificato di 10⁸.
  - **[deciso] correzione con le due passate corrette** (vedi D3). Risultato: errore dello z-score della colonna 1 rispetto al riferimento `longdouble` da **8,6·10⁻⁷ a 4,1·10⁻⁹** (~200 volte meglio), allineato al limite dato dall'arrotondamento dei dati double.
  - Scoperta durante la validazione: ora il C++ è **più preciso del riferimento** scikit-learn. Su una matrice row-major `numpy.mean(axis=0)` (usata da `StandardScaler`) somma le righe una dopo l'altra, come la nostra versione non corretta: errore relativo 8,5·10⁻¹⁵ sulla colonna 1; la somma a coppie (pairwise) di NumPy si applica solo lungo l'asse contiguo (es. `X[:, 1].copy().mean()` → 4·10⁻¹⁷). La differenza C++ − scikit-learn sulla colonna 1 (8,5·10⁻⁷) è quindi ora errore di scikit-learn. `REL_TOL` della validazione portata a 10⁻¹² per tenere conto dell'errore del riferimento.
  - Nota: la versione parallela, sommando a blocchi per thread, sarà comunque più precisa della somma sequenziale semplice.
- **Tempi (sequenziale, 10⁶ × 100)**: z-score e min-max **0,28–0,47 s alla prima esecuzione, 0,08–0,10 s alla seconda**.
  - Causa: la matrice di output è appena allocata; il sistema operativo assegna le pagine di memoria (4 KiB) **solo alla prima scrittura** (page fault, ~200 000 per 800 MB). La prima esecuzione misura anche questo costo.
  - Conseguenza per la metodologia: le esecuzioni di warm-up scartate sono indispensabili; e nella versione parallela conterà **chi** scrive per primo una pagina (*first touch*).
  - Seconda esecuzione: si leggono 800 MB e si scrivono 800 MB (più la lettura delle cache line da sovrascrivere, *write-allocate*) in ~0,08 s → ~20–30 GB/s. **[ipotesi → confermata]** stadio limitato dalla banda di memoria (quasi nessun calcolo per byte: 1 sottrazione + 1 moltiplicazione ogni 16 byte letti/scritti). Misure finali: 59 GB/s a 8 thread = tetto triad, SIMD quasi inutile (1,1×).

### D5 – Stadio 3a: matrice di covarianza **[deciso]**
- Input: Z = z-score dello stadio 2 (colonne a media 0, std 1). C = ZᵀZ / N (D × D, divisione per N come per la std). Con colonne standardizzate C è la **matrice di correlazione** dei sensori: C[j][k] ∈ [−1, 1] dice quanto i sensori j e k variano insieme.
- C è **simmetrica** → si calcola solo il triangolo superiore (k ≥ j), poi si copia: metà dei calcoli.
- Costo: D(D+1)/2 moltiplicazioni-addizioni per riga → 2·N·D(D+1)/2 ≈ **10,1 GFLOP** per 10⁶ × 100, contro ~10⁸ operazioni degli stadi 1-2. Per ogni double letto si fanno ~D operazioni → **[ipotesi → confermata]** stadio limitato dal calcolo (compute-bound), non dalla memoria: dovrebbe scalare meglio con i thread. Misure finali: intensità aritmetica 63 FLOP/byte (oltre la cresta del roofline), speedup 5,3× contro 2,4–3,2× degli stadi di memoria, SIMD 2,3×.
- Versione semplice (`covariance_naive_seq`): per ogni riga z, C += z zᵀ ("rank-1 update"); scansione per righe, Z letta una volta in ordine; ciclo interno su k contiguo sia in C sia nella riga → vettorizzabile.
- **Versione "a blocchi" (`covariance_blocked_seq`)**: le righe di Z si elaborano **4 alla volta**: C[j][k] += z0[j]z0[k] + z1[j]z1[k] + z2[j]z2[k] + z3[j]z3[k]. Ogni elemento di C viene letto e scritto una volta ogni 4 moltiplicazioni-addizioni invece che a ognuna (i 4 valori z_q[j] restano nei registri).
  - Motivo: nella versione semplice ogni FMA richiede 2 letture (C e z) e 1 scrittura (C): il collo di bottiglia sono le **load/store**, non i calcoli.
  - Risultato identico **bit per bit** alla versione semplice (stesso ordine delle addizioni per ogni elemento di C).
- **Processo (cosa abbiamo provato)**: prima versione a blocchi = **tiling della matrice C** in tessere T × T aggiornate con blocchi di righe (idea classica per tenere la tessera in L1). Risultato: **più lenta** della semplice (6,4 GFLOP/s con T = 16, 8,6 con T = 32, ~12 con T = 64-100 contro 13-14 della semplice), indipendentemente dal numero di righe per blocco (64-1024). Motivo: con D = 100 il triangolo di C occupa ~40 KB, cioè sta già quasi tutto nella L1 (48 KB) e certamente nella L2: non c'è niente da guadagnare in cache, mentre le tessere accorciano il ciclo interno (16-32 elementi = poche istruzioni SIMD + resto) e peggiorano la vettorizzazione. Il tiling di C servirebbe con D grande (migliaia di sensori). Poi provato il blocco **sulle righe** (2, 4, 8 righe insieme): 16,6 / 20,3 / 21,2 GFLOP/s → scelto 4 (quasi tutto il guadagno, codice semplice).
- **Tempi** (sequenziale, 10⁶ × 100, seconda esecuzione, 3 prove): semplice **0,72–0,78 s (13–14 GFLOP/s)**, a blocchi **0,46–0,50 s (20–22 GFLOP/s)** → **~1,55×**.
  - Picco di un P-core: misurato 50 GFLOP/s a ~3,1 GHz (P10) → con D = 100 siamo al ~40 %.
- **Validazione** (`scripts/validate_covariance.py`): contro `Z^T Z / N` di NumPy (Z da `StandardScaler`) differenza max 7,9·10⁻¹³; contro `numpy.corrcoef` 1,4·10⁻¹³; simmetrica esatta; diagonale = 1 (errore 1,4·10⁻¹³); riga e colonna della colonna costante esattamente 0. Sul gruppo 2-11 |correlazione| 0,72–0,88, gruppo contro altre colonne ≤ 0,003 → il gruppo costruito nei dati sintetici è ritrovato.

### D6 – Stadi 3b-3c: power iteration e proiezione PCA **[deciso]**
- **Power iteration** (`power_iteration_seq`, `src/pca.cpp`): v di lunghezza 1; ripeti w = C v, v = w / ‖w‖. Ogni passo allunga la componente lungo l'autovettore dominante di λ₁ e le altre di λ₂, λ₃…: dopo k passi le altre si sono ridotte di (λ₂/λ₁)^k.
  - **Vettore iniziale pseudo-casuale con seme fisso** (riproducibile). Un inizio "comodo" come (1, …, 1) potrebbe essere esattamente ortogonale all'autovettore dominante e il metodo non lo troverebbe mai.
  - **Criterio di arresto**: ‖v_k − v_(k−1)‖ ≤ 10⁻¹², massimo 1000 iterazioni. C è semidefinita positiva (autovalori ≥ 0) → v non cambia segno a ogni passo e il criterio è valido.
  - **Segno**: un autovettore è definito a meno del segno (v e −v); si fissa rendendo positiva la componente di modulo massimo → risultato uguale in ogni esecuzione e versione (servirà per confrontare sequenziale e parallelo).
  - Autovalore: quoziente di Rayleigh vᵀCv.
  - Velocità di convergenza: rapporto λ₂/λ₁. Dati sintetici 10⁶ × 100: λ₂/λ₁ = 0,12 → **15 iterazioni**; tabellina 5 × 16: 0,67 → 69 iterazioni. Dati ESA completi: **λ₂/λ₁ = 0,77** → 104 iterazioni (P15).
- **Proiezione** (`project_seq`): p[i] = z_i · v, un numero per istante = "quantità" del modo dominante in quell'istante. Scansione per righe, prodotto scalare di D elementi contigui.
- **Validazione** (`scripts/validate_pca.py`), 10⁶ × 100: autovettore vs `numpy.linalg.eigh` e vs `sklearn PCA.components_` differenza max 1,7·10⁻¹⁴; λ₁ = 8,2423090552 (errore relativo 3,9·10⁻¹⁵; `explained_variance_` di scikit-learn divide per N − 1, riscalato di (N − 1)/N); proiezione vs `Z @ v` 1,0·10⁻¹⁰ e vs `PCA.transform` 2,0·10⁻¹². Confronto a meno del segno (i riferimenti sono girati per accordarsi al C++).
  - Significato sui dati sintetici: la proiezione ha **correlazione 0,988 con il segnale orbitale nascosto** → la PCA ritrova il ciclo luce/ombra. La prima componente spiega l'8,3 % della varianza totale (1 gruppo di 10 colonne su 99 non costanti).
- **Pipeline sequenziale completa** (`build/pca`), 10⁶ × 100, una esecuzione:

  | stadio | tempo | % | natura (ipotesi iniziale, poi verificata col roofline P13) |
  |---|---|---|---|
  | 1 statistiche (due passate corrette) | 0,114 s | 9,6 % | memoria |
  | 2 z-score (include il first touch di Z) | 0,556 s | 46,9 % | memoria (+ page fault) |
  | 3a covarianza (a blocchi) | 0,460 s | 38,8 % | calcolo |
  | 3b power iteration (15 iterazioni) | 0,00008 s | 0,0 % | troppo piccola |
  | 3c proiezione | 0,055 s | 4,6 % | memoria |
  | **totale** | **1,19 s** | | |

  - La power iteration pesa lo **0,007 %**: per la legge di Amdahl parallelizzarla non può cambiare il tempo totale (e con D = 100 l'overhead delle barriere supererebbe il guadagno). Va comunque parallelizzata per la traccia, e il risultato spiegato così.
  - Il first touch dello z-score (~0,47 s su 0,56) pesa quasi quanto la covarianza: nelle misure vere va escluso con il warm-up o allocando/toccando Z prima.
  - **[risolto → D7: 10⁶ × 500, 14,1 s]** requisito "sequenziale ≥ ~10 s": con 10⁶ × 100 era 1,2 s (0,7 s senza first touch) → serve N ≈ 10⁷ (8 GB, al limite della RAM con X e Z) oppure dati ESA, oppure D maggiore (la covarianza cresce con D²).

### D7 – Dimensione della matrice sintetica di riferimento: 10⁶ × 500, poi **1,3·10⁶ × 500** **[deciso]**
- **Aggiornamento (2026-12-17)**: con la CPU a piena velocità (risparmio energia spento, P10) il sequenziale su 10⁶ × 500 scende a 7,5–8 s; per restare a ~10 s la matrice di riferimento delle misure finali diventa **1,3·10⁶ × 500** (10,07 s). Motivi e prove in Fase 7 ("Decisione sul problema 1"). Il resto di questa sezione descrive la scelta originale.
- Requisito del corso: versione sequenziale ≥ ~10 s. Con 10⁶ × 100 la pipeline completa impiega 1,2 s.
- Opzioni considerate: più righe (N ≈ 10⁷ → 8 GB per X + 8 GB per Z, non sta nei ~15 GiB) o più colonne (la covarianza cresce con D², la memoria solo con D). **Scelta: più colonne.**
- **Processo**: misura con N = 2·10⁵ e D = 200…500, poi riscalata a N = 10⁶ (tutti gli stadi sono lineari in N):

  | D | pipeline (N = 2·10⁵) | stima N = 10⁶ | covarianza semplice | covarianza a blocchi |
  |---|---|---|---|---|
  | 100 | — | 1,2 s (misurato) | 13–14 GFLOP/s | 20–22 GFLOP/s |
  | 200 | 0,54 s | ~2,7 s | 10,7 GFLOP/s | 20,3 GFLOP/s |
  | 300 | 1,10 s | ~5,5 s | 14,2 GFLOP/s | 27,6 GFLOP/s |
  | 400 | 1,40 s | ~7,0 s | 12,5 GFLOP/s | 29,6 GFLOP/s |
  | 500 | 2,83 s | ~14 s | 10,2 GFLOP/s | 22,3 GFLOP/s |

  → scelta **N = 10⁶, D = 500**: 4 GB per matrice, X + Z = 8 GB (sta in RAM), sequenziale ~14 s.
- File: `data/synthetic_d500.bin` (`generate_synthetic.py --rows 1000000 --cols 500`, seme 42; generazione 17,6 s, picco di memoria 8,3 GB). La 10⁶ × 100 resta per lo sviluppo veloce.
- **Pipeline sequenziale 10⁶ × 500** (2 esecuzioni):

  | stadio | tempo | % |
  |---|---|---|
  | 1 statistiche | 0,47–0,60 s | 3–4 % |
  | 2 z-score (con first touch di Z) | 2,0–2,1 s | 14–15 % |
  | 3a covarianza (a blocchi), 250 GFLOP | 11,0–11,3 s (~22 GFLOP/s) | 78–80 % |
  | 3b power iteration (16 iterazioni) | 0,0024–0,0028 s | 0,02 % |
  | 3c proiezione | 0,36–0,38 s | 2,5–2,7 % |
  | **totale** | **14,1–14,2 s** | |

  - La covarianza domina (~80 %): è lo stadio su cui il parallelismo conta di più; gli stadi limitati dalla memoria sono ~20 % → per Amdahl lo speedup totale sarà limitato da quanto scalano.
- **Validazione** su 2·10⁵ × 500 (`data/synthetic_d500_val.bin`, stessa D, memoria gestibile per gli script Python): statistiche, normalizzazione, covarianza e PCA **tutte superate**; |correlazione| nel gruppo 0,77–0,92, fuori ≤ 0,008; λ₂/λ₁ = 0,13; correlazione proiezione–segnale orbitale −0,99 (segno arbitrario dell'autovettore).
- **Nota sulla cache**: con D = 500 il triangolo di C occupa ~1 MB, non sta più in L1 (48 KB) ed è al limite della L2 di un P-core → le prestazioni della covarianza a blocchi scendono da ~30 GFLOP/s (D = 400) a ~22. Tiling di C **[deciso: non fatto]**: la traccia chiede XᵀX a blocchi, che c'è; ottimizzare il nucleo verso un GEMM (tiling di C, micro-kernel) è un lavoro diverso dagli obiettivi del corso (OpenMP + SIMD). Va citato in Discussion come miglioramento possibile (la covarianza arriva al 48 % del picco AVX2 in sequenziale, P13).
- Dichiarare nella relazione che D = 500 è una scelta per il requisito dei tempi (i dati ESA hanno 76 canali); i risultati ESA saranno presentati a parte.

### P1 – Stadio 1 parallelo: statistiche con riduzioni su array **[deciso]**
- Funzione `stats_two_pass_corrected_par` (`src/stats.cpp`): stesse formule della sequenziale corretta, solo double.
- **Strategia**:
  - una sola regione `omp parallel` per le due passate (i thread si creano una volta);
  - passata 1: `omp for schedule(runtime)` sulle **righe** + `reduction(+ : s[:D]) reduction(min : lo[:D]) reduction(max : hi[:D])`: ogni thread ha copie private degli array di D elementi (inizializzate a 0, +∞, −∞), il runtime le combina alla fine del ciclo → niente race, niente `critical` nel ciclo;
  - ciclo interno sulle colonne con `omp simd` (report gcc: vettorizzato a 32 byte = 4 double AVX2);
  - barriera implicita a fine `omp for` → poi `omp single` divide per N (D valori soli, inutile dividerli tra thread);
  - passata 2: stessa struttura con `reduction(+ : q[:D], c[:D])`; correzione finale sequenziale (D valori).
- **Correttezza**: differenza relativa massima seq/par ~3–5·10⁻¹⁴ (l'ordine delle somme cambia: ogni thread somma un blocco di righe, poi si sommano i blocchi) → arrotondamento, non errore. Con 1 thread differenza esattamente 0. `validate_stats.py` sui risultati paralleli: superato.
- **ThreadSanitizer + Archer** (regola del corso), build separata `build-tsan/` con clang++ `-fsanitize=thread -g -O1`, matrice 20 000 × 100, 4 thread:
  - prima prova: 1 avviso dentro `pthread_mutex_lock` di `libomp` = **falso positivo** del runtime OpenMP non instrumentato (Archer stesso suggerisce `TSAN_OPTIONS=ignore_noninstrumented_modules=1`);
  - con quell'opzione: **0 avvisi**;
  - controllo che lo strumento funzioni: un programma con `s += i` in `parallel for` senza `reduction` viene segnalato come data race; verificato anche che le funzioni parallele del nostro codice contengono le chiamate di instrumentazione `__tsan_*`.
  - Comando:
    ```
    TSAN_OPTIONS=ignore_noninstrumented_modules=1 OMP_TOOL_LIBRARIES=/usr/lib/llvm-21/lib/libarcher.so \
    OMP_NUM_THREADS=4 ./build-tsan/stats data/synthetic_tsan.bin
    ```
  - I tempi sotto TSan non hanno significato (instrumentazione) e non vanno riportati.
- **Scoperta: schedule di default con `schedule(runtime)`**: se `OMP_SCHEDULE` non è impostata, libgomp (gcc) usa **`dynamic,1`** (stampato: schedule=2, chunk=1) → 1 riga per volta presa da una coda condivisa: speedup 1,3–1,5 invece di 4,4 (8 thread, 10⁶ × 100). **[deciso]** impostare sempre `OMP_SCHEDULE` esplicitamente negli esperimenti. Da usare nella relazione come esempio di overhead di scheduling (chunk troppo piccolo).
- **Strumento di misura**: `src/timing.hpp` → `time_runs(f, warmup=2, runs=5)`: 2 esecuzioni di riscaldamento scartate, 5 misurate con `steady_clock`, mediana/media/dev. std (campionaria)/min/max. Il programma `stats` misura sequenziale e parallelo nella stessa esecuzione e stampa speedup (sulle mediane) e differenza massima.
- **Prima misura** (`OMP_SCHEDULE=static`, mediane, sequenziale ≈ 0,09–0,13 s per 10⁶ × 100 e ≈ 0,45–0,50 s per 10⁶ × 500):

  | thread | 10⁶ × 100 parallelo | speedup | 10⁶ × 500 parallelo | speedup |
  |---|---|---|---|---|
  | 1 | 0,085 s | 1,06 | 0,55 s | 0,87 |
  | 2 | 0,053 s | 2,4 | 0,22 s | 2,2 |
  | 4 | 0,036 s | 3,3 | 0,17 s | 2,7 |
  | 8 | 0,029 s | 3,6 | 0,126 s | 4,0 |
  | 16 | 0,045 s | 2,4 | 0,144 s | 3,2 |

  - **[ipotesi → confermata]** (misure finali: 65 GB/s a 16 thread = tetto read) lo speedup si ferma a ~4: lo stadio è **limitato dalla banda di memoria**. Con 8 thread su 10⁶ × 500: 2 passate × 4 GB in 0,126 s ≈ **63 GB/s**, vicino alla banda teorica di una DDR5 a due canali (verificato in P9: DDR5-5200 a due canali, teorico 83,2 GB/s, misurato 55–65 GB/s). Il sequenziale legge ~17 GB/s: un solo core non satura la memoria, qualche thread sì, poi aggiungere thread non serve.
  - **[ipotesi, superata]** nelle misure finali da 8 a 16 thread non peggiora più ma non migliora quasi (0,166 → 0,159 s): la banda è già finita. Ipotesi originale: con 16 thread peggiora: hyperthreading (due thread sullo stesso core non aumentano la banda) + E-core più lenti con `static` (squilibrio) + più copie private da combinare.
  - Speedup con 2 thread > 2 su 10⁶ × 100: misure rumorose (dev. std del sequenziale fino a 0,026 s, WSL + altre applicazioni). → **fatto** (Fase 7, `results/final/20261217-1354/`).
- → **fatto** (P2, P6, P7, P8 e misure finali). Varianti da confrontare (richieste dalla traccia): somme parziali per thread scritte a mano (+ combinazione con `critical` / `atomic`), con e senza padding (`alignas(64)`) per il false sharing; layout per colonne; schedule static/dynamic/guided con chunk diversi; build senza SIMD (`-fno-tree-vectorize`).

### P2 – Strategie di riduzione e false sharing (somma per colonna) **[deciso]**
- **Perché**: la traccia chiede "critical vs atomic vs reduction", "riduzioni su array vs somme parziali per thread" e false sharing con padding/`alignas`. Per confrontare solo il modo in cui i thread uniscono i risultati, si isola il kernel della passata 1: somma per colonna `out[j] = Σ_i X(i, j)` (min e max seguono lo stesso schema, ma OpenMP non ha un `atomic` min/max semplice → confronto sulle somme).
- **Codice**: `src/column_sums.hpp/.cpp` (varianti), `src/reduction_variants_main.cpp` (programma `reduction_variants <matrice> [csv] [varianti...]`), `scripts/run_reduction_variants.sh` (usa `scripts/run_threads.sh`; 1, 2, 4, 8, 16 thread, `OMP_SCHEDULE=static`, CSV in `results/`).
- **Varianti**:
  1. `reduction`: `reduction(+ : out[:D])` (copie private gestite dal runtime);
  2. `local_critical`: array locale per thread (dichiarato dentro la regione parallela) + unione in `critical`;
  3. `local_atomic`: array locale + unione con un `atomic` per elemento;
  4. `atomic_every`: `atomic` su ogni addizione del ciclo principale (lenta apposta: N·D operazioni atomiche su D valori condivisi);
  5. `shared_interleaved`: somme parziali in un array condiviso `partial[j·T + t]` → accumulatori di thread diversi nella stessa linea di cache (false sharing massimo);
  6. `shared_packed`: `partial[t·D + j]`, blocchi attaccati → condivisa solo la linea al confine tra due blocchi (D = 100 → 800 B = 12,5 linee);
  7. `shared_padded`: blocchi di S = D arrotondato a multiplo di 8 double (64 B), array allineato a 64 B → nessuna linea condivisa.
- **Correttezza**: tutte le varianti uguali al sequenziale entro 1,1·10⁻¹³ (relativa). **ThreadSanitizer + Archer**: 0 avvisi su tutte (4 thread, 20 000 × 100). Nota: `atomic_every` non ha race (è corretta, solo lenta); `shared_*` non ha race perché ogni thread scrive solo nei suoi elementi — il false sharing è un problema di **prestazioni**, non di correttezza, e TSan non lo vede.
- **Risultati** (mediane in secondi, 5 esecuzioni + 2 di warm-up, static; `results/reduction_variants_d100.csv`, `results/reduction_variants_d500.csv`):

  10⁶ × 100:

  | variante | 1 | 2 | 4 | 8 | 16 |
  |---|---|---|---|---|---|
  | seq | 0,067 | | | | |
  | reduction | 0,070 | 0,049 | 0,028 | 0,016 | 0,032 |
  | local_critical | 0,061 | 0,045 | 0,017 | 0,016 | 0,030 |
  | local_atomic | 0,077 | 0,035 | 0,029 | 0,016 | 0,024 |
  | atomic_every | 0,62 | 1,85 | 1,79 | 1,41 | 1,50 |
  | shared_interleaved | 0,073 | 0,24 | 0,52 | 0,58 | 0,36 |
  | shared_packed | 0,062 | 0,030 | 0,020 | 0,016 | 0,021 |
  | shared_padded | 0,073 | 0,031 | 0,019 | 0,016 | 0,020 |

  10⁶ × 500 (senza `atomic_every`, troppo lenta):

  | variante | 1 | 2 | 4 | 8 | 16 |
  |---|---|---|---|---|---|
  | seq | 0,32 | | | | |
  | reduction | 0,32 | 0,108 | 0,083 | 0,072 | 0,075 |
  | local_critical | 0,25 | 0,124 | 0,084 | 0,071 | 0,073 |
  | local_atomic | 0,31 | 0,140 | 0,090 | 0,074 | 0,076 |
  | shared_interleaved | 0,28 | 0,46 | 1,64 | 2,05 | 1,10 |
  | shared_packed | 0,31 | 0,131 | 0,084 | 0,073 | 0,082 |
  | shared_padded | 0,33 | 0,121 | 0,105 | 0,073 | 0,079 |

- **Interpretazione**:
  - `reduction`, `local_critical`, `local_atomic` **equivalenti**: l'unione costa T·D addizioni (al massimo 16 × 500 = 8000), nulla rispetto alle N·D = 5·10⁸ del ciclo → `critical` vs `atomic` non conta **se** si sincronizza una volta per thread. La `reduction` di OpenMP fa la stessa cosa in modo automatico → scelta per il codice finale (più semplice, stesso tempo).
  - Tutte si fermano a ~4,5× (d500: 0,072 s → una passata da 4 GB a ~55 GB/s): limite della **banda di memoria**, coerente con P1.
  - `atomic_every`: con 1 thread 9× più lenta del sequenziale (ogni `atomic` su double = ciclo compare-and-swap, niente SIMD); con 2 thread ancora 3× peggio (i thread si contendono le stesse linee di cache, che "rimbalzano" tra i core) → **sincronizzare dentro il ciclo caldo è da evitare**.
  - `shared_interleaved`: con 1 thread va come le altre (stesso lavoro), con più thread diventa **8–28× più lenta** di `shared_padded` pur facendo le stesse operazioni → è il costo del **false sharing**: ogni scrittura invalida la linea nella cache degli altri core (protocollo di coerenza MESI).
  - `shared_packed` vs `shared_padded`: **differenza trascurabile** (entro il rumore). Ogni thread ha D valori contigui: condivide con il vicino solo 1 linea su ~13 (D = 100) o ~63 (D = 500) → il false sharing al confine pesa poco. Il padding serve davvero quando i dati per thread sono piccoli (pochi valori → tutta la linea condivisa), come in `interleaved`.
  - 16 thread spesso peggio di 8: hyperthreading ed E-core non aggiungono banda (vedi P1).
- → **fatto**: `results/figures/reductions.pdf` dalle misure finali.

### P3 – Stadio 2 parallelo: normalizzazione **[deciso]**
- `zscore_par`, `minmax_par` (`src/normalize.cpp`): stesso ciclo della sequenziale (`out = (x − offset) · scale`), con `omp parallel for schedule(runtime)` sulle righe e `omp simd` sulle colonne (vettorizzato, report gcc).
  - Ogni riga è indipendente: **nessuna riduzione, nessuna sincronizzazione** nel ciclo (problema "embarrassingly parallel").
  - Struttura del codice: una funzione template `affine_columns<Parallel>` con un ciclo per riga in comune; con `if constexpr` la versione sequenziale resta un ciclo semplice **senza runtime OpenMP**. Scartata l'alternativa `#pragma omp parallel for if(Parallel)`: anche con `if(false)` passa dal runtime (squadra di 1 thread, e con `schedule(runtime)` di default `dynamic,1`) → il riferimento sequenziale non sarebbe stato "puro".
- **Correttezza**: ogni elemento è calcolato con le stesse operazioni, solo da un thread diverso, e non si combinano risultati parziali → output **identico bit per bit** al sequenziale (verificato con un checksum su tutti i bit dell'output, così in memoria c'è una sola matrice di output alla volta: con 10⁶ × 500 tre matrici da 4 GB non starebbero). `validate_normalize.py` sui risultati paralleli: superato. ThreadSanitizer + Archer: 0 avvisi.
- **Programma** `normalize <matrice> [--csv FILE] [--save PREFISSO]`: per ogni funzione due misure:
  - **first touch**: 3 esecuzioni, ognuna su un output **appena allocato** → include i page fault della prima scrittura;
  - **steady**: 2 warm-up + 5 misure sullo stesso output già scritto.
  - Stampa anche la banda "utile" = 2·N·D·8 byte (lettura di X + scrittura dell'output) / tempo.
- **Script generico** `scripts/run_threads.sh <csv> <comando...>`: esegue il comando con 1, 2, 4, 8, 16 thread, `OMP_SCHEDULE` (default `static`). `run_reduction_variants.sh` ora lo usa.
- **Risultati** (mediane; `results/normalize_d100.csv`, `results/normalize_d500.csv`), 10⁶ × 500, z-score (min-max quasi uguale):

  | thread | 1 | 2 | 4 | 8 | 16 |
  |---|---|---|---|---|---|
  | steady, parallelo | 0,447 s | 0,260 s | 0,188 s | **0,152 s** | 0,158 s |
  | banda utile | 18 GB/s | 31 GB/s | 43 GB/s | **53 GB/s** | 51 GB/s |
  | first touch, parallelo | 1,65 s | 0,83 s | 0,46 s | 0,47 s | **0,28 s** |

  - Sequenziale: steady ~0,41–0,47 s (17–20 GB/s), first touch ~1,7 s.
  - **Speedup steady ~2,8×** (8 thread), poi fermo: stadio **limitato dalla banda di memoria** (~1 sottrazione + 1 moltiplicazione ogni 16 byte). Banda utile ~53 GB/s; con il *write-allocate* (la linea di output viene prima letta, poi scritta) il traffico vero è ~1,5× → ~80 GB/s → verificato in P9: STREAM `scale` misura ~48–55 GB/s con la stessa convenzione, quindi lo z-score è al limite.
  - Speedup più basso delle statistiche (P1, ~4×): qui si scrive anche, e le scritture costano più delle letture.
  - **First touch scala meglio (~6× con 16 thread)**: i page fault sono gestiti dal kernel in parallelo, uno per thread, ed è lavoro di CPU (azzerare la pagina, aggiornare le tabelle) più che di banda. Con un solo nodo NUMA (WSL) il first touch non decide *dove* sta la memoria, ma conta comunque che la prima scrittura avvenga in parallelo.
  - **Conseguenza per la pipeline** **[deciso]**: l'output Z va scritto la prima volta dal ciclo parallelo (niente inizializzazione sequenziale, es. `std::fill` o `std::vector<double>(n)` che azzera), così i page fault si dividono tra i thread.
  - Il sequenziale misurato in esecuzioni diverse varia (0,41–0,63 s): turbo/temperatura e WSL → nelle misure finali calcolare lo speedup sul sequenziale della stessa esecuzione e ripetere più volte.

### P4 – Stadio 3a parallelo: covarianza **[deciso]**
- Tutte le versioni parallele usano lo stesso **kernel a blocchi** del sequenziale (`add_block`: 4 righe di Z insieme, solo triangolo superiore, un intervallo di righe j di C), così il confronto riguarda solo la strategia parallela.
- **Due modi di dividere il lavoro**:
  1. **Dividere le righe di Z** (`omp for schedule(runtime)` sui blocchi di 4 righe). Ogni thread contribuisce a **tutti** gli elementi di C → i risultati parziali vanno uniti:
     - `par_critical`: matrice D × D privata per thread (allocata e azzerata dal thread stesso → first touch del proprietario), sommata a C in una sezione `critical` alla fine;
     - `par_reduction`: `reduction(+ : c[:D*D])`, stessa idea gestita dal runtime (con D = 500 ogni copia privata è 2 MB: funziona, **[da verificare]** se gcc la mette sullo stack dei thread; con D molto grande potrebbe servire `OMP_STACKSIZE`);
     - `par_atomic`: una sola C condivisa, ogni blocco calcola il suo contributo in privato e lo aggiunge con `omp atomic` per elemento (lenta apposta: N/4 · D²/2 operazioni atomiche).
  2. **Dividere le righe di C** (`par_cols`, indice j): ogni elemento di C ha un solo proprietario → **nessuna unione, nessuna sincronizzazione su C**. Ma ogni thread deve leggere tutta Z: per non rileggerla dalla RAM T volte, Z è processata a **tile di 256 righe** (D = 500: 1 MB) su cui lavorano tutti i thread insieme (tile condivisa in cache), con la barriera implicita dell'`omp for` alla fine di ogni tile.
     - La barriera serve anche alla correttezza con schedule dinamici: senza, un thread in anticipo sulla tile successiva potrebbe aggiornare la stessa riga j di un altro thread ancora sulla tile precedente (race). Con `static` puro l'assegnazione j → thread è la stessa a ogni tile, ma la barriera la teniamo comunque.
     - **Squilibrio di carico**: la riga j del triangolo ha D − j elementi → con `static` (blocchi contigui di j) il primo thread ha molto più lavoro dell'ultimo. È la versione su cui confrontare gli schedule.
- **Correttezza**: tutte le versioni uguali a `blocked_seq` entro 9·10⁻¹⁴ (le versioni sulle righe cambiano l'ordine delle somme; `par_cols` dà **0 esatto**: ogni elemento è sommato nello stesso ordine del sequenziale). Validazione NumPy (`validate_covariance.py`) su 2·10⁵ × 500 per `par_reduction` e `par_cols`: superata. ThreadSanitizer + Archer: 0 avvisi su tutte e quattro, con `static` e con `dynamic,1`.
- **Programma** `covariance <matrice> [--csv FILE] [--save PREFISSO] [varianti...]` (varianti: `naive_seq blocked_seq par_critical par_reduction par_atomic par_cols`); prima calcola stadi 1-2 (non cronometrati) e libera X, così in memoria resta solo Z; 1 warm-up + 5 misure (ogni esecuzione a D = 500 dura ~11 s); confronto con `blocked_seq`.
- **Risultati 10⁶ × 100** (mediane in s, `static`; `results/covariance_d100.csv`; sequenziale a blocchi 0,44 s = 23 GFLOP/s):

  | variante | 1 | 2 | 4 | 8 | 16 |
  |---|---|---|---|---|---|
  | par_critical | 0,437 | 0,227 | 0,110 | 0,091 | **0,084** |
  | par_reduction | 0,445 | 0,224 | 0,120 | 0,088 | **0,083** |
  | par_cols | 0,759 | 0,539 | 0,326 | 0,244 | 0,363 |
  | par_atomic | 9,83 | 5,42 | 3,51 | 3,04 | 2,59 |

  - `critical` = `reduction`: speedup **5,3×** con 16 thread (~120 GFLOP/s), meglio degli stadi 1-2 (~3–4,5×): la covarianza fa ~D/2 operazioni per ogni valore letto → limitata dal calcolo, non dalla banda → scala di più (vedi roofline, P13).
  - Unire T matrici D × D costa poco (16 × 10⁴ addizioni contro 10¹⁰).
  - `par_atomic`: con 1 thread **22× più lenta** del sequenziale (operazione atomica = compare-and-swap, niente SIMD, niente registri), poi migliora con i thread ma resta 30× più lenta delle altre.
  - `par_cols`: con 1 thread già 1,7× più lenta del sequenziale (ciclo su k corto per i j grandi, chiamata del kernel per una sola riga j) e scala male: con D = 100 ogni tile ha poco lavoro (~20 µs per thread) rispetto al costo della barriera e allo squilibrio. Con `dynamic,1` a 8 thread 0,169 s invece di 0,241 (vedi schedule sotto).
- **Risultati 10⁶ × 500** (lo stadio più pesante della pipeline; `results/covariance_d500*.csv`; sequenziale a blocchi **10,76 s** = 23,3 GFLOP/s, dev. std 0,04 s):

  | variante (`static`) | 1 | 2 | 4 | 8 | 16 |
  |---|---|---|---|---|---|
  | par_critical | 10,77 s | 5,42 s | 2,73 s | **2,02 s** | 2,07 s |
  | par_reduction | 10,34 s | 5,38 s | 2,69 s | 2,03 s | 2,74 s |
  | par_cols | 16,27 s | 12,22 s | 7,34 s | 5,08 s | 6,40 s |
  | GFLOP/s `par_critical` | 23 | 46 | 92 | 124 | 121 |

  - Da 1 a 4 thread **speedup quasi ideale** (2,0× e 3,9×): stadio limitato dal calcolo, i thread non si ostacolano.
  - Da 4 a 8 thread solo 1,35× in più, 16 thread niente. **[ipotesi, non verificabile]** (sotto WSL 2 la topologia è nascosta e l'affinità non ha effetto affidabile, P11; da presentare come ipotesi) i primi thread vanno sui P-core; oltre, E-core (più lenti) e hyperthreading (due thread sullo stesso core si dividono le unità FMA) → con `static` le parti uguali finiscono in tempi diversi: tutti aspettano il più lento.
  - `par_atomic` non misurata a D = 500 (troppo lenta: ~25 volte più operazioni atomiche che a D = 100).
- **Schedule** (8 thread, 10⁶ × 500, mediane; `results/covariance_d500_schedules.csv`):

  | schedule | static | static,1 | dynamic,1 | dynamic,8 | guided |
  |---|---|---|---|---|---|
  | par_critical | 2,04 s | 2,06 s | 1,79 s | **1,75 s** | 2,01 s |
  | par_cols | 4,83 s | 4,22 s | **2,65 s** | 2,80 s | 4,89 s |

  - `par_critical` con `dynamic`: **6,1×** invece di 5,3×. I blocchi di righe hanno tutti lo stesso lavoro, quindi lo squilibrio non viene dai dati ma dai **core diversi** (P/E, hyperthreading): con `dynamic` chi è più veloce prende più blocchi. Il costo di `dynamic` è trascurabile qui: un blocco di 4 righe = 4 · 125 000 FMA, molto più del costo di prendere un blocco dalla coda. Conferma l'ipotesi del setup su P-core/E-core.
  - `par_cols`: `dynamic,1` **1,8× meglio** di `static`: qui lo squilibrio viene dai dati (riga j del triangolo = D − j elementi). `static,1` (round robin) aiuta solo un po' perché non compensa i core diversi; `guided` dà blocchi grandi all'inizio, cioè proprio i j piccoli più pesanti → come `static`.
  - Anche con lo schedule migliore `par_cols` resta 1,5× più lenta di `par_critical`: costo della barriera a ogni tile (3900 tile) e kernel meno efficiente (una riga j per chiamata).
- **[deciso]** per la pipeline: **`par_reduction`** (o `par_critical`, stesso tempo) con `schedule(dynamic,8)` come valore consigliato di `OMP_SCHEDULE` per questo stadio. Si sceglie `reduction` per semplicità del codice; `critical` resta nel confronto.
- Picco di calcolo: fatto in P10 (sequenziale 23 GFLOP/s = ~47 % del picco misurato di un core); roofline: fatto in P13.

### P5 – Stadi 3b-3c paralleli e pipeline completa **[deciso]**
- **Prodotto scalare con SIMD in entrambe le versioni** (`dot` in `src/pca.cpp`, usato da mat-vec, quoziente di Rayleigh e proiezione):
  - Scoperta dal report di vettorizzazione: nel ciclo `s += a[k] * b[k]` gcc vettorizza le moltiplicazioni ma deve fare le **somme in ordine**, una dopo l'altra (l'addizione in virgola mobile non è associativa; senza `-ffast-math` non può riordinarle).
  - `#pragma omp simd reduction(+ : s)` dà il permesso: 4 somme parziali in un registro AVX2, unite alla fine.
  - **[deciso]** usarlo anche nel **sequenziale**: il riferimento sequenziale deve essere il miglior codice a un thread (SIMD compreso), altrimenti lo speedup misurerebbe anche la vettorizzazione. Effetto: power iteration sequenziale a D = 500 da ~2,5 ms a ~0,8 ms; risultati diversi solo nelle ultime cifre (validazione ripetuta: superata).
- **`power_iteration_par`**: **una sola regione parallela** per tutte le iterazioni; ogni thread esegue lo stesso ciclo sui passi; in ogni passo tre `omp for` (`schedule(static)`):
  1. mat-vec `w = C v`, righe di C divise tra i thread (ogni `w[j]` ha un solo scrittore);
  2. norma: `reduction(+ : norm_sq)` su una variabile condivisa;
  3. normalizzazione e variazione `‖v_k − v_{k−1}‖`: `reduction(+ : change_sq)`.
  - Le **barriere implicite** a fine `omp for` separano le fasi (w completo prima della norma, norma completa prima di dividere).
  - Ogni thread legge gli stessi `norm_sq` e `change_sq` → **stessa decisione** di fermarsi in tutti i thread (se un thread uscisse dal ciclo e un altro no, il programma si bloccherebbe su una barriera).
  - Le somme condivise vanno azzerate per il passo dopo, ma **solo quando tutti le hanno lette**: `omp barrier` esplicita, poi `omp single` che azzera (con la sua barriera implicita). Barriere per passo: 5.
  - Caso C·v = 0: tutti i thread vedono la stessa norma nulla ed escono insieme; il flag è scritto in un `omp single` (scriverlo da tutti i thread sarebbe una race, anche se innocua) e l'eccezione è lanciata **fuori** dalla regione parallela (un'eccezione non può uscire da una regione OpenMP).
  - Inizio, fissaggio del segno e quoziente di Rayleigh restano sequenziali (D valori).
- **`project_par`**: `omp parallel for` sulle righe di Z, un `dot` per riga: nessuna sincronizzazione.
- **Pipeline parallela** (`pca`, `src/pca_main.cpp`): stats corrette par → z-score par → covarianza `par_reduction` → power iteration par → proiezione par.
  - **Schedule per stadio** impostato dal programma con `omp_set_schedule` (un'unica `OMP_SCHEDULE` non va bene per tutti): `static` per gli stadi limitati dalla memoria, `dynamic,8` per la covarianza (vedi P4).
  - 1 esecuzione di warm-up (fa anche il first touch di Z) + 5 misurate, tempo per stadio (mediana, dev. std); `--seq`/`--par`, `--csv`, `--save`.
- **Correttezza**: seq vs par: autovettore 9·10⁻¹⁵, λ₁ 10⁻¹³, proiezione 8·10⁻¹⁴. `validate_pca.py` sui risultati paralleli (10⁶ × 100 e 2·10⁵ × 500): superato. ThreadSanitizer + Archer sulla pipeline parallela: 0 avvisi.
- **Risultati 10⁶ × 500** (mediane; `results/pipeline_d500.csv`):

  | stadio | seq | 1 | 2 | 4 | 8 | 16 | speedup 16 |
  |---|---|---|---|---|---|---|---|
  | 1 statistiche | 0,451 | 0,418 | 0,224 | 0,158 | 0,141 | 0,137 | 3,3× |
  | 2 z-score | 0,415 | 0,413 | 0,262 | 0,188 | 0,150 | 0,155 | 2,7× (8 thr: 2,8×) |
  | 3a covarianza | 9,870 | 10,519 | 5,395 | 2,496 | 1,928 | 1,749 | **5,6×** |
  | 3b power iteration | 0,0008 | 0,0009 | 0,0005 | 0,0003 | 0,0003 | 0,0004 | 1,8× (4 thr: 2,6×) |
  | 3c proiezione | 0,221 | 0,240 | 0,125 | 0,081 | 0,072 | 0,067 | 3,3× |
  | **totale** | **10,91** | 11,60 | 6,01 | 2,93 | 2,29 | **2,11** | **5,2×** |

- **Risultati 10⁶ × 100** (`results/pipeline_d100.csv`): totale 0,578 s → 0,155 s (**3,7×**); covarianza 5,8×; power iteration **più lenta** in parallelo (0,15× con 16 thread: ~25 µs di lavoro contro 5 barriere per passo).
- **Interpretazione**:
  - La covarianza (90 % del sequenziale) scala di più → lo speedup totale (5,2×) è vicino al suo.
  - **Amdahl**: con 16 thread gli stadi limitati dalla memoria (1, 2, 3c) pesano 0,36 s su 2,11 s = 17 % del tempo parallelo, contro l'8 % del sequenziale → diventano la parte che limita.
  - Power iteration: con D = 100 l'overhead delle barriere supera il lavoro (peggiora); con D = 500 (250 000 FMA per passo) un piccolo guadagno fino a 4 thread. In ogni caso pesa < 0,05 % → irrilevante per il totale (Amdahl), come previsto in D6.
  - 1 thread parallelo leggermente più lento del sequenziale (11,6 vs 10,9 s): overhead del runtime e copie private della riduzione.
  - Il sequenziale "steady" (senza first touch) è **10,9 s**, contro i 14,1 s di D7 (che includeva il first touch di Z e il `dot` non vettorizzato) → requisito ≥ ~10 s ancora rispettato, ma di poco. **[deciso] si resta a 10⁶ × 500**: aumentare N darebbe solo margine sul requisito ("~10 s" è indicativo) e non aiuta l'integrazione dei dati ESA, che hanno un problema diverso: la dimensione. Stima ESA Mission1 (76 canali, 14 anni, 1 campione ogni 30 s): N ≈ 14 · 365,25 · 86 400 / 30 ≈ 1,47·10⁷ righe → 8,9 GB per matrice: X + Z = 18 GB non stanno nei ~15 GiB di WSL. Covarianza ESA: N·D·(D+1) ≈ 86 GFLOP → ~4 s sequenziale; gli stadi limitati dalla memoria (~9 GB per passata) pesano molto di più che sui sintetici. Per ESA: scelto lo z-score in-place (P14).
- → **tutto fatto**: grafici (`results/figures/`), misure finali (Fase 7), build senza SIMD (P6), STREAM (P9), roofline (P13). Weak scaling **escluso** (extra della traccia, Fase 7).

### P6 – Con e senza vettorizzazione (SIMD) **[deciso]**
- **Come si spegne davvero SIMD**:
  - `-fno-tree-vectorize` da solo **non basta**: con `-fopenmp` i cicli con `#pragma omp simd` vengono vettorizzati lo stesso (è una richiesta esplicita). Misurato con `-fopt-info-vec-optimized`: con il solo flag restano vettorizzati 8 cicli in `stats.cpp`, 6 in `normalize.cpp`, 5 in `pca.cpp` (0 in `covariance.cpp`, che non usa `omp simd`).
  - **[deciso]** tutte le richieste esplicite passano da due macro (`src/simd.hpp`): `OMP_SIMD` e `OMP_SIMD_REDUCTION(...)`. L'opzione CMake `-DENABLE_SIMD=OFF` aggiunge `-fno-tree-vectorize` e definisce `DISABLE_SIMD`, che svuota le macro → **0 cicli vettorizzati** in tutti i file (verificato).
  - Build di confronto: `cmake -S . -B build-novec -DENABLE_SIMD=OFF`.
- **Report di vettorizzazione**: `scripts/vectorization_report.sh` → `results/vectorization_report.txt` (cicli vettorizzati e motivo dei non vettorizzati, per file). Cicli caldi:
  - statistiche: cicli interni sulle colonne (passata 1 e 2) vettorizzati a 32 byte (4 double AVX2);
  - normalizzazione: ciclo sulle colonne, 32 byte;
  - covarianza: ciclo su k del kernel a blocchi (`covariance.cpp:39`) vettorizzato a 32 byte **automaticamente** (nessun pragma: accessi contigui + `__restrict`);
  - `dot`: vettorizzato grazie a `omp simd reduction` (senza, gcc vettorizzerebbe solo i prodotti e farebbe le somme in ordine).
  - I "missed" nel report sono soprattutto cicli esterni (righe, blocchi) e cicli brevi: atteso, non vanno vettorizzati.
- **Correttezza** della build senza SIMD: `validate_pca.py` e `validate_normalize.py` superati; seq vs par come nella build normale.
- **Misure** (10⁶ × 500, mediane, `results/pipeline_d500_simd.csv` e `results/pipeline_d500_nosimd.csv`, stesse condizioni, una dopo l'altra):

  | stadio | seq con SIMD | seq senza | guadagno SIMD (seq) | guadagno SIMD (8 thread) |
  |---|---|---|---|---|
  | 1 statistiche | 0,57 s | 0,99 s | **1,7×** | 1,0× |
  | 2 z-score | 0,50 s | 0,54 s | 1,1× | 0,9× |
  | 3a covarianza | 10,79 s | 26,01 s | **2,4×** | 1,8× |
  | 3b power iteration | 0,0011 s | 0,0025 s | 2,4× | 2,1× |
  | 3c proiezione | 0,32 s | 0,41 s | 1,3× | 0,9× |
  | **totale** | **12,1 s** | **27,7 s** | **2,3×** | 1,7× |

- **Interpretazione**:
  - **Covarianza (calcolo)**: SIMD vale **2,4×** (teorico 4× con 4 double per istruzione; il resto si perde in letture di C, cicli corti vicino alla diagonale, frequenza AVX). Resta ~2× anche in parallelo: SIMD e thread si **moltiplicano** quando il limite è il calcolo.
  - **Z-score (memoria)**: SIMD non serve **già con 1 thread** (1,1×): anche senza SIMD un core legge quasi quanto la RAM gli dà per un'operazione così semplice.
  - **Statistiche**: 1,7× con 1 thread (3 operazioni per valore: somma, min, max → un po' di calcolo), ma **nessun guadagno in parallelo**: con più thread la RAM è satura e le istruzioni vettoriali aspettano i dati come le scalari.
  - **Conseguenza sullo speedup**: senza SIMD gli stadi scalano "meglio" (statistiche 6× invece di 3×, totale 5,7× invece di 4,2×) **solo perché il sequenziale è più lento**: lo speedup va sempre letto insieme al tempo assoluto. Il guadagno complessivo rispetto al codice più semplice (sequenziale senza SIMD, 27,7 s) è ~**9,6×** (SIMD + 8 thread, 2,88 s).
  - Per il roofline: SIMD alza il "tetto" del calcolo, non quello della memoria.
- **Attenzione al rumore**: in questa sessione la build con SIMD è risultata più lenta delle misure di P5 (sequenziale 12,1 contro 10,9 s; 16 thread 3,09 contro 2,11 s), e la power iteration con 16 thread ha una mediana anomala (0,30 s invece di ~0,0004 s). **[ipotesi]** macchina non scarica (altre applicazioni aperte) e, con 16 thread su 16 thread hardware, un thread sospeso dal sistema operativo blocca tutti alla barriera. → **fatto** nelle misure finali (Fase 7): macchina scarica, alimentatore, risparmio energia spento, SIMD e no-SIMD nella stessa esecuzione dello script. La causa "thread sospeso alla barriera" è stata poi **verificata** con `OMP_WAIT_POLICY=passive` (Fase 7, `par_cols`).

### P7 – Layout e ordine di accesso: per righe, per colonne, AoS / SoA **[deciso]**
- **Domanda della traccia**: accesso row-major vs column-major (cache e vettorizzazione), AoS vs SoA.
- **Corrispondenza con i nostri dati**:
  - la tabella row-major (riga i = un istante, tutti i D sensori contigui) è un **AoS** (*array of structures*): un array di "record", uno per istante;
  - la tabella column-major (colonna j = un sensore, tutti gli N istanti contigui) è un **SoA** (*structure of arrays*): un array per sensore.
- **Tre varianti** delle statistiche corrette a due passate (`src/layout.hpp/.cpp`, programma `layout <matrice> [csv] [varianti...]`):
  1. `rows`: row-major letto per righe (la versione della pipeline, P1; in parallelo serve la riduzione su array);
  2. `bycols`: row-major letto **colonna per colonna**: valori consecutivi di una colonna distano D double (800 B con D = 100, 4000 B con D = 500) → ogni valore in una cache line diversa, e con D = 500 quasi uno per pagina da 4 KB;
  3. `colmajor`: copia column-major (trasposta, `to_column_major`) letta per colonne: ogni colonna contigua.
  - Nelle versioni per colonne il parallelismo è **sulle colonne** (`omp for` su j): ogni thread possiede colonne intere → **nessuna riduzione**; ogni colonna è calcolata come in sequenziale (`omp simd` con `reduction` su somma, min, max).
  - `transpose`: misura a parte il costo della conversione a column-major (parallela, a blocchi di 64 righe).
- **Correttezza**: tutte le varianti uguali a `rows_seq` entro 5·10⁻¹⁴. ThreadSanitizer + Archer (static e dynamic,1): 0 avvisi. (Nella build TSan clang avvisa che a `-O1` non vettorizza i cicli `omp simd`: irrilevante, quella build non si misura.)
- **Risultati** (mediane, static; `results/layout_d100.csv`, `results/layout_d500.csv`):

  10⁶ × 500:

  | variante | 1 thread | 2 | 4 | 8 | 16 | GB/s utili (16) |
  |---|---|---|---|---|---|---|
  | rows (AoS per righe) | 0,42 s (seq) / 0,47 | 0,27 | 0,19 | 0,155 | 0,165 | 49 |
  | colmajor (SoA per colonne) | 0,88 s (seq) / 0,75 | 0,37 | 0,21 | 0,165 | **0,141** | 57 |
  | bycols (AoS per colonne) | **19,8 s** (seq) / 19,7 | 10,4 | 3,63 | 2,40 | 2,09 | 3,8 |
  | transpose (conversione) | 1,96 | 1,30 | 0,77 | 0,64 | 0,59 | — |

  10⁶ × 100: rows 0,11–0,14 s seq, colmajor 0,11 s seq, **bycols 3,0 s seq** (~25× più lento); in parallelo (16) rows 0,04, colmajor 0,028, bycols 0,26 s.
- **Interpretazione**:
  - **Leggere per colonne una tabella per righe è disastroso**: 47× più lento con D = 500 (25× con D = 100). Ogni valore porta in cache una linea di 64 B di cui si usano 8 B (traffico ×8), e con D = 500 quasi ogni valore è in una pagina diversa (miss del TLB). Banda utile 0,4 GB/s contro 19.
  - Curiosità: `bycols` scala **meglio** (9,5× con 16 thread) di `rows` (~3×). Non è limitato dalla banda ma dalla **latenza** (ogni accesso aspetta la RAM): più thread = più richieste in volo contemporaneamente. Resta comunque 13× più lento di `rows` in parallelo → altro esempio di "speedup alto ≠ codice veloce" (vedi P6).
  - **Layout giusto per l'accesso giusto**: `colmajor` (dati per colonne letti per colonne) è veloce quanto `rows` in parallelo (stessa banda, ~57 GB/s): conta che l'accesso sia **contiguo**, non la direzione in sé.
  - Sequenziale con D = 500 `colmajor` è 2× più lento di `rows` (con D = 100 sono uguali). **[ipotesi]** per colonne c'è un solo accumulatore vettoriale per somma/min/max, e ogni addizione aspetta la precedente (catena di dipendenze, latenza); per righe ci sono D accumulatori indipendenti. In parallelo la differenza sparisce perché il limite diventa la RAM. **Non verificata** (`perf` non disponibile, P11); nelle misure finali il divario è 1,5× (0,548 contro 0,371 s). In relazione come ipotesi.
  - **La trasposizione costa** 4–5 volte un calcolo delle statistiche (1,96 s seq, 0,59 s con 16 thread): conviene solo se i dati si usano molte volte per colonne.
- **[deciso] la pipeline resta row-major (AoS)**: z-score, covarianza (prodotto per righe di Z) e proiezione lavorano per righe; le statistiche per righe con la riduzione su array sono veloci quanto la versione per colonne su dati column-major, senza il costo della trasposizione. Il column-major sarebbe naturale se i dati arrivassero per sensore: è il caso dei file ESA (una serie temporale per canale) → la conversione a righe si fa **una volta** nello script di preparazione, fuori dai tempi.

### P8 – Schedule e chunk sugli stadi di memoria (statistiche, z-score, min-max) **[deciso]**
- **Cosa**: stesso codice (`schedule(runtime)`), 9 valori di `OMP_SCHEDULE` × 8 e 16 thread, 10⁶ × 500. Script `scripts/run_schedules.sh` (thread in `THREADS`, default "8 16"). Statistiche dal programma `layout` (`rows_par` = la versione della pipeline, `colmajor_par` = divisione per colonne, P7); normalizzazione a regime dal programma `normalize`. CSV: `results/schedules_stats_d500.csv`, `results/schedules_normalize_d500.csv`.
- **Risultati** (mediane in secondi):

  | schedule | stats rows 8 / 16 | stats colmajor 8 / 16 | z-score 8 / 16 | min-max 8 / 16 |
  |---|---|---|---|---|
  | static | 0,149 / 0,129 | 0,163 / 0,148 | 0,153 / 0,162 | 0,145 / 0,157 |
  | static,1 | **0,202 / 0,201** | 0,168 / 0,169 | **0,204 / 0,188** | **0,187 / 0,184** |
  | static,64 | 0,145 / 0,152 | 0,166 / 0,175 | 0,151 / 0,163 | 0,151 / 0,158 |
  | static,4096 | 0,149 / 0,153 | **0,849 / 0,772** | 0,148 / 0,158 | 0,156 / 0,158 |
  | dynamic,1 | 0,177 / 0,147 | 0,166 / 0,129 | 0,175 / 0,168 | 0,174 / 0,162 |
  | dynamic,64 | 0,134 / 0,122 | 0,162 / 0,159 | 0,145 / 0,153 | 0,143 / 0,147 |
  | dynamic,4096 | 0,134 / 0,128 | **0,830 / 0,790** | 0,150 / 0,145 | 0,147 / 0,150 |
  | guided | 0,140 / 0,132 | 0,161 / 0,137 | 0,144 / 0,144 | 0,146 / 0,168 |
  | guided,64 | 0,139 / 0,134 | 0,161 / 0,164 | 0,146 / 0,155 | 0,156 / 0,172 |

- **Interpretazione**:
  - **Per i cicli sulle righe (N = 10⁶ iterazioni uguali) lo schedule conta poco**: quasi tutti tra 0,13 e 0,16 s, differenze vicine al rumore (dev. std 0,002–0,01 s). Il limite è la banda della RAM, non la distribuzione del lavoro. `dynamic,64` / `guided` sono di poco i migliori (compensano P/E core), ma non abbastanza da cambiare la scelta.
  - **`static,1` è il peggiore (+30–40 %)**: ogni thread prende una riga ogni 8 o 16 → il **prefetch** dell'hardware (che indovina letture consecutive) funziona peggio, ogni thread salta 32–64 KB alla volta e cambia pagina spesso. Nello z-score, in più, una riga è 4000 B (non un multiplo di 64) → due thread vicini scrivono sulla **stessa cache line** al confine tra righe = **false sharing** sulle scritture.
  - **`dynamic,1` costa** (+20 % a 8 thread): 10⁶ richieste di lavoro alla coda condivisa (operazioni atomiche); con chunk 64 il costo sparisce (15 600 richieste).
  - **Chunk troppo grande = niente parallelismo**: con la divisione per colonne ci sono solo D = 500 iterazioni; con chunk 4096 > 500 **un solo thread fa tutto** → 0,8 s, cioè il tempo sequenziale (P7). Regola: numero di chunk ≫ numero di thread.
  - Il sequenziale (non dipende dallo schedule) varia tra 0,39 e 0,62 s nelle stesse misure → il rumore della macchina è dello stesso ordine delle differenze tra schedule "ragionevoli".
  - Proiezione PCA: non misurata qui (la pipeline fissa lo schedule da sola); il ciclo ha la stessa forma dello z-score (righe uguali, memoria), quindi ci si aspetta lo stesso comportamento.
- **[deciso]** pipeline: `static` (chunk di default = N / thread) per statistiche, normalizzazione e proiezione: semplice, senza costi di coda, al livello dei migliori; `dynamic,8` resta per la covarianza (lavoro sbilanciato, P4). Confronto con la covarianza: lo schedule conta **quando il lavoro per iterazione è diverso** (triangolo) o il calcolo domina, non negli stadi limitati dalla memoria.

### P9 – Banda di memoria misurata (benchmark in stile STREAM) **[deciso]**
- **Perché**: per dire se uno stadio è "limitato dalla memoria" serve il limite vero della macchina, non un'ipotesi; è anche il "tetto" della memoria nel roofline.
- **Banda teorica**: 2 moduli **DDR5-5200** da 16 GB (Corsair CMS5X16G1A56C48A2, letti da Windows con `Get-CimInstance Win32_PhysicalMemory`), uno per controller → **2 canali da 64 bit**: 5200·10⁶ trasferimenti/s × 8 B × 2 = **83,2 GB/s**.
- **Programma** `src/bandwidth_main.cpp` (`bandwidth [n] [csv]`): i 5 kernel di STREAM (McCalpin 1995) riscritti con OpenMP: `read` (somma, solo lettura), `copy`, `scale`, `add`, `triad`; array da 50·10⁶ double (400 MB l'uno, ≫ L3); prima scrittura parallela con lo stesso `static` dei kernel; 2 warm-up + 10 misure; si riporta il **migliore** (come STREAM) e la **mediana**; risultato controllato. Byte contati come STREAM (ogni array una volta): **non** include il *write-allocate*. TSan: 0 avvisi. Scelto di scriverlo invece di scaricare `stream.c` per usare lo stesso compilatore, flag, `timing.hpp` e CSV del progetto; da citare come "STREAM-like".
- **Risultati** (GB/s, migliore / mediana; `results/bandwidth.csv` + prove ripetute a 6–16 thread con array da 800 MB):

  | thread | 1 | 2 | 4 | 8 | 10 | 12 | 16 |
  |---|---|---|---|---|---|---|---|
  | read | 13,8 | 27,2 | 40,6 | 55–57 | 61 | **65–67** | 25–53 (mediana 13–40) |
  | scale | 20,1 | 29,5 | 47,5 | 48,3 | — | — | 31 |
  | triad | 21,9 | 33,6 | 48,0 | 50–52 | 54 | **54–55** | 37–53 (mediana 33–49) |

- **Interpretazione**:
  - **Un core non satura la memoria** (14–22 GB/s): ogni core ha un numero limitato di richieste in volo verso la RAM (latenza ~100 ns). Servono 4–8 thread per arrivare al limite.
  - **Limite pratico ≈ 55 GB/s** per lettura + scrittura (triad, scale) e **≈ 60–65 GB/s** per sola lettura = 65–80 % del teorico (normale: la RAM non trasferisce mai al 100 %, refresh, cambi di direzione lettura/scrittura). Con il write-allocate il traffico vero di copy/scale è 1,5× quello contato → ~72 GB/s **[ipotesi]**, vicino al teorico.
  - **16 thread instabile**: migliore a volte buono, mediana molto più bassa e molto variabile; con 12 thread no. Con 16 thread su 16 thread hardware non resta nessun thread libero per Windows / WSL: se il sistema sospende un thread, con `static` tutti aspettano lui alla fine del ciclo. I kernel durano 10–50 ms, quindi un'interruzione pesa molto. Stessa spiegazione delle anomalie a 16 thread di P5/P6 e del peggioramento 8 → 16 nelle statistiche. **[deciso]** in relazione: limite di riferimento dalle misure a 8–12 thread; i 16 thread dichiarati come instabili su questa macchina (WSL 2 + core ibridi).
- **Confronto con gli stadi** (stessa convenzione di conteggio dei byte):

  | stadio | GB/s misurati (8–16 thread) | limite STREAM corrispondente | conclusione |
  |---|---|---|---|
  | statistiche (`rows_par`, `colmajor_par`) | 56–63 (P1, P7) | read 55–65 | **al limite della memoria** |
  | z-score / min-max | ~53 (P3) | scale ~48–55 | **al limite della memoria** |
  | proiezione (legge Z, 4 GB) | ~50 (0,08 s, P6) | read 55–65 | vicino al limite |
  | covarianza | ~2 (4 GB in ~2 s) | — | **molto sotto**: limitata dal calcolo |

  → conferma con un numero misurato la divisione degli stadi in "memoria" e "calcolo" (P5, P6): gli stadi di memoria non possono scalare oltre ~4× (55 GB/s / 14–17 GB/s di un core), che è proprio lo speedup osservato.
- Roofline: fatto in P13. (Nota originale: serve il picco di calcolo (P-core AVX2: 2 FMA × 4 double × 2 = 16 FLOP/ciclo per core; frequenze reali) e l'intensità aritmetica di ogni stadio.)

### P10 – Picco di calcolo: teorico e misurato **[deciso]**
- **Perché**: è il secondo "tetto" del roofline (accanto alla banda, P9) e dice quanto la covarianza è lontana dal massimo possibile.
- **Picco teorico** (specifiche Intel i7-13620H: P-core base 2,4 GHz / turbo max 4,9 GHz; E-core base 1,8 / turbo max 3,6 GHz; Windows riporta 2400 MHz = base):
  - P-core (Raptor Cove): 2 unità FMA a 256 bit → 2 FMA × 4 double × 2 FLOP = **16 FLOP/ciclo** in double con AVX2; senza SIMD 2 FMA × 1 double × 2 = **4 FLOP/ciclo**.
  - E-core (Gracemont): unità a 128 bit → **8 FLOP/ciclo** con AVX2 **[ipotesi da letteratura, non verificato su questa macchina]**.
  - Hyperthreading **non** aggiunge unità di calcolo: due thread sullo stesso core se le dividono.
  - Totale al turbo massimo: 6 × 16 × 4,9 + 4 × 8 × 3,6 = **586 GFLOP/s** (limite di carta: il turbo massimo non vale con tutti i core attivi).
- **Frequenza reale misurata**: piccolo programma con una catena di somme intere dipendenti (1 somma per ciclo; con un immediato `add $1` il processore "elimina" le somme e il conto non funziona, serve `add` tra registri): **~3,08 GHz con 1 thread**, 2,6–3,1 GHz con 6–16 thread. La CPU **non usa il turbo** (4,9 GHz) nemmeno con un solo core. **[ipotesi]** profilo energetico di Windows "Bilanciato" (letto con `powercfg`) e/o limiti del portatile; alimentatore collegato (verificato). **Causa trovata (2026-12-17)**: nelle impostazioni di Windows era attivo il **Risparmio energia** con "Usa sempre il risparmio energia" acceso, e la modalità risparmio energia era **"Miglior efficienza energetica"** (con il risparmio energia attivo Windows non permette nemmeno di cambiarla). `powercfg` mostra solo lo schema "Bilanciato" e non queste impostazioni: per questo non l'avevamo visto. **Tutte le misure P1–P15 sono state prese in risparmio energia** → valgono per i confronti relativi (varianti, thread, layout), ma i tempi assoluti e i tetti (frequenza, picco) vanno rifatti con le misure finali. Dopo aver spento il risparmio energia e scelto "Prestazioni migliori" (`build/frequency`, 2026-12-17, alimentatore collegato):

  | thread | 1 | 6 | 8 | 16 |
  |---|---|---|---|---|
  | risparmio energia, "Miglior efficienza energetica" (2026-12-14) | 3,13 | — | 3,00 | 2,85 (4 thread a ~2,0) |
  | "Prestazioni migliori" (2026-12-17), mediana | **4,68** | 4,46 | 4,37 | 3,93 (min 3,22, max 4,25) |

  - 1 thread: 4,68 GHz, vicino al turbo massimo dei P-core (4,9) → **+50 %** di frequenza. Il picco AVX2 atteso per un core sale da ~50 a ~16 × 4,68 ≈ **75 GFLOP/s**.
  - Con più core attivi la frequenza scende (limite di potenza e temperatura del portatile): 4,37 GHz con 8 thread.
  - Con 16 thread: 4 thread più lenti (3,2–3,4 GHz) → di nuovo i **4 E-core** (turbo massimo 3,6 GHz), ora visibili anche con la CPU a piena velocità.
  - Conseguenza attesa **[ipotesi]**: gli stadi limitati dal calcolo (covarianza) accelerano di circa il 40–50 %; quelli limitati dalla memoria molto meno (la RAM non cambia velocità). Il bilancio della macchina (FLOP/byte) cresce, e la covarianza resta comunque oltre la cresta del roofline. → **Confermata** dalle misure finali: frequenza 4,75 GHz, covarianza sequenziale da 9,9 a 6,6–7,0 s (10⁶ × 500), stadi di memoria quasi uguali; picco AVX2 76 GFLOP/s con 1 thread. Profilo e frequenza dichiarati in Fase 7.
- **Picco misurato** (`src/peak_flops_main.cpp`, `peak_flops [iterazioni] [csv]`): ogni thread esegue 12 catene indipendenti di FMA su registri (servono ≥ 4 cicli di latenza × 2 unità = 8 catene per non misurare la latenza), con intrinsics (`_mm256_fmadd_pd` per AVX2, `_mm_fmadd_sd` per scalare) così il compilatore non può cambiare le istruzioni; verificato con `objdump` (12 `vfmadd…pd` su `ymm`, 12 `vfmadd…sd`). TSan: 0 avvisi. `results/peak_flops.csv`:

  | thread | 1 | 2 | 4 | 6 | 8 | 10 | 12 | 16 |
  |---|---|---|---|---|---|---|---|---|
  | AVX2 (migliore, GFLOP/s) | 50 | 99 | 199 | 244 | 258 | 416 | 456 | 346 |
  | AVX2 (mediana) | 50 | 98 | 197 | 228 | 248 | 405 | 254 | 332 |
  | scalare (mediana) | 12 | 24 | 48 | 57 | 62 | 104 | 108 | 95 |

  - 1 core: **49–50 GFLOP/s** = 16 FLOP/ciclo × 3,08 GHz → conferma sia le 2 unità FMA sia la frequenza misurata. Scalare esattamente 1/4 (12,3): il guadagno massimo teorico di SIMD in double con AVX2 è **4×**.
  - Lineare fino a 4 thread; poi irregolare (8 thread < 10 thread, mediana a 12 thread molto più bassa del migliore). **[ipotesi, non verificabile sotto WSL, P11]** ogni thread ha lo **stesso lavoro**, quindi il tempo è quello del thread più lento: se Windows mette due thread sullo stesso P-core (hyperthreading) o un thread su un E-core, tutti lo aspettano; sotto WSL 2 la topologia vera è nascosta e il posizionamento cambia da una prova all'altra. Con 16 thread ci sono per forza coppie sullo stesso core → peggio di 10–12.
  - **Picco pratico della macchina ≈ 400–450 GFLOP/s** (10–12 thread, prove migliori), cioè ~70–75 % del teorico al turbo massimo; per il roofline si usa il valore misurato per numero di thread.
- **Dove sono gli stadi** (10⁶ × 500, covarianza = N·D·(D+1) ≈ 250,5 GFLOP; tempi P5/P6):

  | caso | GFLOP/s | picco misurato corrispondente | frazione |
  |---|---|---|---|
  | covarianza seq con SIMD (10,8 s) | 23 | 50 (1 core AVX2) | **~47 %** |
  | covarianza seq senza SIMD (26,0 s) | 9,6 | 12,3 (1 core scalare) | **~78 %** |
  | covarianza 8 thread con SIMD (2,45 s) | 102 | ~250 | ~40 % |
  | covarianza 16 thread con SIMD (1,97 s) | 127 | ~350 | ~36 % |
  | statistiche, z-score, proiezione | < 5 | — | lontanissimi: limitati dalla memoria (P9) |

  - Senza SIMD la covarianza è vicina al tetto scalare (78 %); con SIMD arriva solo a metà del tetto vettoriale → spiega perché SIMD dà **2,4× e non 4×** (P6). **[ipotesi]** cosa manca: il kernel a blocchi di 4 righe legge e riscrive C (load/store, non solo FMA), cicli corti vicino alla diagonale del triangolo, catene di dipendenza sugli elementi di C. Possibile miglioramento (extra, **[deciso: non fatto]**, vedi D7 "tiling di C"): blocchi anche sulle colonne di C (micro-kernel tipo GEMM con più accumulatori in registro).
- **Bilancio della macchina** (per il roofline): picco / banda ≈ 50 GFLOP/s / 14–20 GB/s per un core ≈ **3 FLOP/byte**; per la macchina intera ≈ 400 / 55–65 ≈ **6–7 FLOP/byte**. Uno stadio con meno operazioni per byte letto è limitato dalla memoria.

### Confronto con le slide del corso e con le linee guida del mid-term (letto e ricontrollato il 2026-12-13)
Fonti: copia del corso in `docs/Corso_B031290_B340_-_PARALLEL..._.3903383/` (download Moodle del 23/11/2026; identica a quella in Download; `docs/` è in `.gitignore`). I PDF in `docs/*.pdf` e `Claude outputs/` sono **riassunti generati con Claude**, non materiale del docente: non usarli come fonte. Slide usate: in particolare `4_modern_CPUs`, `4b_vectorization`, `6_..._directives`, `7_..._performance`, `7b_..._sanitizer`, `7c_..._profiling`, `elaborati_mid-term_Parallel_Programming` (pagine 34–48: traccia, parametri, metriche, relazione, criteri).
- **Già nelle slide (non sono "extra")**:
  - picco teorico FT = core × frequenza × FLOP/ciclo, banda teorica BT = MT/s × canali × 8 B × socket, **STREAM**, intensità aritmetica, bilancio della macchina e **roofline** (lezione 4, pagine 29–34) → P9, P10 e il roofline sono parte del corso.
    - Differenze da discutere in relazione: la formula delle slide moltiplica per i core **virtuali** (hyperthreading) e conta 8 FLOP/ciclo (una sola unità FMA a 256 bit); le nostre misure mostrano che sul P-core sono **16** FLOP/ciclo (2 unità FMA) e che l'hyperthreading **non** aggiunge FLOP (P10).
  - "Rules of thumb" (lezione 7, p. 19): SMT non aiuta i kernel limitati dalla memoria; con P-core ed E-core confrontare `static` e `dynamic`; first touch conta solo su macchine NUMA ("on a laptop it changes nothing") → coerente con P4, P8, P9.
    - **Attenzione nella relazione**: il nostro "first touch" (P3) misura il costo dei **page fault** alla prima scrittura, non il posizionamento NUMA (abbiamo 1 solo nodo NUMA): chiamarlo così.
  - "SIMD + threads: compute vs memory" (lezione 7): calcolo → SIMD e thread si moltiplicano; memoria → SIMD non aggiunge nulla; misurare fuori dalla cache → esattamente P6 e P9.
  - AoS/SoA (lezione 2), vettorizzazione, report del compilatore, aliasing/`__restrict`, `omp simd` e clausole, riduzioni FP (lezione 4b), intrinsics (lezione 4b + esempio "SSE intrinsics"), TSan + Archer (lezione 7b), `perf stat` e contatori hardware (lezione 7c) → tutti usati o previsti.
- **Oltre le slide (approfondimenti, da tenere brevi in relazione)**: misura della frequenza con una catena di somme (solo strumento di verifica, non nel repository), spiegazioni con TLB / write-allocate / latenza della memoria / prefetch, ipotesi sugli E-core (8 FLOP/ciclo). Non aggiungono codice difficile; vanno presentati come osservazioni secondarie. Idee "extra" da **non** fare: micro-kernel tipo GEMM per la covarianza.
- **Verifica** (2026-12-13, sulla copia in `docs/`): tutte le affermazioni sopra ricontrollate sul testo delle slide; corretta solo la pagina delle slide sull'affinità (13–18). La regola "ogni programma parallelo gira una volta sotto TSan prima delle misure" è nelle slide 7b ("Course projects: every parallel program runs once under TSan, before any timing"). Gli annunci del corso (Moodle) non contengono altre indicazioni sul mid-term.
- **Richiesto dalle linee guida** → **tutto fatto o deciso** (aggiornato 2026-12-17):
  1. ✅ fatto (P11). **CPU time** (somma dei tempi dei thread) accanto al wall-clock (p. 41 "Performance metrics"). Come nelle slide 7c (p. 5–8): `clock()` restituisce il tempo di CPU di **tutti** i thread, compresi quelli che **girano a vuoto** in attesa (spin) → con thread perfetti CPU time ≈ sequenziale, in pratica più alto; la differenza misura l'overhead. Da misurare con `std::clock()` (o `getrusage`) **accanto** a `steady_clock`, mai al suo posto.
  2. ✅ fatto (P11). **32 thread** ("1, 2, 4, 8, 16, 32 threads (up to 2× physical cores)", p. 39): misurare anche 20 e 32 thread (oversubscription: 10 core fisici, 16 thread hardware) e commentare.
  3. ✅ fatto (P11, varianti con `omp_lock_t`). **Lock granularity** (fine vs coarse, p. 40): oggi c'è implicitamente (`atomic` per elemento = fine; `critical` sul blocco = grossolano, P2/P4); valutare una variante esplicita con `omp_lock_t` (es. un lock per riga di C contro uno solo).
  4. ✅ fatto (P11). **Intervalli di confidenza** (p. 42 "median or mean with confidence intervals"): aggiungere a `timing.hpp` (es. IC al 95 % della media con t di Student, o min–max della mediana) e ai CSV.
  5. ✅ fatto (P10, Fase 7: risparmio energia spento, "Prestazioni migliori", alimentatore, frequenza misurata prima e dopo). **Macchina scarica e frequenza** (p. 42 "Close unnecessary background processes; if possible disable CPU frequency scaling"): **è richiesto** (correzione di quanto detto in precedenza: non è solo buona pratica). Sotto Windows non si può fissare la frequenza da WSL: profilo "Prestazioni elevate", alimentatore, frequenza misurata e dichiarata (P10).
  6. ✅ provato (P11: nessun effetto affidabile sotto WSL). Affinità dei thread `OMP_PLACES` / `OMP_PROC_BIND` (lezione 7, p. 13–18): provata in P11, nessun effetto affidabile → non usata nelle misure finali.
  7. ✅ deciso: `perf` non disponibile in WSL (P11) → dichiarato in relazione; per l'extra "cache hit rate" si usa **Cachegrind** (cache simulata, P12). Extra: `perf stat` (cache miss, IPC; lezione 7c) — su WSL 2 i contatori potrebbero non essere disponibili ("<not supported>", come nell'esempio delle slide su VM): verificare e, se mancano, dichiararlo.
  8. Correttezza: "Proper handling of edge cases" (criteri, p. 48) → già coperto (colonne costanti, colonna ~10⁸, vettore nullo nella power iteration): elencarlo esplicitamente in relazione.
  9. Relazione: "Best configuration found", "superlinear speedup (if any)", "Comparison with theoretical expectations (Amdahl, Gustafson)", grafici con etichette, legende e didascalie (p. 39, 44, 47).

### P11 – Richieste delle linee guida completate: tempo CPU, intervalli di confidenza, lock, 32 thread, affinità **[deciso]**
Origine: confronto con le linee guida del mid-term (sezione "Confronto con le slide").
- **Tempo CPU e intervallo di confidenza** (`src/timing.hpp`):
  - ogni misura legge due orologi: `steady_clock` (tempo reale, da cui gli speedup) e `std::clock()` (tempo di CPU di **tutti** i thread, come nelle slide 7c); nella pipeline per ogni stadio (`StageTimer` in `pca_main.cpp`);
  - **IC al 95 % della media** = t(n−1) · std / √n con t di Student (con 5 misure t = 2,776: l'intervallo è più largo di ±1,96 std/√n della normale, perché la std stessa è stimata con poche misure);
  - nuove colonne `ci95`, `cpu_median` nei CSV di pipeline, covarianza e varianti di riduzione; stampati da tutti i programmi.
- **Granularità dei lock** (`colsum_lock_coarse`, `colsum_lock_fine`, `colsum_lock_every` in `column_sums.cpp`, `omp_lock_t`, ogni lock nella sua cache line): TSan 0 avvisi. `results/locks_d100.csv` (10⁶ × 100, static):

  | variante | 1 thread | 4 | 8 | 16 | 32 | CPU a 8 thread |
  |---|---|---|---|---|---|---|
  | reduction | 0,049 | 0,017 | 0,0155 | 0,016 | 0,041 | 0,13 s |
  | critical (somme locali) | 0,061 | 0,020 | 0,0155 | 0,017 | 0,036 | 0,13 s |
  | **lock grossolano** (1 lock) | 0,050 | 0,019 | 0,0152 | 0,017 | 0,032 | 0,13 s |
  | **lock fine** (1 per colonna) | 0,052 | 0,018 | 0,0156 | 0,015 | 0,040 | 0,13 s |
  | atomic a ogni somma | 0,65 | 1,88 | 1,45 | 1,45 | 1,43 | 11,4 s |
  | **lock a ogni somma** | 1,51 | 4,50 | 2,63 | 2,07 | 2,41 | 21,0 s |

  - **Grossolano e fine uguali**: la parte protetta è minuscola (D = 100 somme per thread, una volta) rispetto alla lettura della tabella → la granularità del lock conta solo se la sezione protetta è lunga o molto contesa. Lezione: prima **ridurre quante volte** si sincronizza, poi eventualmente la granularità.
  - **Costo di un lock contro un `atomic`** anche senza concorrenza (1 thread): lock 30× e atomic 13× il ciclo normale (1,51 e 0,65 s contro 0,05). Con più thread peggiorano entrambi (le cache line dei risultati e dei lock rimbalzano tra i core); il lock resta ~2× l'atomic.
  - **Tempo CPU**: le versioni buone usano ~0,13 s di CPU a 8 thread (≈ 8 × 0,016: tutti lavorano); `lock_every` brucia 21 s di CPU per 2,6 s reali → quasi tutto è attesa.
  - **[ipotesi, superata]** con 2 thread alcune varianti non migliorano rispetto a 1 (es. reduction 0,049 → 0,050): tempi brevi (~50 ms) e probabile posizionamento dei 2 thread sullo stesso core fisico sotto WSL. Nelle misure finali il problema non c'è più (reduction 0,0334 → 0,0189 s con 2 thread): era rumore della macchina in risparmio energia.
- **32 thread (oversubscription)**: `scripts/run_threads.sh` ora usa 1, 2, 4, 8, 16, 32 (come nelle linee guida; altra lista con `THREADS="..."`). Pipeline 10⁶ × 500, solo parallela (`results/pipeline_d500_oversub.csv`, mediane in s, tra parentesi tempo CPU):

  | stadio | 8 | 16 | 20 | 32 |
  |---|---|---|---|---|
  | covarianza | 2,21 (17,7) | 2,18 (34,9) | 2,30 (36,6) | **3,21** (51,3) |
  | statistiche | 0,178 | 0,172 | 0,147 | 0,147 |
  | z-score | 0,162 | 0,181 | 0,162 | 0,152 |
  | power iteration | **0,0003** | 0,135 | 0,024 | 0,033 |
  | proiezione | 0,090 | 0,089 | 0,096 | 0,123 |
  | totale | **2,66** (21,1) | 2,87 (45,8) | 2,72 (42,1) | 3,66 (57,2) |

  - **Miglior configurazione: 8 thread.** Oltre i 16 thread hardware il sistema deve alternare i thread sugli stessi processori (cambi di contesto): la covarianza (calcolo) peggiora del 45 % con 32.
  - **La power iteration è lo stadio più sensibile**: ~300 iterazioni × 3 barriere; con più thread dei processori liberi, basta un thread sospeso per far aspettare tutti a ogni barriera → da 0,3 ms a 24–135 ms.
  - **Il tempo CPU cresce, il tempo reale no**: covarianza 17,7 s di CPU con 8 thread, 34,9 con 16, 51 con 32 (il sequenziale è ~10,8 s). Con l'hyperthreading due thread si dividono un core: ognuno "consuma" tempo di CPU ma avanza a metà velocità; in più i thread che finiscono prima girano a vuoto (spin) in attesa. Il tempo CPU misura proprio questo **overhead**.
  - Gli stadi di memoria non cambiano tra 8 e 32 thread (RAM già satura, P9).
- **Affinità dei thread** (`OMP_PROC_BIND` / `OMP_PLACES`, lezione 7): `results/affinity_d500.csv`, pipeline parallela a 8 e 16 thread, totale in s:

  | | nessuno | spread + cores | close + cores | close + threads |
  |---|---|---|---|---|
  | 8 thread | 2,48–2,54 (*) | 2,36 | 2,74 | 2,58 |
  | 16 thread | 3,06 | 3,03 | 2,82 | 2,79 |

  (*) La prima misura senza binding ha dato 5,41 s, con tutte e 5 le ripetizioni lente (4,99–5,24 s): un disturbo della macchina durato ~30 s; ripetuta due volte: 2,48 e 2,54 s. **Esempio concreto del perché servono macchina scarica e ripetizioni**.
  - Differenze entro gli intervalli di confidenza (±0,13–0,6 s): **nessun effetto affidabile**. Motivo: con `OMP_DISPLAY_AFFINITY=true` si vede che OpenMP lega i thread alle CPU **virtuali** di WSL (es. `affinity 0-1`), ma Hyper-V/Windows sposta le CPU virtuali sui core veri come vuole, e la topologia vista da Linux (8 core × 2) non è quella reale (6P + 4E). Sulla nostra macchina l'affinità non si può controllare davvero; in più c'è un solo nodo NUMA, dove le slide dicono che il binding conta poco. **[deciso]** misure finali senza binding; in relazione: provato e spiegato.
- **perf / contatori hardware** (extra "cache hit rate"): `perf` non è installato in WSL 2 e il pacchetto standard di Ubuntu non corrisponde al kernel Microsoft (serve compilarlo dai sorgenti del kernel WSL, con `sudo`); anche installato, Hyper-V potrebbe non esporre i contatori (come l'esempio "<not supported>" delle slide 7c su VM). **[deciso]** niente `perf` (dichiarato come limite in relazione); al suo posto **Valgrind Cachegrind** (simulazione della cache, slide 7c): vedi P12.

### P12 – Cache simulata con Cachegrind (extra "cache hit rate") **[deciso]**
- **Perché Cachegrind**: `perf` e i contatori hardware non sono disponibili in WSL 2 (P11). Valgrind Cachegrind (`sudo apt install valgrind`, versione 3.26.0) **simula** una cache: esegue il programma istruzione per istruzione e conta, per ogni funzione, letture, scritture e miss. Non misura i contatori veri (slide 7c: "Callgrind's cache numbers are a model").
- **Cache simulata** (presa dalla CPU): L1 dati 48 KiB 12 vie, ultimo livello (LL) = L3 24 MiB 12 vie, linee da 64 B. **Solo due livelli**: la L2 reale (1,25 MiB per P-core) non è simulata, né il TLB né il prefetch hardware.
- **Cosa**: le tre varianti sequenziali di P7 (`rows_seq`, `bycols_seq`, `colmajor_seq`), 1 thread, su una matrice più piccola: `data/synthetic_cachegrind.bin`, 10⁵ × 500 (400 MB, seed 42). Sotto Cachegrind ogni funzione è decine di volte più lenta (bycols 4,0 s contro 0,97 s; rows 1,0 s contro 0,042 s), ma la matrice resta 16× più grande della L3.
- **Comando** (uno per variante; i conteggi per funzione si leggono con `cg_annotate`):
  `OMP_NUM_THREADS=1 OMP_SCHEDULE=static valgrind --tool=cachegrind --cache-sim=yes ./build/layout data/synthetic_cachegrind.bin "" bycols_seq`
  - Processo: il primo tentativo usava `--toggle-collect` per contare solo dentro la funzione, ma quell'opzione esiste solo in Callgrind. Abbiamo usato il riepilogo per funzione di `cg_annotate`, che separa già la funzione misurata dal caricamento del file, dalla trasposizione e dal calcolo di riferimento.
  - Ogni funzione è chiamata 7 volte (2 warm-up + 5 misure; `rows_seq` 8, perché c'è anche il riferimento): i numeri sotto sono **per chiamata**.
- **Risultati** (`results/cachegrind_d500.csv`, `results/cachegrind_d500.log`). La matrice ha 5·10⁷ valori = 6,25·10⁶ linee di cache; le statistiche corrette fanno 2 passate.

  | variante | letture | miss L1 | miss LL (= accessi alla RAM) | miss L1 per valore letto | tempo vero (senza Valgrind) |
  |---|---|---|---|---|---|
  | rows (per righe) | 81,5 M | 12,5 M | 12,5 M | 0,125 (1 ogni 8) | 0,042 s |
  | bycols (per colonne su dati per righe) | 100 M | **100 M** | 6,25 M | **1** (ogni valore) | **0,97 s** (23×) |
  | colmajor (per colonne su dati per colonne) | 25 M | 12,5 M | 6,25 M | 0,125 (1 ogni 8) | 0,045 s |

- **Interpretazione**:
  - **rows e colmajor**: 1 miss L1 ogni 8 valori = **un miss per linea di cache** (8 double × 8 B = 64 B). È il minimo possibile: ogni linea portata in cache viene usata tutta (località spaziale).
  - **bycols**: **ogni** lettura manca la L1 (100 M miss su 100 M letture). Valori consecutivi della colonna distano 4000 B, quindi ognuno è in una linea diversa e se ne usano 8 B su 64. È la causa del rallentamento: **8× più miss L1** di rows.
  - **Attenzione alle percentuali**: il "miss rate" di Cachegrind (miss / letture) dà rows 15 %, colmajor 50 %, bycols 100 %. colmajor sembra peggio di rows, ma solo perché fa meno letture: carica 4 double con una sola istruzione AVX (25 M letture contro 100 M valori), mentre rows rilegge e riscrive anche gli accumulatori `s[]`. **Per confrontare varianti conviene contare i miss per valore elaborato (o per byte), non la percentuale.** In relazione: hit rate L1 = 1 − miss rate, ma riportare anche i miss per valore.
  - **Miss LL (verso la RAM)**: con questa matrice piccola bycols e colmajor fanno **la metà** degli accessi alla RAM di rows (6,25 M contro 12,5 M). Una colonna di 10⁵ valori occupa 6,4 MB in bycols (una linea per valore) e 0,8 MB in colmajor: in entrambi i casi entra nella L3, quindi la **seconda passata** sulla stessa colonna la trova già in cache. rows invece rilegge tutta la matrice (400 MB) alla seconda passata.
  - Quindi, a questa dimensione, bycols non è lento per la RAM: è lento perché ogni valore va preso dalla L3 (latenza di decine di cicli, contro ~5 della L1), e per i miss del TLB (una pagina da 4 KB per valore), che Cachegrind non simula.
  - **Collegamento con P7 (10⁶ × 500)**: lì bycols era **47×** più lento, qui (10⁵ × 500, tempi veri) **23×**. Con 10⁶ righe una colonna di bycols occupa 64 MB > L3: la seconda passata, e le 7 colonne vicine che stanno nelle stesse linee, non trovano più i dati in cache → anche gli accessi alla RAM si moltiplicano. **[ipotesi]** coerente con i numeri; non simulato con 10⁶ righe (con Valgrind servirebbero ore).
  - **colmajor sequenziale 2× più lento di rows con 10⁶ × 500 (P7)**: Cachegrind mostra che colmajor ha meno miss di rows (stessi miss L1, metà degli accessi alla RAM). Il rallentamento quindi **non viene dalla memoria**: è un indizio a favore dell'ipotesi di P7 (un solo accumulatore per colonna → catena di dipendenze tra le addizioni). Con 10⁵ righe i due tempi sono uguali (0,042 e 0,045 s).
  - Un vantaggio di colmajor visto solo qui: la seconda passata riusa la colonna dalla cache, come un **blocking** naturale; spiega in parte perché colmajor in parallelo superava rows (57 contro 49 GB/s "utili", calcolati come se le passate sulla RAM fossero due).
- **Limiti da dichiarare in relazione**: simulazione, non contatori veri; due livelli invece di tre; niente TLB né prefetch; 1 thread; matrice 10× più piccola di quella delle misure. Serve a spiegare le differenze **tra varianti**, non a prevedere i tempi.

### P13 – Roofline degli stadi **[deciso]**
- **Cos'è** (lezione 4, pagine 29–34): un grafico in scala logaritmica con, in orizzontale, l'**intensità aritmetica** (AI = operazioni in virgola mobile per byte letto o scritto in memoria) e, in verticale, le **prestazioni** (GFLOP/s). Due "tetti": la retta inclinata AI × banda (limite della memoria) e la retta orizzontale del picco di calcolo. Si incontrano nel **punto di cresta** (picco / banda). Uno stadio a sinistra della cresta è limitato dalla memoria, a destra dal calcolo.
- **Script** `scripts/plot_roofline.py` (`python3 scripts/plot_roofline.py [results] [prefisso]`): legge i CSV già misurati, calcola AI e GFLOP/s, scrive `results/roofline.pdf` (per la relazione), `results/roofline.png` e `results/roofline.csv` (i numeri del grafico). Nessuna nuova misura.
- **Tetti misurati, non da scheda tecnica**: per ogni numero di thread il **miglior** kernel STREAM (P9) e il miglior picco AVX2 (P10); per 1 thread anche il picco scalare (per la covarianza senza SIMD). Due pannelli: **1 thread** (sequenziale) e **8 thread** (configurazione migliore, P5/P11).
  - 1 thread: memoria 22 GB/s, picco AVX2 50 GFLOP/s, scalare 12 → cresta a 2,3 FLOP/byte.
  - 8 thread: memoria 55 GB/s, picco AVX2 258 GFLOP/s → cresta a 4,7 FLOP/byte.
  - Processo: la prima versione usava come tetto il kernel `read`, ma con 1 thread `read` (13,8 GB/s) è più lento di `triad` (21,9 GB/s) e gli stadi uscivano **sopra** il tetto (128–139 %), cosa impossibile. **[ipotesi]** `read` è una sola somma: con 1 thread la catena di addizioni e le poche letture in volo lo frenano. **[deciso]** tetto = miglior kernel per numero di thread, come fa STREAM, che riporta il migliore.
- **Intensità aritmetica** (N = 10⁶, D = 500; byte contati come STREAM, ogni array una volta, senza write-allocate):

  | stadio | FLOP | byte | AI (FLOP/byte) |
  |---|---|---|---|
  | statistiche (corrette, 2 passate) | 5 per valore (passata 1: somma; passata 2: sottrazione, prodotto, 2 somme) | 2 letture di X = 16 per valore | 0,31 |
  | z-score | 2 per valore (sottrazione, prodotto) | lettura X + scrittura Z = 16 per valore | 0,125 |
  | covarianza | N·D·(D+1) ≈ 250 GFLOP (triangolo superiore, FMA = 2) | Z letta una volta = 4 GB | **63** |
  | proiezione | 2·D per riga (prodotto scalare) | lettura Z = 8 per valore | 0,25 |

  - min e max **non** contati come FLOP (sono confronti), per convenzione.
  - AI della covarianza = **limite superiore**: suppone che Z sia letta dalla RAM una sola volta (blocchi ideali). Anche se fosse letta 10 volte, AI ≈ 6 resterebbe a destra della cresta.
  - Power iteration esclusa: la sua matrice (500 × 500 = 2 MB) sta in cache, quindi il tetto giusto sarebbe la banda della cache, non della RAM; e pesa < 0,05 % del tempo.
- **Risultati** (`results/roofline.csv`; frazione = GFLOP/s ottenuti / tetto a quella AI):

  | stadio | 1 thread: GFLOP/s (frazione) | 8 thread: GFLOP/s (frazione) |
  |---|---|---|
  | statistiche | 5,5 (81 %) | 17,7 (103 %) |
  | z-score | 2,4 (88 %) | 6,7 (97 %) |
  | proiezione | 4,5 (83 %) | 13,9 (101 %) |
  | covarianza con SIMD | 25 (50 %) | 130 (50 %) |
  | covarianza senza SIMD | 9,6 (79 % del picco scalare) | — |

  (Il 101–103 % con 8 thread è entro la variabilità delle misure: gli stadi sono **sul** tetto della memoria.)
- **Interpretazione** (è la figura centrale della Discussion):
  - **Tre stadi sono sulla retta della memoria**: statistiche, z-score e proiezione hanno AI 0,1–0,3, 10–20 volte a sinistra della cresta. Con 8 thread toccano il tetto: più thread o più SIMD non possono aiutarli, solo meno byte (es. float al posto di double, fondere stadi per leggere X una volta sola). Per questo il loro speedup si ferma a ~3–4× (= rapporto tra la banda di 8 thread e di 1 thread, 55 / 22 ≈ 2,5 per i tetti, un po' di più nei tempi perché in sequenziale sono all'80–88 %).
  - **La covarianza è nella zona del calcolo** (AI 63, ben oltre la cresta) ma resta al **50 % del picco** sia con 1 che con 8 thread. Lo speedup quindi segue il picco di calcolo, non la memoria; il 50 % mancante è nel kernel, non nella parallelizzazione (ipotesi di P10: load/store di C, cicli corti vicino alla diagonale, catene di dipendenza).
  - **SIMD alza solo il tetto del calcolo**: la covarianza senza SIMD è già al 79 % del tetto scalare; con SIMD sale di 2,6× in GFLOP/s ma il tetto sale di 4×. Gli stadi di memoria non cambiano tetto (P6).
  - **Collegamento con Amdahl** (P5): gli stadi sul tetto della memoria smettono di accelerare prima della covarianza, quindi con più thread il loro peso cresce.
- **Limiti**: tetti misurati con i kernel STREAM e FMA (non dalla scheda tecnica, che darebbe 83 GB/s e 586 GFLOP/s); misure non ancora a macchina scarica (da rifare con le misure finali, punto 10); a 16 thread i tetti sono instabili (P9, P10), per questo il pannello è a 8 thread.

### P14 – Memoria con i dati ESA: z-score in-place e caricamento senza swap **[deciso]**
- **Problema**: la tabella ESA è 9 GB (14 728 320 × 76). La pipeline normale tiene X (input) e Z (z-score) → 18 GB, più dei ~15 GiB di WSL.
- **Alternative considerate**:
  1. **z-score in-place** (Z sovrascrive X): una sola matrice, 9 GB. Stessi calcoli, stesso risultato. Costo: l'input originale si perde (min-max sullo stesso X non si può fare dopo; la pipeline PCA non lo usa).
  2. z-score in `float`: 4,5 GB in più invece di 9, ma cambia la precisione (l'analisi float/double è un altro esperimento) → scartata.
  3. sottoinsieme di anni: funziona (`prepare_esa.py --start/--end`) ma non usa tutti i dati → tenuto solo per la validazione.
  - **[deciso] 1**, opzione `--inplace` di `pca`.
- **Codice**:
  - `zscore_inplace_seq/par(Matrix& X, stats)` in `src/normalize.cpp`: stesso ciclo (righe a `omp for`, colonne `omp simd`), un solo puntatore letto e scritto. È una **funzione separata** e non `zscore(X, s, X)`: la versione normale dichiara input e output `__restrict` (promessa al compilatore che **non si sovrappongono**, per poter vettorizzare); passare la stessa matrice due volte romperebbe la promessa → comportamento indefinito.
  - **Ripetizioni**: ogni run sovrascrive X, quindi prima di ogni run (dalla seconda) X viene **ricaricato dal file** (`reload_matrix`, nello stesso blocco di memoria, **fuori dal cronometro**). Così ogni run parte dagli stessi dati, come richiede il protocollo (warm-up + 5 misure).
  - Effetto collaterale utile: Z occupa le pagine di X, già scritte dal caricamento → **niente page fault di prima scrittura** dentro lo z-score (il problema "first touch" di P3 sparisce).
  - CSV: `pipeline` = `seq_inplace` / `par_inplace`.
- **Correttezza**:
  - sintetico 10⁶ × 100: pipeline sequenziale in-place **identica bit per bit** a quella normale (autovettore, λ₁, proiezione); parallela: differenze ~10⁻¹⁴, come tra due run paralleli normali (la covarianza con `dynamic` somma in ordine diverso ogni volta);
  - ThreadSanitizer + Archer (4 thread, `--par --inplace`): 0 avvisi;
  - **validazione ESA** su un anno (2005, 1 051 200 × 76, `data/esa_2005.bin`, con `prepare_esa.py --start 2005-01-01 --end 2006-01-01`): `validate_pca.py` sui risultati paralleli in-place → **tutti i controlli OK** (autovettore vs NumPy 6,8·10⁻¹³, vs scikit-learn 8,6·10⁻¹³; λ₁ errore relativo 2,7·10⁻¹³; proiezione 1,4·10⁻¹¹). `results/validate_pca_esa2005.log`. (La riga "hidden orbital signal" dello script vale solo per i dati sintetici.) Sulla tabella intera NumPy non starebbe in memoria: per questo la validazione è su un anno.
- **Problema trovato: lo swap** (processo):
  - Prima misura: statistiche sequenziali 1,2–5,7 s (dev. std 2 s), **tempo reale 4,4 s contro 2,0 s di CPU** → il thread aspettava qualcosa. Contatori del kernel (`/proc/vmstat`, `pswpin`/`pswpout`): oltre un milione di pagine finite nello swap (WSL ha 4 GB di swap).
  - Causa: rileggendo il file da 9 GB, Linux ne tiene una copia nella **page cache**; con X (9 GB) già in memoria, per fare spazio sposta su disco pagine **di X**. Il primo stadio dopo il caricamento (le statistiche) le riprende dal disco.
  - Soluzione: `read_values` in `src/matrix.cpp` legge a blocchi di 256 MB e dopo ogni blocco chiama `posix_fadvise(..., POSIX_FADV_DONTNEED)` ("queste pagine del file non mi servono più") → la page cache non cresce. Vale per tutti i caricamenti (innocuo per i file piccoli).
  - Dopo: **1044 pagine rilette dallo swap, 0 scritte** (prima > 1,2 milioni); tempo reale = tempo CPU; statistiche 1,07–1,75 s; esecuzione intera 95 s invece di 140.
  - Lezione per la relazione: quando i dati sono vicini alla RAM disponibile, il **sistema operativo** diventa una fonte di rumore; confrontare tempo reale e tempo CPU (P11) è ciò che l'ha fatto vedere.
- **Risultati ESA completi** (8 thread, mediane; `results/pipeline_esa.csv`, `results/pipeline_esa.log`):

  | stadio | seq | 8 thread | speedup | quota del tempo parallelo |
  |---|---|---|---|---|
  | statistiche | 1,52 | 0,407 | 3,7× | 26 % |
  | z-score (in-place) | 0,72 | 0,321 | 2,2× | 21 % |
  | covarianza | 3,40 | 0,644 | 5,3× | 42 % |
  | power iteration | 0,00009 | 0,00033 | 0,27× | 0 % |
  | proiezione | 0,67 | 0,167 | 4,0× | 11 % |
  | **totale** | **6,19** | **1,55** | **4,0×** | |

  - seq vs par: autovettore 1,2·10⁻¹¹, λ₁ 9,2·10⁻¹¹, proiezione 2,2·10⁻⁹ (più grandi che sui sintetici, ~10⁻¹⁴). **[ipotesi]** canali quasi costanti (std fino a 1,6·10⁻⁸, D8): dividendo per una std minuscola lo z-score produce valori enormi in pochi istanti, e le piccole differenze di arrotondamento della covarianza (ordine delle somme) vengono amplificate. Risultati comunque validati sul 2005.
  - λ₁ = 21,68 su 76 canali → la prima componente spiega ~28 % della varianza (45 % sul solo 2005). **104 iterazioni** contro 15 dei sintetici → λ₂/λ₁ più vicino a 1 sull'intero periodo (2005: 0,29, 24 iterazioni). Misurato: λ₂/λ₁ = 0,77 (P15).
- **Interpretazione** (confronto con 10⁶ × 500 sintetico):
  - Con **D = 76 la covarianza pesa meno**: intensità aritmetica (D+1)/8 ≈ 9,6 FLOP/byte (63 con D = 500), ancora a destra della cresta (4,7 con 8 thread) ma più vicina. Gli stadi limitati dalla memoria salgono al **58 % del tempo parallelo** (17 % sui sintetici) → speedup totale 4,0× invece di 5,2×: **Amdahl** con dati veri.
  - z-score in-place: 9 GB letti + 9 GB scritti in 0,32 s = **56 GB/s**, sul tetto della memoria (P9). Statistiche: 2 letture × 9 GB in 0,41 s = 44 GB/s.
  - Il **sequenziale ESA è 6,2 s**, sotto i ~10 s richiesti: il riferimento per i tempi resta la tabella sintetica 10⁶ × 500 (D7); ESA è il caso reale, da mostrare accanto.
- Soglia sulla std per i canali quasi costanti: **decisa in P15** (regola di scikit-learn).

### P15 – Dati ESA: colonne costanti, somma compensata (Kahan) e convergenza **[deciso]**
Punto aperto da D4, D8 e P14. Tre decisioni, ognuna con le prove che l'hanno motivata.

#### 1. Quando una colonna è "costante" per lo z-score
- **Cosa c'era**: inverso della std = 0 se std == 0 (D4).
- **Cosa abbiamo misurato sui dati ESA** (tabella intera, statistiche calcolate in NumPy a blocchi): le std più piccole sono dei **canali 4–11**, cioè le differenze dei contatori (D8): 2,5·10⁻⁷ … 4·10⁻⁵. Sono quasi sempre 0 con qualche incremento: **non** sono costanti, e un incremento raro **deve** dare uno z grande (è proprio un evento raro). Con la regola di scikit-learn nessuna colonna ESA risulta costante.
- **Il rischio del test `std == 0`**: per una colonna costante con un valore non rappresentabile esattamente (es. 0,1), la media calcolata ha un errore di ~10⁻¹⁶ e la varianza può risultare un **residuo positivo minuscolo** invece di 0 → z = d / std ≈ ±10⁸ invece di 0.
  - Simulazione Python con 4 somme parziali lungo la colonna (come fa `omp simd reduction` nella variante `colmajor`, P7): **15 colonne costanti su 300** con std > 0 e z ≈ 9·10⁷.
  - Nel C++ della pipeline (layout per righe: la somma di ogni colonna è sequenziale riga per riga) abbiamo provato 300 colonne costanti con 1 e 8 thread: **sempre std = 0**. Quindi il problema **non** si è visto nella pipeline, ma niente lo garantisce (dipende dall'ordine delle somme, che cambia con layout, thread e vettorizzazione).
- **[deciso]** stessa regola di `StandardScaler` (`_is_constant_feature`, dal limite d'errore delle due passate di Chan, Golub, LeVeque): colonna costante se **var ≤ N·ε·var + (N·media·ε)²** (ε = 2,2·10⁻¹⁶). Motivi:
  1. è un criterio **giustificato dalla teoria dell'errore**: una varianza sotto quel limite non si distingue da 0 con questi calcoli;
  2. coincide con la libreria di riferimento della validazione;
  3. sui nostri dati non cambia nulla (sintetici: solo la colonna davvero costante; ESA: nessuna), quindi è una **rete di sicurezza** senza effetti collaterali;
  4. costo zero: si calcola una volta per colonna, fuori dal ciclo.
  - Differenza voluta con scikit-learn: per le colonne costanti noi mettiamo l'inverso a **0** (z = 0 esatto), scikit-learn mette la scala a 1 (z = x − media ≈ 10⁻¹², non esattamente 0).
  - Min-max: resta il test `max == min`, che è **esatto** (min e max non hanno arrotondamenti).
  - Codice: `inverse_std_or_zero` in `src/normalize.cpp`. Il validatore (`validate_normalize.py`) ora riconosce le colonne costanti con `max == min` (verità esatta) invece di `std == 0`.

#### 2. Scoperta: la correzione della media peggiorava la media sui dati ESA → somma di Kahan
- **Sintomo**: prima validazione dello z-score su un anno ESA (2005): **FAIL** "z-score vs scikit-learn", 1,8·10⁻¹¹ sulla colonna 60; la media dello z-score era −1,8·10⁻¹¹ invece di ~10⁻¹⁶ (misurata con `math.fsum`, somma esatta: non è un errore di NumPy).
- **Indagine** (colonna 60 del 2005, 1 051 200 righe):

  | modo di calcolare la media | errore relativo |
  |---|---|
  | solo passata 1 (somma semplice) | 0 (esatta) |
  | due passate corrette (il nostro metodo) | **1,6·10⁻¹¹** |
  | stessi valori **mescolati**, due passate corrette | 3,3·10⁻¹⁵ |
  | due passate corrette con **Kahan** sulla correzione | 0 |

- **Causa**: lo zero-order hold (D8) crea **lunghe sequenze di valori identici** (colonna 60: 122 cambi di valore in 1 051 200 righe, ~8500 righe uguali di fila). Nella seconda passata d = x − media è lo stesso numero per migliaia di righe, e gli errori di arrotondamento della somma corrente vanno **tutti nella stessa direzione** invece di compensarsi a caso: l'errore cresce come N·ε invece che come √N·ε. La correzione c/N (pensata per togliere l'errore della media, Chan-Golub-LeVeque) diventa essa stessa la fonte d'errore. Con i valori mescolati (stessa distribuzione, nessuna sequenza) l'errore sparisce → la causa è l'**ordine** dei dati, non i valori.
- **Somma di Kahan** (compensata): a ogni addizione si calcola la parte persa per arrotondamento e la si riaggiunge alla successiva (4 operazioni invece di 1). Non serve riordinare i dati; funziona con la vettorizzazione su colonne (`omp simd` non riordina le operazioni di una stessa colonna) e **senza `-ffast-math`** (che permetterebbe al compilatore di semplificare (t − s) − y = 0 e cancellare la compensazione).
- **[deciso]** Kahan sulle due somme della seconda passata (Σd e Σd²) delle statistiche corrette, sequenziale e parallela (`kahan_add` in `src/stats.cpp`).
  - Parallelo: le somme q e c sono private per thread grazie a `reduction`; le compensazioni sono array **privati per thread**, con 64 B di margine ai lati (niente false sharing, P2). La compensazione rimasta a fine ciclo in ogni thread si scarta: è un solo errore di arrotondamento per thread, non N.
  - Report di vettorizzazione: i cicli della seconda passata restano vettorizzati (AVX2, 32 B).
- **Risultati dopo Kahan**:
  - colonna 60 e tutte le altre: media e std **uguali al valore arrotondato correttamente** (controllato con somme esatte; per la colonna 10, 7 valori distinti, std esatta calcolata con frazioni: errore C++ **0**);
  - esperimento di precisione di D3 rimisurato: due passate corrette double, std delle colonne normali 3,4·10⁻¹⁴ → **1,2·10⁻¹⁶**; float/float, std 6,1·10¹ → 4·10⁻³ (tabella aggiornata in D3);
  - **sorpresa nella validazione**: dopo Kahan è comparso un nuovo FAIL, 3,5·10⁻⁹ sulla colonna 10 (contatore derivato, std 3,2·10⁻⁸, |z| fino a 395). Controllo con la std esatta (frazioni): C++ esatto, **scikit-learn sbagliato di 8,9·10⁻¹²** relativo; 395 × 8,9·10⁻¹² ≈ 3,5·10⁻⁹. L'errore era del riferimento. Il validatore ora ha anche un termine di tolleranza proporzionale a |z| (errore relativo della scala 10⁻¹⁰ × |valore|), spiegato nel suo docstring. Con questo: **tutti i controlli OK** su sintetici e ESA 2005 (`results/validate_normalize_esa2005.log`), `validate_stats.py` OK su entrambi, `validate_pca.py` OK sul 2005 (`results/validate_pca_esa2005.log`).
  - ThreadSanitizer + Archer (`stats`, `normalize`, `pca --par --inplace`; `static` e `dynamic,1`): 0 avvisi.
- **Costo in tempo** (A/B nella stessa sessione, statistiche 10⁶ × 500, `layout rows_seq/rows_par`):

  | | senza Kahan | con Kahan | |
  |---|---|---|---|
  | 1 thread | 0,507 s | 0,616 s | +21 % |
  | 8 thread | 0,151 s | 0,162 s | +7 % (intervalli di confidenza sovrapposti) |

  - In sequenziale lo stadio era già all'80 % del tetto della memoria (P13): le 6 operazioni in più per valore e la catena di dipendenze di Kahan si vedono. Con 8 thread il limite è la RAM e il calcolo in più si nasconde quasi del tutto → **in parallelo l'accuratezza costa poco**. (Effetto collaterale: lo speedup delle statistiche cresce un po', perché il sequenziale rallenta di più; corretto, perché sequenziale e parallelo usano lo stesso algoritmo.)
  - **[deciso]** tenere Kahan: +7 % su uno stadio che pesa ~25 % del tempo parallelo ESA, in cambio di statistiche esatte su dati reali con sequenze ripetute. È proprio il tipo di "attenzione numerica" chiesto dalla traccia (punto 4).
- La variante `colmajor` di P7 (`src/layout.cpp`) **non** usa Kahan: è un esperimento sul layout, confrontato con `rows_seq` solo sui dati sintetici (dove la differenza resta ~10⁻¹⁴).

#### 3. Convergenza della power iteration sui dati ESA
- Spettro della matrice di correlazione dell'intera tabella (`scripts/esa_spectrum.py`, NumPy `eigvalsh` leggendo a blocchi; `results/esa_spectrum.log`): λ₁ = 21,68, λ₂ = 16,75, λ₃ = 6,52, λ₄ = 5,04, λ₅ = 4,00; traccia 76 (= numero di canali, come deve essere per dati standardizzati).
- **λ₂/λ₁ = 0,77**: l'errore si riduce di 0,77 a ogni passo → per arrivare a 10⁻¹² servono ln(10⁻¹²)/ln(0,77) ≈ **107 iterazioni**; misurate **104**. Sui sintetici λ₂/λ₁ = 0,12 → 15 iterazioni. Spiega perché la power iteration ESA fa 7 volte più iterazioni (ma pesa comunque 0,0 % del tempo, D = 76).
- Le prime due componenti sono vicine (28 % e 22 % della varianza): due modi di variazione quasi ugualmente importanti nei 14 anni. Sul solo 2005 la prima domina di più (45 %, λ₂/λ₁ = 0,29, 24 iterazioni) → **[ipotesi]** su 14 anni il comportamento dominante cambia nel tempo (stagioni, invecchiamento, cambi di modalità), e nessun singolo modo domina. Interessante per la discussione, non approfondito.

#### Misure ESA aggiornate e un nuovo errore di metodo (swap da file temporanei)
- Dopo Kahan la pipeline ESA è stata rimisurata. Una prima ripetizione ha dato di nuovo **swap** (2,2 milioni di pagine) e tempi peggiori: la causa erano **7,3 GB di file di prova** lasciati nella cartella temporanea `/tmp`, che in WSL è un *tmpfs* (un disco in RAM: i file occupano memoria vera e il kernel non può liberarla, solo spostarla nello swap). Rimossi i file, ripetuta la misura: **0 pagine scritte nello swap**.
  - **Regola per le misure finali** **[deciso]**: prima di misurare, nessun file grande in `/tmp`; controllare con `free -m` che la memoria "used" e "shared" sia piccola; se serve, svuotare la page cache dei file di dati (`posix_fadvise DONTNEED`, non serve `sudo`). Da mettere nello script delle misure finali.
- Risultati (8 thread, mediane; `results/pipeline_esa.csv`; sostituiscono quelli di P14):

  | stadio | seq | 8 thread | speedup |
  |---|---|---|---|
  | statistiche (con Kahan) | 1,30 | 0,414 | 3,1× |
  | z-score (in-place) | 0,69 | 0,324 | 2,1× |
  | covarianza | 3,86 | 0,772 | 5,0× |
  | power iteration | 0,00009 | 0,00038 | 0,24× |
  | proiezione | 0,54 | 0,171 | 3,2× |
  | **totale** | **6,47** | **1,69** | **3,8×** |

  - seq vs par: autovettore 4,6·10⁻¹², λ₁ 1,6·10⁻¹¹, proiezione 5,3·10⁻¹⁰ (prima di Kahan 1,2·10⁻¹¹ / 9,2·10⁻¹¹ / 2,2·10⁻⁹): le statistiche ora sono esatte, ciò che resta viene dall'ordine delle somme nella covarianza amplificato dai canali con std piccola (ipotesi di P14). Valori che cambiano di qualche percento tra sessioni (es. covarianza seq 3,40 → 3,86 s, codice non cambiato): rumore di sessione, da rimisurare a macchina scarica (punto 3 della lista).

## Experimental setup

### Hardware
- CPU: Intel Core i7-13620H (13ª gen.), architettura ibrida: **6 P-core** (con hyperthreading) + **4 E-core** = 10 core fisici, **16 thread** hardware. Frequenze (specifiche Intel): P-core 2,4 / 4,9 GHz, E-core 1,8 / 3,6 GHz (base / turbo max); frequenza effettiva misurata ~3,1 GHz in risparmio energia (P10, misure di sviluppo); **nelle misure finali 4,75 GHz con 1 thread, 4,0 con 16** (Fase 7). Picco teorico 586 GFLOP/s; misurato nelle misure finali 76 GFLOP/s con 1 thread, 513 con 16.
- WSL 2 riporta una topologia non reale ("8 core × 2 thread", hypervisor Microsoft): la distinzione P/E non è visibile da Linux → da dichiarare.
- SIMD: SSE4.2, AVX, **AVX2**, **FMA**; nessun AVX-512 → 4 double (8 float) per istruzione vettoriale.
- Cache (come riportate da WSL, valori approssimati): L1d 48 KiB per core, L3 24 MiB condivisa.
- Memoria: **32 GB DDR5-5200** (2 × 16 GB Corsair, due canali), banda teorica **83,2 GB/s**; banda misurata ~55 GB/s (lettura + scrittura) e ~60–65 GB/s (sola lettura), vedi P9. ~15 GiB visibili da WSL (+ 4 GiB swap), 1 nodo NUMA.

### Software
- Repository, build e dati nel file system Linux di WSL 2 (`/home/...`), non in `/mnt/c`: l'accesso da WSL 2 al file system Windows passa da un layer di condivisione lento. **[deciso]**
- **Ubuntu 26.04.1 LTS** su WSL 2, kernel **6.18.33.2-microsoft-standard-WSL2**; **Windows 11 Pro** 10.0.26300; per le misure finali risparmio energia spento e modalità "Prestazioni migliori" (P10, Fase 7; `powercfg` mostra comunque "Bilanciato", perché la modalità non è visibile lì).
- Compilatori: **g++ 15.2.0** (Ubuntu 15.2.0-16ubuntu1), **clang++ 21.1.8** (Ubuntu, LLVM 21) con `-fopenmp`; Archer disponibile in `/usr/lib/llvm-21/lib/libarcher.so`.
- **CMake 4.2.3**.
- Python 3 con **NumPy 2.3.5**, **pandas 2.3.3**, **scikit-learn 1.7.2** (validazione e grafici).
- perf: **non disponibile** su WSL 2 con questo kernel (P11) **[deciso]**: si dichiara; cache misurata con **Valgrind/Cachegrind 3.26.0** (P12).
- Problema incontrato: lanciando lo script da un terminale **PowerShell** (Windows) compare `ModuleNotFoundError: No module named 'numpy'`, perché il Python di Windows è un'installazione separata senza NumPy. Soluzione **[deciso]**: usare sempre il terminale **Ubuntu (WSL)**; aprire VS Code da Ubuntu con `code .` (in basso a sinistra "WSL: Ubuntu"), così ogni terminale integrato è Ubuntu. Tutto l'ambiente (compilatori, OpenMP, Archer, Python con NumPy) vive in WSL.
- Build di misura `-O3 -march=native -fopenmp`; confronto senza SIMD `-fno-tree-vectorize`; report `-fopt-info-vec-optimized/-missed`; controllo race con `-fsanitize=thread` + Archer.

### Metodologia sperimentale — le fasi
Raccolta ordinata di come lavoriamo (dettagli e numeri nelle sezioni D e P). Per ogni fase: cosa si fa, con quali file, stato. Diventa il capitolo "Experimental setup" della relazione e la lista di controllo per le misure finali.

#### Fase 1 – Dati
- **Sintetici** (`scripts/generate_synthetic.py`, generatore NumPy con **seme fisso 42** → tabelle riproducibili, i file non vanno in git): rumore normale per colonna + 3 casi costruiti con risposta nota (colonna costante, colonna ~10⁸ ± 1, gruppo di 10 colonne con un'onda di periodo 180 righe = 90 min). Vedi "Dati sintetici" e D2.
- **Dimensioni** e ruolo:
  - **1,3·10⁶ × 500 (5,2 GB): tabella di riferimento delle misure finali**, sequenziale 10,25 s (D7, Fase 7); 10⁶ × 500 (4 GB): riferimento durante lo sviluppo e per l'esperimento di layout;
  - 10⁶ × 100 (800 MB): sviluppo veloce e prime misure;
  - 2·10⁵ × 500 (800 MB): validazione con Python delle versioni a D = 500 (NumPy su 4 GB userebbe troppa memoria);
  - 20 000 × 100 (16 MB): ThreadSanitizer.
- **Formato** binario unico (int64 N, int64 D, poi N·D double row-major), scritto in un solo punto per lingua (`scripts/matrix_io.py`, `src/matrix.cpp`); controllo della dimensione del file in lettura; controllo C++ ↔ NumPy su elementi scelti (`check_load`).
- **ESA**: ricampionamento fatto (`scripts/prepare_esa.py`, D8): 14 728 320 × 76, 8,95 GB. Memoria: P14 (in-place, una sola matrice da 9 GB).

#### Fase 2 – Build
| build | comando | uso |
|---|---|---|
| misura | `cmake -S . -B build` (Release: `-O3 -march=native -fopenmp`) | tutti i tempi |
| senza SIMD | `cmake -S . -B build-novec -DENABLE_SIMD=OFF` (`-fno-tree-vectorize` + macro `omp simd` vuote) | confronto SIMD (P6) |
| ThreadSanitizer | `CXX=clang++ cmake -S . -B build-tsan -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_FLAGS="-fsanitize=thread -g -O1"` | controllo race |
- Report di vettorizzazione: `scripts/vectorization_report.sh` → `results/vectorization_report.txt`.
- Compilatori: g++ 15.2 (misura), clang++ 21 (TSan + Archer).

#### Fase 3 – Correttezza (prima di ogni misura)
- **Contro un riferimento esterno**: ogni stadio salva i risultati e uno script Python li confronta con NumPy / scikit-learn (`validate_stats.py`, `validate_normalize.py`, `validate_covariance.py`, `validate_pca.py`).
  - Tolleranze motivate: 10⁻¹⁰ relativa per le statistiche; per lo z-score tolleranza per colonna proporzionale al **condizionamento** |media|/std, perché anche il riferimento ha errore (D4); 10⁻¹⁰ per covarianza; autovettore confrontato a meno del segno.
  - Controlli di proprietà: niente NaN, colonne costanti esattamente 0, z-score con media 0 e std 1, min-max in [0, 1], C simmetrica con diagonale 1.
  - Controlli di significato: la PCA ritrova il gruppo nascosto (correlazione proiezione–onda 0,99).
- **Sequenziale contro parallelo** (dentro i programmi C++): differenza massima stampata a ogni misura; attese differenze ~10⁻¹⁴ dove cambia l'ordine delle somme (riduzioni), **0 esatto** dove ogni elemento è calcolato allo stesso modo (normalizzazione, `par_cols`, 1 thread).
- **Precisione numerica**: riferimento in `longdouble` per l'esperimento float/double e due passate/Welford (D3).

#### Fase 4 – Controllo delle race (regola del corso)
- Ogni versione parallela gira una volta sotto **ThreadSanitizer + Archer** prima delle misure, con 4 thread, schedule `static` e `dynamic,1`, sulla tabella 20 000 × 100:
  `TSAN_OPTIONS=ignore_noninstrumented_modules=1 OMP_TOOL_LIBRARIES=/usr/lib/llvm-21/lib/libarcher.so OMP_NUM_THREADS=4 ./build-tsan/<programma> ...`
- Controllo dello strumento: un programma con una race voluta viene segnalato; verificata la presenza delle chiamate `__tsan_*` nelle funzioni parallele.
- Falso positivo noto: `pthread_mutex_lock` dentro `libomp` (runtime non instrumentato) → `ignore_noninstrumented_modules=1`.
- Stato: **0 avvisi** su statistiche, varianti di riduzione, normalizzazione, covarianza (4 versioni), pipeline completa.
- Limite: il false sharing non è una race e TSan non lo vede (si misura, P2).

#### Fase 5 – Protocollo dei tempi
- **Solo calcolo**: lettura e scrittura dei file fuori dal cronometro; output allocati prima.
- Orologio `std::chrono::steady_clock` (mai `clock()`, che misura tempo di CPU sommato sui thread).
- **Tempo CPU e IC al 95 %** accanto al tempo reale (P11).
- **Warm-up + ripetizioni** (`src/timing.hpp`, `time_runs`): 2 warm-up + 5 misure per gli stadi brevi; 1 warm-up + 5 misure per covarianza e pipeline (~11 s per esecuzione). Si riportano **mediana** (insensibile alle esecuzioni disturbate), media, deviazione standard campionaria, min, max.
- **Prima scrittura contro regime**: la normalizzazione misura a parte le esecuzioni su output appena allocato (page fault, first touch) e quelle a regime (P3); nella pipeline il warm-up fa anche il first touch di Z.
- **Speedup** = mediana sequenziale / mediana parallela, con il sequenziale misurato **nella stessa esecuzione o sessione** (il sequenziale varia tra sessioni, vedi fase 7).
- Il sequenziale di riferimento è il miglior codice a 1 thread (con SIMD, senza runtime OpenMP: `if constexpr`, P3 e P5).
- Unità derivate: GB/s (byte letti + scritti / tempo) per gli stadi di memoria, GFLOP/s (N·D·(D+1) per la covarianza) per il calcolo.
- Uscita in **CSV** (`--csv`), una riga per misura con thread, schedule, chunk, N, D, statistiche dei tempi.

#### Fase 6 – Parametri variati (esperimenti)
| esperimento | parametri | programma / script | stato |
|---|---|---|---|
| strong scaling per stadio e pipeline | thread 1, 2, 4, 8, 16; D = 100 e 500 | `pca`, `scripts/run_threads.sh` | fatto (P5) |
| strategie di riduzione e false sharing | 7 varianti × thread | `reduction_variants` | fatto (P2) |
| granularità dei lock | lock grossolano / fine / a ogni somma | `reduction_variants` | fatto (P11) |
| oversubscription e affinità | 20, 32 thread; `OMP_PROC_BIND`, `OMP_PLACES` | `pca`, `run_threads.sh` | fatto (P11) |
| first touch | output nuovo / già scritto | `normalize` | fatto (P3) |
| decomposizione e sincronizzazione nella covarianza | critical / reduction / atomic / per colonne | `covariance` | fatto (P4) |
| schedule e chunk | static, static,1, dynamic,1, dynamic,8, guided (+ chunk 64, 4096) | `OMP_SCHEDULE`, `scripts/run_schedules.sh` | fatto (P4 covarianza, P8 statistiche e normalizzazione) |
| con / senza SIMD | `ENABLE_SIMD` | `build` vs `build-novec` | fatto (P6) |
| accesso per righe / per colonne, AoS / SoA | layout | `layout` | fatto (P7) |
| banda di memoria | kernel STREAM, thread 1–16 | `bandwidth` | fatto (P9) |
| picco di calcolo | FMA AVX2 / scalare, thread 1–16, frequenza | `peak_flops` | fatto (P10) |
| roofline | AI per stadio, tetti misurati, 1 e 8 thread | `scripts/plot_roofline.py` (dai CSV) | fatto (P13) |
| dati ESA reali, in-place | 14,7·10⁶ × 76, seq e 8 thread | `pca --inplace` | fatto (P14) |
| weak scaling (extra) | N proporzionale ai thread | **escluso** (vedi Fase 7) | — |
| cache (extra) | miss L1 / LL simulati, 3 layout | Valgrind Cachegrind, `layout` | fatto (P12) |
- Regola: `OMP_SCHEDULE` sempre impostata (il default di libgomp con `schedule(runtime)` è `dynamic,1`, P1); `run_threads.sh` usa `static` se non indicato; la pipeline imposta lo schedule per stadio con `omp_set_schedule`.
- Thread oltre 16 (oversubscription): 20 e 32 misurati (P11); `run_threads.sh` arriva a 32.

#### Fase 7 – Ambiente, disturbi e misure finali
- Hardware e software: vedi sopra (i7-13620H 6P + 4E, 16 thread; WSL 2 con topologia non reale; ~15 GiB; frequenze, RAM DDR5-5200, versioni documentate in "Hardware"/"Software", P9, P10).
- **Fonti di variabilità osservate**:
  - stessa misura in sessioni diverse: sequenziale della pipeline 10,9 s (P5) contro 12,1 s (P6);
  - core diversi (P/E, hyperthreading) → squilibrio con `static` oltre 4-8 thread (P4);
  - con 16 thread su 16 thread hardware un thread sospeso dal sistema blocca tutti alla barriera (mediana anomala della power iteration in P6).
- **Weak scaling: escluso** **[deciso]** (2026-12-14). Nella traccia è un "extra" (CLAUDE.md: "strong scaling (extra: weak scaling)"); scelta dell'utente di restare **pertinenti al 100 % alla traccia e a quanto spiegato a lezione**. Le linee guida della relazione chiedono però il confronto con "Amdahl, Gustafson": Gustafson si discute confrontando le tre dimensioni del problema già misurate (vedi Discussion), senza un esperimento apposito. Anche **Cachegrind** (P12) resta com'è: è una simulazione deterministica, non una misura di tempo, e non va ripetuta.
- **Protocollo per le misure finali** **[deciso]** — script unico `scripts/run_final.sh` (scritto e provato su matrici piccole il 2026-12-14):
  - **Perché uno script unico**: tutte le tabelle e le figure vengono dalla stessa sessione, con la macchina nelle stesse condizioni (le misure di oggi vengono da giorni diversi: es. covarianza sequenziale 10,9 s in P5 e 12,1 s in P6). Le linee guida chiedono anche di chiudere i processi inutili (p. 42).
  - **Prima di lanciarlo** (a mano):
    1. alimentatore collegato; in Windows *Impostazioni → Sistema → Alimentazione e batteria*: **Risparmio energia disattivato** (spegnere anche "Usa sempre il risparmio energia") e poi *Modalità risparmio energia* = **"Prestazioni migliori"** (con il risparmio energia attivo la modalità è bloccata; era su "Miglior efficienza energetica" e la CPU restava a ~3,1 GHz, P10). Verifica: `OMP_NUM_THREADS=1 ./build/frequency` deve dare molto più di 3,1 GHz;
    2. chiudere **tutte** le altre applicazioni, compresi l'app di Claude e VS Code; lanciare lo script da un **terminale Ubuntu**;
    3. non usare il PC durante la misura (~1–1,5 ore).
  - **Cosa controlla da solo lo script** (parte `checks`; si ferma se qualcosa non va):
    - i file di dati esistono;
    - `/tmp` quasi vuota (in WSL è un disco in RAM: 7,3 GB di file lì hanno causato swap, P15);
    - memoria già usata < 2 GB (nessun altro programma pesante);
    - **nessuna modifica non committata**: i risultati devono corrispondere a un commit preciso;
    - svuota la page cache dei file di dati (`posix_fadvise`), anche prima di ogni misura ESA;
    - scrive `environment.txt`: data, commit, kernel, Ubuntu, `lscpu`, memoria, versioni di compilatori, CMake, Python/NumPy/scikit-learn, schema energetico di Windows e stato dell'alimentatore (letti da WSL con `powercfg.exe` e `powershell.exe`). La "modalità risparmio energia" di Windows 11 non si legge da lì: lo dice la **frequenza misurata**.
  - **Parti, nell'ordine** (`PARTS="..."` per rilanciarne solo alcune):
    1. `build`: ricompila le tre build (misura `-O3 -march=native`, senza SIMD, TSan con clang);
    2. `tsan`: **regola del corso** — ogni programma parallelo una volta sotto ThreadSanitizer + Archer (static e dynamic,1) prima di qualsiasi tempo; se c'è un avviso lo script si ferma;
    3. `roofs`: frequenza (nuovo programma `src/frequency_main.cpp`), banda (STREAM), picco di calcolo, con 1–16 thread → tetti del roofline;
    4. `pipeline`: strong scaling della pipeline su 10⁶ × 500 e 10⁶ × 100 (sequenziale una volta, parallelo con **1, 2, 4, 8, 16, 32** thread);
    5. `esa`: lo stesso sui dati ESA (in-place);
    6. `nosimd`: pipeline senza SIMD, 1–16 thread;
    7. `reductions`: riduzioni (reduction, critical, atomic, lock, false sharing con e senza padding), 1–32 thread;
    8. `covariance`: critical / reduction / atomic / per colonne, 1–32 thread (`dynamic,8` come nella pipeline);
    9. `normalize`: z-score e min-max, prima scrittura e regime, 1–32 thread;
    10. `schedules`: 9 schedule × 8 e 16 thread su statistiche, normalizzazione e covarianza;
    11. `layout`: per righe / per colonne / copia per colonne;
    12. fine: frequenza di nuovo (per vedere se la CPU ha rallentato scaldandosi) e **pagine scritte nello swap durante tutta la misura** (deve essere 0).
  - Output in `results/final/<data-ora>/` (CSV + `run.log` + `environment.txt` + `tsan.txt`). Le misure precedenti in `results/` restano come storia dei passi P1–P15; **[deciso]** la relazione userà solo `results/final/`.
  - Ripetizioni: quelle dei programmi (1–2 warm-up + 5 misure, mediana, dev. std, IC 95 %, tempo CPU).
  - Affinità (`OMP_PROC_BIND`/`OMP_PLACES`): non ripetuta, nessun effetto affidabile sotto WSL (P11).
  - **Frequenza come strumento di controllo** (`frequency`): catena di somme intere dipendenti (1 per ciclo). Prova del 2026-12-14 ("Bilanciato"): 3,13 GHz con 1 thread, 3,00 con 8; con 16 thread **4 thread a ~2,0 GHz** e 12 a ~2,85 → quasi certamente i **4 E-core**, che WSL non mostra (frequenza massima più bassa dei P-core). Conferma dal software della struttura ibrida 6P + 4E, utile per spiegare lo squilibrio con `static` oltre 8 thread.
- **Prima esecuzione delle misure finali: `results/final/20261217-1204/`** (2026-12-17, commit `f25fcd8`, alimentatore collegato, risparmio energia spento, "Prestazioni migliori"). Esito: controlli superati, TSan 0 avvisi, **0 pagine nello swap**, durata 49 minuti. (`results/final/20261217-1159/` è un'esecuzione interrotta durante la pipeline a 8 thread: incompleta, da non usare.)
  - **Frequenza** (inizio → fine): 1 thread 4,49 → 4,60 GHz; 16 thread 4,05 → 4,02 GHz (min 3,66 → 3,05: E-core). Nessun calo durante l'ora di misure.
  - **Tetti nuovi** (CPU al 50 % più veloce): banda read 17,9 GB/s con 1 thread, **72 GB/s** con 12 (prima 13,8 e 65–67); triad ~58–62 con 4–16 thread. Picco AVX2 **75 GFLOP/s** con 1 thread (= 16 FLOP/ciclo × 4,7 GHz), 384 con 8, **518** con 16 (prima 50 / 258 / 346); scalare 18 con 1 thread.
  - **Problema 1 – il sequenziale di riferimento è sceso sotto i 10 s**: pipeline 10⁶ × 500 sequenziale **8,05 s** (ripetuta a mano: 7,46 s), contro 10,9 s in risparmio energia (P5). La covarianza, limitata dal calcolo, è passata da 9,9 a 6,6–7,0 s (+45 % di frequenza), gli stadi di memoria quasi uguali. La traccia chiede "sequenziale ≥ ~10 s" → **[deciso] (2026-12-17) matrice di riferimento 1,3·10⁶ × 500** e misure finali rifatte (vedi D7, aggiornamento).
  - **Problema 2 – rumore sulle statistiche nella pipeline delle matrici grandi**: sequenziale 0,39–0,87 s (dev. std 0,21), parallelo a 1 thread 0,42–1,10 s, mentre sulla 10⁶ × 100 la dev. std è 0,006. La mediana di 5 run risulta 0,55 s per il sequenziale e 0,42 per il parallelo a 1 thread: sembrerebbe che il parallelo sia più veloce, ma i minimi dicono il contrario (0,389 contro 0,419), e rilanciata a mano la pipeline sequenziale dà 0,372 s con dev. std 0,006. → disturbo passeggero di alcuni run (**[ipotesi]** attività di Windows/WSL, es. antivirus sui programmi appena compilati o recupero di memoria dopo il caricamento di 4–9 GB). Lezione: con 5 run un paio di run disturbati spostano la mediana.
  - **Power iteration con 16 thread: 207–246 ms** invece di ~0,25 ms (con 32 thread 20–126 ms). Stessa causa già vista (P6, P9): con tutti i 16 thread hardware occupati, basta che il sistema sospenda un thread per bloccare tutti gli altri alle 5 barriere di ogni iterazione. Pesa 0,2 s sul totale a 16 thread → è il motivo per cui **8 thread è la configurazione migliore** (pipeline 10⁶ × 500: 1,79 s, speedup 4,5×; 16 thread 1,92 s).
- **Decisione sul problema 1** **[deciso]**: nuova matrice di riferimento **1,3·10⁶ × 500** (`data/synthetic_n1300k_d500.bin`, 5,2 GB, stesso generatore e seme 42). Processo:
  - prova con 1,25·10⁶ × 500: sequenziale 9,3–9,9 s (due prove) → troppo vicino al limite, e a macchina scarica potrebbe scendere sotto;
  - 1,3·10⁶ × 500: **10,07 s** (dev. std 0,08), run stabili, picco di memoria 10,2 GB (X + Z), **0 pagine nello swap**;
  - D resta 500 (non cambia la natura del problema né i confronti con le misure precedenti; aumenta solo N, cioè il numero di istanti).
  - Eccezione: la parte `layout` dello script usa ancora 10⁶ × 500 (`LAYOUT_DATA`), perché quel programma tiene in memoria X, la copia per colonne e (variante `transpose`) una terza matrice: 3 × 5,2 GB = 15,6 GB non stanno nei ~15 GiB, 3 × 4 GB sì. È un esperimento sull'accesso alla memoria, non riguarda il requisito dei 10 s.
- **Diagnosi del problema 2**: aggiunta a `pca` la variabile d'ambiente `PCA_PRINT_RUNS=1`, che stampa il tempo di ogni stadio in ogni run (warm-up compreso). Due ripetizioni sulla matrice nuova: statistiche 0,48–0,51 s in tutti i run → il disturbo della prima misura finale è **sporadico** (non dipende dal codice né dalla dimensione). Si tiene il protocollo (warm-up + 5 run, mediana), più robusto della media verso pochi run disturbati; i min/max nei CSV permettono di riconoscerli.
- **Misure finali definitive: `results/final/20261217-1354/`** (2026-12-17, 13:54–14:52, commit `d53b1cb`, alimentatore, "Prestazioni migliori"). Controlli superati, **TSan + Archer 0 avvisi** (20 esecuzioni), **0 pagine nello swap**. Frequenza: inizio 1 thread 4,75 GHz, 8 thread 4,38, 16 thread 4,02 (min 3,75: E-core); fine 1 thread 4,70, 16 thread 3,87 (min 3,18). **Sono i dati da usare per relazione e grafici**; `20261217-1204` resta come prima esecuzione (matrice 10⁶ × 500).
  - **Tetti**: banda read 16,7 GB/s (1 thread) → **68 GB/s** (12 thread); triad 30 → ~60 GB/s (82 % circa del teorico 83,2). Picco AVX2 76 GFLOP/s (1 thread) → 385 (8) → **513** (16); scalare 19 → 148.
  - **Pipeline 1,3·10⁶ × 500** (sequenziale **10,25 s**):

    | thread | statistics | z-score | covariance | power | projection | totale | speedup |
    |---|---|---|---|---|---|---|---|
    | seq | 0,505 | 0,428 | 8,90 | 0,5 ms | 0,237 | 10,25 | 1 |
    | 1 | 0,576 | 0,440 | 8,95 | 0,5 ms | 0,247 | 10,23 | 1,00 |
    | 8 | 0,166 | 0,175 | 1,81 | 0,2 ms | 0,082 | 2,24 | 4,58 |
    | 16 | 0,159 | 0,182 | 1,69 | 0,3 ms | 0,074 | **2,10** | **4,89** |
    | 32 | 0,153 | 0,179 | 1,94 | 19 ms | 0,075 | 2,37 | 4,33 |

    Speedup per stadio a 16 thread: covarianza 5,3×, statistiche 3,2×, proiezione 3,2×, z-score 2,4×. **Lettura (roofline)**: gli stadi di memoria arrivano al tetto di banda già con 8 thread: z-score legge X e scrive Z (2 × 5,2 GB) in 0,175 s = **59 GB/s ≈ triad**; statistiche leggono X due volte in 0,159 s = **65 GB/s ≈ read**. Oltre, altri thread non servono: la banda è finita. La covarianza è limitata dal calcolo e continua a salire fino a 16 thread (193 GFLOP/s nella pipeline, 38 % del picco AVX2: il nucleo a blocchi non è un GEMM ottimizzato). Amdahl: a 16 thread la covarianza pesa 1,69/2,10 = 80 % del tempo; gli stadi di memoria, che si fermano a 2,4–3,2×, salgono dal 13 % del sequenziale al 20 % del parallelo e frenano lo speedup totale.
  - **10⁶ × 100**: sequenziale 0,485 s; migliore 8 thread 0,127 s (3,8×); 16 thread 0,250 s per un picco della power iteration (108 ms, vedi sotto). Covarianza 5,6× (16) / 6,0× (32). Con D piccolo la covarianza pesa meno (61 % del sequenziale) → speedup totale più basso che con D = 500 (Amdahl).
  - **ESA 14,7·10⁶ × 76 (in place)**: sequenziale 4,45 s; 8 thread 1,26 s (**3,5×**), 32 thread 1,25 s; 16 thread 1,35 s (power iteration 199 ms). Covarianza 5,6–5,9×, z-score in place solo 1,8× (legge e scrive la stessa matrice di 8,95 GB: limite di banda). Le statistiche sequenziali hanno di nuovo run disturbati (min 0,94, max 2,18 s): la mediana resta affidabile.
  - **Senza SIMD (`build-novec`)**, 1,3·10⁶ × 500: sequenziale **22,67 s** (2,2× più lento). Per stadio: covarianza 20,6 contro 8,9 s (**2,3×**: è limitata dal calcolo, la SIMD AVX2 conta), statistiche 1,01 contro 0,50 (2,0×), proiezione 0,37 contro 0,24 (1,5×), **z-score 0,48 contro 0,43 (solo 1,1×: è limitato dalla memoria, vettorizzare non serve se si aspetta la RAM)**. Con 16 thread: 3,99 s (5,7× rispetto al proprio sequenziale, più dello speedup con SIMD 4,9×): il codice scalare fa più calcolo per byte, quindi arriva più tardi al tetto di banda. Il tempo assoluto resta però 1,9× peggiore → lo speedup da solo inganna, serve il tempo.
  - **Riduzioni (somme per colonna, 1,3·10⁶ × 500)**: seq 0,214–0,238 s; `reduction`, critical/atomic locali, lock grossi o fini: tutti **~0,080 s a 8 thread** (2,7×, limite di banda) → se ogni thread somma in privato e si combina una volta sola, il tipo di sincronizzazione finale non conta (si fa D volte per thread, non N·D). **False sharing** (`shared_interleaved`, contatori dei thread intercalati sulla stessa linea di cache): **1,74 s a 8 thread, 22× più lento** del padded (0,080), e peggiore del sequenziale già con 2 thread; con `shared_packed` (una riga per thread, contigue) e `shared_padded` (`alignas(64)`) torna normale. Su 10⁶ × 100: `atomic_every` (un atomic per elemento) 0,92–1,12 s e `lock_every` 1,26–2,91 s contro 0,012 s della `reduction` → atomic **12× più lento con 1 thread, ~70–78× con 4–32**, lock **29× con 1 thread, fino a 203× con 4** (rapporti con la `reduction` allo stesso numero di thread), e peggiorano aggiungendo thread (contesa sulla stessa linea).
  - **Covarianza (dynamic,8)**: `par_critical` ≈ `par_reduction` (1,80–1,85 s a 16 thread, 176–180 GFLOP/s; su D = 100: 217 GFLOP/s). Motivo: entrambe sommano in una matrice privata e combinano una volta (D² = 250 000 valori per thread, trascurabile rispetto a N·D²/2). `par_atomic` (D = 100, atomic per blocco): 1,71–6,35 s, **21–37× più lenta** della `par_reduction` con lo stesso numero di thread. `par_cols` (righe di C divise tra thread, nessuna copia privata ma una barriera ogni 256 righe): più lenta già a 1 thread (13,6 contro 9,0 s: ogni thread rilegge tutta Z per le sue colonne), 2,70 s a 8 thread, e **10,8 s a 16 thread** su D = 500, 0,98 s a 32 thread su D = 100.
    - **Diagnosi del picco a 16 thread [deciso, verificato]**: ripetuto a mano su 10⁶ × 500: con attesa attiva (default) 2 run su 5 a 8,1 s (mediana 2,12, dev. std 2,7); con `OMP_WAIT_POLICY=passive` **1,97 s, dev. std 0,02**, e tempo CPU 23 s invece di 34 s. Spiegazione: 1,3·10⁶ / 256 ≈ **5 000 barriere**; alla barriera libgomp fa girare a vuoto i thread in attesa (spin); con tutti i 16 thread hardware occupati, se Windows/WSL sospende un thread, gli altri 15 lo aspettano girando, e ogni ritardo si moltiplica per migliaia di barriere. Con 32 thread (più thread che CPU) libgomp riduce già da sé lo spin, quindi il picco non c'è ma ogni barriera costa un cambio di contesto (D = 100: 0,98 s). È lo **stesso meccanismo dei picchi della power iteration** (5 barriere × ~16–100 iterazioni): 108–199 ms a 16 thread invece di 0,3 ms. Lezione: **le barriere frequenti sono il vero costo delle versioni con molte sincronizzazioni**, e con tutti i thread hardware occupati il costo diventa imprevedibile. Le misure ufficiali restano con la politica di default (quella che userebbe chiunque); la prova con `passive` è citata come verifica della causa.
  - **Normalizzazione, prima scrittura vs regime** (1,3·10⁶ × 500, 5,2 GB scritti): sequenziale prima volta 1,38–2,35 s, a regime **0,43 s** (24 GB/s) → la prima scrittura costa **3,2–5,5×** di più: page fault, il sistema operativo deve dare e azzerare ogni pagina (first touch). In parallelo anche i page fault si dividono tra i thread: prima volta 1,36 → 0,21 s (32 thread), a regime 0,43 → 0,177 s (8 thread, **59 GB/s**, tetto di banda). z-score e min-max identici (stessa operazione affine). Per questo la pipeline alloca Z una volta e la misura scarta il warm-up.
  - **Schedule e chunk** (8 e 16 thread):
    - statistiche per righe: tutte 0,154–0,166 s tranne `static,1` (0,223–0,230 s, +40 %): ogni thread prende una riga ogni 8, i thread vicini leggono righe adiacenti e il prefetch hardware lavora peggio; con blocchi grandi ogni thread scorre memoria contigua;
    - statistiche per colonne (copia column-major, cicli su D = 500 colonne): **chunk 4096 → 0,67–0,70 s, 4× più lento**: 4096 > 500, quindi **tutte le colonne finiscono a un solo thread** (sbilanciamento totale, gli altri restano fermi); con chunk 1 o dynamic/guided 0,157–0,18 s;
    - normalizzazione: chunk 1 (`static,1` 0,215–0,219, `dynamic,1` 0,195–0,205) più lento di tutti gli altri (0,170–0,186): con chunk di 1 riga (4 KB) aumenta il costo di distribuzione (dynamic: un'operazione atomica per riga) e peggiora la località; carichi uniformi → static va benissimo;
    - covarianza (`par_reduction`): 1,76–1,98 s per tutte le scelte, differenze entro ~10 %: il lavoro per blocco è grande, il costo di distribuzione è trascurabile.
    - **Conclusione**: con lavoro uniforme per riga `static` (default) è già ottimale; dynamic/guided servono solo quando il lavoro è sbilanciato; il chunk sbagliato può costare 4× (troppo grande rispetto al numero di iterazioni) o 40 % (troppo piccolo).
  - **Layout** (10⁶ × 500, vedi sopra perché 10⁶): per righe `rows` 0,371 s seq → 0,126 s a 8 thread (64 GB/s); per colonne sulla matrice per righe `bycols` **7,19 s seq (19× più lento**, 1 GB/s: ogni valore letto sta in una linea di cache diversa, conferma Cachegrind P12) → 1,47 s a 16 thread (scala, ma resta 12× peggiore); copia column-major `colmajor` 0,548 s seq → 0,121 s a 16 thread (66 GB/s), ma la trasposizione costa 0,42–1,77 s, più di quanto fa risparmiare. → Per dati row-major si lavora per righe con `reduction` su array.
  - **Statistiche parallele a 1 thread più lente del sequenziale → risolto [deciso]**: nella misura finale su 10⁶ × 100 era +20 % (0,104 contro 0,086 s), ma nella stessa esecuzione tutti gli stadi erano più lenti del 10–20 % (z-score 0,075 contro 0,067, proiezione 0,042 contro 0,035): disturbo di quella singola esecuzione. Ripetuto a mano (2026-12-17): pipeline 0,087 contro 0,084 s (+4 %), programma `stats` 0,087 contro 0,086 s. Il costo reale della versione parallela con 1 thread è quindi ~0–4 % (regione parallela, copie private delle riduzioni, combinazione): normale overhead di OpenMP. (Anche il report di vettorizzazione è uguale: tutti i cicli interni a 32 byte in entrambe le versioni.) Con D = 500 invece la differenza è **stabile**: programma `stats` su 10⁶ × 500, due prove: 0,368–0,376 contro 0,402 s (**+7–9 %**); layout `rows_par` contro `rows_seq` (stesse funzioni) 0,41 contro 0,37 s. Causa **non indagata [ipotesi]**: il corpo della regione parallela è compilato in una funzione separata, dove le copie private delle riduzioni sono raggiunte tramite puntatori, e il compilatore può generare codice un po' meno efficiente (controlli o accessi in più) anche se il ciclo resta vettorizzato. In relazione: "con 1 thread la versione parallela costa 1–9 % in più del sequenziale (overhead di OpenMP)"; lo speedup è sempre calcolato rispetto al **sequenziale** vero, non alla versione parallela con 1 thread.
- **Grafici della relazione [deciso]** (2026-12-17): `scripts/plot_results.py <cartella misure> results/figures` + `scripts/plot_roofline.py <cartella misure> results/figures/roofline`; PDF per LaTeX, PNG per le slide. Tutti dai dati di `results/final/20261217-1354/`.
  - `speedup_stages`: speedup per stadio + pipeline intera (1,3·10⁶ × 500) con la retta ideale → mostra quali stadi si fermano al tetto di banda;
  - `speedup_datasets`: speedup totale sui tre dati (sintetico D = 500, D = 100, ESA) → ruolo di Amdahl/Gustafson (più lavoro di calcolo = più speedup); il calo di D = 100 a 16 thread è il picco della power iteration;
  - `time_breakdown`: tempo per stadio impilato (secondi) e quota percentuale → Amdahl: gli stadi di memoria (statistiche, z-score, proiezione) passano dal 12 % al 20 % del tempo. Le barre usano la **somma delle mediane per stadio**, non la mediana del totale (le mediane dei singoli stadi possono venire da run diversi e non si sommano esattamente: 10,07 contro 10,25 s nel sequenziale) → da dire nella didascalia;
  - `simd`: rapporto tempo senza/con SIMD per stadio, sequenziale e 16 thread;
  - `reductions`: somme per colonna, D = 100 (con atomic/lock su ogni elemento) e D = 500; le 5 versioni "somme private + combinazione" sono una sola linea con fascia grigia (min–max tra le varianti), perché sono indistinguibili;
  - `covariance_variants`: le quattro strategie di sincronizzazione, D = 500 e D = 100;
  - `first_touch`: z-score con output nuovo vs già usato;
  - `schedules`: 9 schedule × 4 cicli a 8 thread, tempo relativo a `static`; in arancio quelle > 1,2× (sbilanciamento o chunk troppo piccolo);
  - `layout`: per righe, per colonne, copia column-major e costo della copia;
  - `roofline`: ora sequenziale e **16 thread** (configurazione migliore, prima 8). Lo script sceglie da solo il file della misura finale (`pipeline_synthetic_n1300k_d500.csv`) o quello vecchio.
  - **Scelte di stile e motivi**: stessi 4 colori del roofline in ordine fisso, e **ogni entità ha sempre lo stesso colore** in tutte le figure (es. covarianza verde); il nero è per la pipeline intera e il sequenziale (linea tratteggiata); assi del tempo in **scala logaritmica** quando le varianti differiscono di 10–100× (altrimenti le linee buone sarebbero schiacciate sullo zero), con tacche 0,1–0,2–0,5–1 scritte come numeri normali; barre d'errore min–max sui tempi; linea verticale punteggiata a 16 = thread hardware (oltre c'è oversubscription); un solo asse y per grafico.
  - **Roofline, nota**: a 16 thread la proiezione risulta al **106 % del tetto di memoria** (legge 5,2 GB in 0,0737 s = 70,6 GB/s, il miglior kernel STREAM a 16 thread fa 66,6, a 12 thread 68,4). Motivo: la proiezione legge soltanto (quasi niente scritture), come il kernel "read", che ha variabilità del 3–5 % tra le misure; il tetto è misurato, non teorico. Nella relazione: "al tetto di banda, entro l'incertezza della misura".

#### Fase 8 – Analisi
- Speedup ed efficienza per stadio e per la pipeline (grafici come in `report/img_studio/make_charts_parallel.py`).
- Banda (GB/s) e GFLOP/s contro i limiti misurati (STREAM) e teorici (picco FLOP) → **roofline** (fatto, P13).
- Legge di **Amdahl** (quota degli stadi di memoria che cresce con i thread) e **Gustafson** discussa **senza** esperimento di weak scaling: le linee guida chiedono il confronto con Amdahl e Gustafson; i nostri tre problemi (10⁶ × 100, 10⁶ × 500, ESA 14,7·10⁶ × 76) hanno frazioni parallele diverse. Con D = 500 la covarianza (la parte che scala) pesa l'87 % del sequenziale e lo speedup è più alto (4,9×) che con D = 100 (61 %, 3,8×) o ESA (57 %, 3,5×) (misure finali): un problema "più grande" nella parte parallela scala meglio, che è l'idea di Gustafson.
- Lettura dello speedup insieme ai tempi assoluti (P6: senza SIMD lo speedup sembra migliore solo perché il sequenziale è più lento).

### README del repository **[deciso]** (2026-12-18)
- **Solo numeri ufficiali** (`results/final/20261217-1354`): quelli di sviluppo sono a 3,1 GHz e non si confrontano; il README lo dice.
- **Per primo un avvio rapido su 10⁶ × 100** (0,8 GB): chi valuta può provare la pipeline in pochi minuti, senza scaricare i dati ESA.
- **Due tabelle di parametri** (argomenti dei programmi; thread, schedule, SIMD), come chiede la traccia. Avviso su `OMP_SCHEDULE`: il default di libgomp è `dynamic,1`.
- **MD5 dell'archivio ESA** nel README: i canali sono pickle Python, che possono eseguire codice all'apertura, quindi si usa solo l'archivio ufficiale verificato.
- **Verifica**: su un clone pulito eseguiti le tre build, generazione, pipeline, validazione PCA (tutti i controlli OK), ThreadSanitizer (0 segnalazioni), grafici e `--inplace`. Non rieseguiti: download e ricampionamento ESA, `run_final.sh`.
- La build ThreadSanitizer (clang++, `-O1`) avvisa 4 volte "loop not vectorized" in `layout.cpp`: innocuo, quella build cerca data race e non si usa per i tempi.

## Results and analysis — osservazioni per la relazione
Messaggi principali emersi da P1–P15, già pronti per le sezioni "Results" e "Discussion". **Numeri aggiornati alle misure finali** (`results/final/20261217-1354/`, matrice 1,3·10⁶ × 500 se non indicato; la parte layout usa 10⁶ × 500) **[deciso]**, 2026-12-17. Le sezioni P1–P15 restano come diario dello sviluppo, con i numeri delle sessioni di allora.

### Le ipotesi iniziali: cosa è stato verificato
- **Statistiche e normalizzazione limitate dalla banda di memoria** → **confermato**. Con 8–16 thread arrivano al tetto misurato con STREAM (statistiche 65 GB/s ≈ read, z-score 59 GB/s ≈ triad) e smettono di migliorare (statistiche 3,2×, z-score 2,4×); SIMD a 16 thread dà 1,19× sulle statistiche e 1,02× sullo z-score.
- **Covarianza più vicina al limite di calcolo, scala meglio** → **confermato**: 5,3× con 16 thread nella pipeline (5,6–5,9× sui dati ESA e su D = 100); SIMD vale 2,3× in sequenziale e resta 2,1× a 16 thread.
- **Squilibrio con `static` dovuto agli E-core** → **debole**: nelle misure finali, covarianza `par_reduction` a 16 thread `dynamic` 1,78 contro `static` 1,87 s (−5 %); a 8 thread `static` è anzi il migliore (1,77). Nello sviluppo (P4) la differenza sembrava maggiore (1,75 contro 2,04 s), ma con la CPU in risparmio energia. Nella divisione per colonne si somma anche lo squilibrio del triangolo (le prime colonne hanno più lavoro).
- **Power iteration troppo piccola per i thread** → **confermato**: con D = 500 è 0,5 ms in sequenziale (0,005 % del tempo); in parallelo arriva a 0,2 ms (2,4×) con 4 thread, poi le barriere a ogni iterazione costano quanto il calcolo; con 16 thread su D = 100 e ESA ha picchi di 108–199 ms (thread sospeso alla barriera), con 32 thread ~19 ms (oversubscription).

### Osservazioni trasversali (per "Discussion")
1. **Il limite di ogni stadio decide quanto aiutano thread e SIMD** (base per il roofline):
   - stadi di **memoria** (statistiche, z-score, proiezione): pochi flop per byte letto → saturano la RAM con 4–8 thread; SIMD e thread oltre quel punto non servono;
   - stadio di **calcolo** (covarianza, ~D flop per valore letto): thread e SIMD si **moltiplicano**.
   - Con la pipeline: la covarianza è l'87 % del tempo sequenziale, quindi lo speedup totale (4,9× con 16 thread) segue quello della covarianza (5,3×); ma con molti thread la quota degli stadi di memoria **cresce** (statistiche + z-score + proiezione dal 12 % al 20 % del tempo, figura `time_breakdown`) → effetto di **Amdahl**: la parte che non scala diventa sempre più importante.
2. **Lo speedup da solo inganna; va letto insieme al tempo assoluto**. Due casi misurati:
   - senza SIMD lo speedup dei thread è più alto (5,7× contro 4,9× a 16 thread) solo perché il sequenziale è più lento: il tempo resta 1,9× peggiore (3,99 contro 2,10 s);
   - leggere la tabella per colonne (`bycols`) ha speedup 4,9× ma resta 11× più lento della versione giusta (1,47 contro 0,13 s).
   - Codice più lento è meno limitato dalla memoria (o è limitato dalla latenza, che più thread nascondono) → "scala meglio". Per questo in relazione: sempre tempi assoluti + speedup, e il riferimento sequenziale è il **miglior** codice sequenziale (con SIMD, senza runtime OpenMP).
3. **L'ordine di accesso alla memoria conta più di thread e SIMD**: leggere per colonne una tabella per righe è 19× più lento in sequenziale (10⁶ × 500, misure finali; 47× nello sviluppo con la CPU lenta, P7), molto più di quanto si guadagna con 16 thread. Conta che l'accesso sia **contiguo** (cache line usate per intero, prefetch, vettori con load contigui), non la direzione: con i dati per colonne la lettura per colonne è veloce come quella per righe. La trasposizione però costa 3–5 volte le statistiche (0,42–1,77 s).
4. **Sincronizzazione: il costo dipende da quante volte la si fa, non da quale costrutto**:
   - riduzione con `reduction`, somme private + `critical`, somme private + `atomic` alla fine → tempi uguali (una sincronizzazione per thread);
   - `atomic` a ogni elemento → 12× più lento già con 1 thread, ~75× con più thread; lock a ogni elemento 29× con 1 thread, fino a 203× (D = 100); nella covarianza `par_atomic` 21–37× più lenta;
   - per la covarianza (matrice D × D privata per thread) `critical` e `reduction` sono uguali: la fusione finale è piccola rispetto al calcolo (P4).
5. **False sharing**: accumulatori condivisi in un array "interleaved" (thread vicini sulla stessa cache line) → 22–30× più lento delle somme private a 8 thread (1,74 contro 0,080 s su D = 500), peggio del sequenziale già con 2 thread; con padding a 64 byte il problema sparisce (P2). TSan non lo vede: non è una race, si vede solo misurando.
6. **Prima scrittura (first touch)**: la prima volta che si scrive un output nuovo, il sistema deve assegnare le pagine (page fault) → la normalizzazione su output nuovo è 3,2–5,5× più lenta che a regime (1,38–2,35 contro 0,43 s seq); anche i page fault si dividono tra i thread (1,36 → 0,21 s con 32 thread). In una pipeline reale conviene allocare gli output una volta e riusarli; nelle misure va dichiarato quale caso si misura.
7. **Divisione del lavoro: per righe con riduzione o per colonne senza riduzione?**
   - Statistiche: per righe + `reduction` su array e per colonne (dati column-major) danno la stessa velocità in parallelo (P7).
   - Covarianza: per colonne (`par_cols`) è esatta (uguale al sequenziale) ma più lenta (2,70 contro 1,88 s a 8 thread) per le barriere tra blocchi di righe e lo squilibrio del triangolo; con 16 thread le ~5 000 barriere la portano a 10,8 s (attesa attiva + thread sospesi, verificato con `OMP_WAIT_POLICY=passive`: 1,97 s).
   - Lezione: meno sincronizzazioni + lavoro bilanciato > evitare la riduzione a tutti i costi.
8. **Schedule**: negli stadi regolari e di memoria lo schedule conta poco (differenze ~10 %, vicine al rumore), tranne i casi estremi: `static,1` (+42 % statistiche, +24 % z-score: prefetch e località), `dynamic,1` (+16 %, costo della coda) e chunk più grande del lavoro (3,7×: un solo thread lavora con chunk 4096 su 500 colonne); `dynamic` aiuta dove il lavoro è sbilanciato (triangolo della covarianza) o i core sono diversi (P/E). Attenzione al default di libgomp con `schedule(runtime)` senza `OMP_SCHEDULE`: `dynamic,1`, che rallentava le statistiche fino a 1,26–1,5× invece di 4× (P1).
9. **Precisione e ordine delle somme**: in parallelo cambia l'ordine delle somme → differenze ~10⁻¹⁴ dal sequenziale, attese e accettabili; dove ogni elemento è calcolato allo stesso modo (normalizzazione, `par_cols`, 1 thread) il risultato è **identico bit per bit**. Le scelte numeriche (double, due passate corrette, D3) contano molto più del parallelismo per l'accuratezza.
10. **Hyperthreading e 16 thread**: da 8 a 16 thread i miglioramenti sono piccoli o nulli negli stadi di memoria (statistiche 0,166 → 0,159 s, z-score 0,175 → 0,182 s); la pipeline passa da 2,24 a 2,10 s solo grazie alla covarianza; con 16 thread su 16 thread hardware un thread sospeso dal sistema blocca tutti alla barriera (valori anomali della power iteration e di `par_cols`, vedi punto 7). In relazione: dichiarare 6P + 4E, hyperthreading sui P-core, WSL 2.
11. **Metodo**: ThreadSanitizer + Archer ha richiesto un'opzione per evitare un falso allarme di libomp, e un test con una race voluta per fidarsi dello strumento (fase 4); `-fno-tree-vectorize` da solo non spegne SIMD con `-fopenmp` (P6). Entrambi sono esempi di "verificare gli strumenti prima di fidarsi dei risultati".

### Figure per la relazione
- **Fatte** (2026-12-17), in `results/figures/` (PDF + PNG): `speedup_stages`, `speedup_datasets`, `time_breakdown`, `simd`, `reductions`, `covariance_variants`, `first_touch`, `schedules`, `layout`, `roofline`. Contenuto, scelte di stile e motivi: Fase 7, "Grafici della relazione".

## Discussion
- Struttura proposta: (1) limite di ogni stadio e roofline; (2) Amdahl sulla pipeline; (3) speedup contro tempo assoluto; (4) sincronizzazione e false sharing; (5) limiti dell'ambiente (WSL 2, P/E core, rumore); (6) lezioni apprese. Contenuti: vedi "osservazioni trasversali" sopra.
- Gustafson: discusso con le tre dimensioni del problema, senza weak scaling (escluso perché extra, vedi Fase 7).

## Conclusions
- (da riempire)
