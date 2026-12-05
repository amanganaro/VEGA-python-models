# CDDD: verifica del porting dell'encoder da TensorFlow a NumPy

Data: 4 dicembre 2026

## Perché

Il calcolo dei descrittori CDDD caricava un checkpoint TensorFlow di 635 MB attraverso il pacchetto
`cddd`, che vincolava tutto a TensorFlow 1.10 e quindi a Python 3.6. Due obiettivi: ridurre il file
del modello a quello che serve davvero all'inferenza, ed eseguirlo senza importare TensorFlow.

## Che cosa conteneva il checkpoint

L'inventario completo (`tools/export_encoder_weights.py --inventory`) ha trovato 111 variabili per
606 MB. La ripartizione:

- ogni peso addestrabile compare **tre volte**: il valore e i due slot dell'ottimizzatore Adam
  (`/optimizer`, `/optimizer_1`), che servono solo a riprendere l'addestramento;
- il **decoder** rispecchia l'encoder e ne raddoppia la dimensione;
- la testa ausiliaria **Feature_Regression** prediceva sette proprietà molecolari durante
  l'addestramento.

All'inferenza serve il solo encoder: 15 variabili, **100,2 MB**, cioè circa un sesto del file.

| | prima | dopo |
|---|---|---|
| modello su disco | 635 MB (checkpoint TF) | 100 MB (`encoder_model/cddd_encoder.npz`) |
| dipendenze | TensorFlow 1.10, Python 3.6 | numpy, pandas, rdkit |
| ambiente | `VEGA_cddd_V2` dedicato | `VEGA_global_V4`, lo stesso degli altri moduli |

## Architettura riprodotta

Dal modo `ENCODE` di `NoisyGRUSeq2SeqWithFeatures`: tokenizzazione con la regex originale, embedding
dei caratteri (40 token × 32), tre GRU impilate (512, 1024, 2048) con mascheratura per lunghezza,
concatenazione degli stati finali (3584), strato denso a 512 e `tanh`. Dropout e rumore gaussiano
esistono solo in addestramento e non entrano nel percorso di inferenza, né prima né ora.

## Accuratezza

Confronto su **5456 molecole** uniche, preprocessate, provenienti dai training set di
`apical-cardio-tox` e `mitochondrial-dysfunction` più casi limite.

| confronto | scarto massimo | mediano |
|---|---|---|
| NumPy vs TF 1.10 | 3,2e-06 | 1,3e-07 |
| NumPy vs TF 2.10 | 3,8e-06 | 1,5e-07 |
| **TF 1.10 vs TF 2.10** | **3,5e-06** | 1,6e-07 |

La terza riga è il metro di paragone: due versioni di TensorFlow, sullo stesso checkpoint,
differiscono tra loro quanto NumPy differisce da entrambe. Lo scarto è l'arrotondamento del float32
accumulato su 50-80 passi di ricorrenza, non una discrepanza di implementazione. I descrittori
stanno in [-1, 1].

Confronto end-to-end dell'applicazione (44 molecole, incluse 4 scartate dal preprocessing): stesse
righe scartate, stessi SMILES preprocessati, scarto massimo 1,6e-06.

## Preprocessing e versione di rdkit

Il preprocessing è stato eseguito su tutte le 5767 molecole dei dataset con rdkit 2021.03.5
(ambiente antico) e rdkit 2023.03.3 (`VEGA_global_V4`): gli SMILES prodotti sono **identici**. È il
motivo per cui si può usare `VEGA_global_V4` senza costruire un ambiente dedicato.

Una correzione necessaria: l'originale restituiva `np.float("nan")` in caso di errore. Quell'alias
è stato rimosso in NumPy 1.24, quindi su NumPy recente sollevava un'eccezione proprio dentro il
blocco `except` che doveva assorbire una molecola illeggibile, facendo fallire ogni SMILES non
valido. Ora è `float("nan")`, che è il valore che l'originale produceva.

## Riproducibilità: il punto centrale

L'`app-cddd.py` precedente riempiva l'ingresso con molecole finte fino a un multiplo di 128 righe,
perché con TensorFlow la stessa molecola poteva tornare con descrittori diversi a seconda dello
stato in cui il processo era partito.

### Che cosa è cambiato

Con NumPy il problema dei processi **sparisce**: 20 ripetizioni nello stesso processo e 10 processi
separati danno risultati identici bit a bit. Resta però una dipendenza di natura diversa: NumPy
moltiplica le matrici tramite BLAS, che sceglie come suddividere e accumulare i prodotti in base
alla **forma** delle matrici. Nella prima versione, che seguiva la lunghezza della lista, la stessa
molecola cambiava di 1,1e-06 a seconda di quante molecole le venivano sottoposte insieme e in quale
ordine.

### La causa precisa

L'esperimento decisivo è codificare un blocco fatto di copie della **stessa** molecola: ogni riga ha
ingresso identico, quindi ogni riga diversa in uscita rivela un percorso di calcolo diverso.

La BLAS di questo ambiente è **Intel MKL** (`libblas 3.9.0 ..._mkl`, `mkl 2024.2.2`), che arriva
come dipendenza di pytorch; la macchina di prova è un Intel Core i7-1255U, privo di AVX-512, quindi
MKL adopera i kernel AVX2. Quei kernel moltiplicano a pannelli di **sei righe** e rifiniscono il
resto con codice separato, che non
somma nello stesso ordine. Le dimensioni di blocco con **resto 2 nella divisione per 6** falliscono,
e divergono sempre le ultime due righe: 8, 20 e 32 falliscono, mentre 4, 12, 16, 24 e 48 no. In più
un blocco grande viene spezzato tra i thread della CPU, e ogni troncone ha il proprio resto: 64
righe sono sicure con un thread solo ma si dividono in due tronconi da 32 con quattro thread, e quindi
falliscono.

Questa geometria appartiene ai kernel in uso, non alla moltiplicazione fra matrici: forzando MKL sul
percorso SSE o su quello portabile (variabile `MKL_CBWR`), anche 8, 32 e 64 diventano uniformi.

### La soluzione

L'encoder lavora sempre a blocchi di **16 righe**, completati con righe vuote invece che con
molecole finte. Sedici righe sono troppo poche perché BLAS le divida tra i thread, qualunque sia il
loro numero, e 16 ha resto 4: verificato uniforme da 1 a 12 thread, su tre percorsi di istruzioni
diversi di MKL e su 8 molecole di lunghezze diverse. Poiché la riga *i* di un prodotto matriciale
dipende solo dalla riga *i* dell'operando
sinistro, le righe di riempimento non possono toccare le molecole, e a forma fissata non possono
farlo nemmeno le altre molecole: quello che una molecola riceve è determinato dai suoi soli token.

Rispetto al riempimento con molecole finte questo è anche più semplice: le righe vuote non devono
sopravvivere al preprocessing né essere scartate per posizione.

### Esito

`tools/check_encoder_determinism.py`, tutto su uguaglianza bit a bit:

| controllo | esito |
|---|---|
| righe dentro un blocco | tutte identiche |
| dimensione della lista, molecole vicine, posizione | identico |
| ordine della lista invertito | identico su 300 molecole |
| 20 ripetizioni nello stesso processo | identico |
| 10 processi separati | identico |

**Avvertenza.** Sono proprietà della BLAS installata e della CPU, non garanzie di NumPy. Lo
strumento va rieseguito ogni volta che cambiano macchina, CPU, NumPy o BLAS.

### Che cosa è garantito e che cosa no

Vanno tenute distinte due cose.

1. **La stessa installazione risponde sempre allo stesso modo.** È ciò che serve a VEGA, è ciò che
   mancava con TensorFlow ed è ciò che le verifiche qui sopra accertano.
2. **Due macchine diverse danno gli stessi valori.** Questo non è garantito, non lo era nemmeno con
   TensorFlow, e non è l'obiettivo del lavoro.

La BLAS non dipende dalla versione di Python: è un pacchetto conda a sé. Qui è MKL perché pytorch
la richiede; in un ambiente senza pytorch conda installerebbe probabilmente OpenBLAS, con una
geometria dei kernel diversa. Inoltre lo yaml **non fissa** la BLAS: `numpy=1.26` e `pytorch=2.5.1`
lasciano al risolutore la scelta della build di MKL, quindi lo stesso yaml installato fra sei mesi
può portare una versione diversa. Per congelarla davvero servirebbe fissare esplicitamente `mkl` e
`libblas`, o distribuire un file di lock.

Infine MKL sceglie il percorso di istruzioni **a tempo di esecuzione**, in base alla CPU trovata.
Misurato: forzando `MKL_CBWR` su `SSE4_2` o su `COMPATIBLE` i descrittori cambiano rispetto al
percorso AVX2 predefinito. Quindi CPU di generazioni diverse possono dare valori diversi nelle
ultime cifre, e su architetture non x86 (per esempio Apple Silicon) non c'è MKL del tutto.

Se un giorno servisse anche l'identità fra macchine diverse, la leva esiste: `MKL_CBWR=AVX2` fissa
il percorso, e sulla macchina di prova non è costata nulla di misurabile (i tempi su questo portatile
oscillano troppo per dire di più). Vale però solo finché la BLAS è MKL. Nel frattempo la proprietà
che conta è stata verificata su tre percorsi diversi di MKL, non solo sul predefinito.

## Effetto sui modelli a valle

Su 1500 molecole, confrontando le predizioni ottenute dai descrittori TF 1.10 e da quelli NumPy.

| modello | tipo | esito |
|---|---|---|
| `ace-ontox` | foresta a voto (PMML, 350 alberi) | **nessun cambio di classe**; probabilità mossa su 37 molecole su 1500, sempre di multipli esatti di 1/350, da 1 a 16 voti (massimo 0,046) |
| `dili-bayer` | ensemble PyTorch, uscite continue | scarto massimo 1,2e-06 su uscite che spaziano in [0, 1] |
| `mitochondrial-dysfunction` | classe più dominio di applicabilità | output **identico byte per byte**, verdetto di dominio compreso |

Lo spostamento su `ace-ontox` è lo stesso ordine di grandezza che il commento del codice precedente
attribuiva alla variabilità di TensorFlow tra un'esecuzione e l'altra (fino a 0,053). La differenza
è che prima quel movimento poteva capitare **tra due esecuzioni identiche**, mentre ora il risultato
è stabile: cambia una volta sola, nel passaggio da TensorFlow a NumPy.

## Prestazioni

Tempi misurati su 12 core, caricamento del modello escluso dove indicato.

| | TF 1.10 | NumPy |
|---|---|---|
| caricamento del modello | circa 4,7 s | 0,13 s |
| 44 molecole, end-to-end | 24,6 s | 2,5 s |
| 5456 molecole, sola codifica | circa 90 s | 226 s |

Su liste corte siamo molto più veloci, perché sparisce sia l'avvio di TensorFlow sia il riempimento
a 128 righe. Su liste lunghe siamo circa 2,5 volte più lenti: il ciclo sui passi temporali è in
Python e il blocco da 16 righe sfrutta la CPU meno di uno grande.

Se la velocità sulle liste lunghe dovesse contare, i blocchi sono indipendenti tra loro e ciascuno è
deterministico a qualunque numero di thread, quindi si possono calcolare più blocchi in parallelo
(NumPy rilascia il GIL durante le chiamate BLAS) senza toccare i risultati. Non è stato fatto.

## Licenza

`cddd_encoder.py` e `cddd_preprocessing.py` derivano dal progetto CDDD di Robin Winter
(<https://github.com/jrwnter/cddd>), Copyright (c) 2018 Jan Robin Winter, licenza MIT. Il file
`LICENSE` resta nella cartella e i due moduli riportano l'attribuzione.
