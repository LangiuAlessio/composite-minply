# PREREG — campagna di revisione del paper Solids (16/11/2026)

Scritta PRIMA di lanciare. Driver: `run_revision.py`.

## W1 — B, D, E rifatte con la verifica DENTRO il loop (R1.2, R1.3, R1.4, R3.6)

**Unica modifica rispetto a run_b/run_d/run_e:** l'obiettivo. Ogni valutazione risolve il buckling al carico nominale e al
doppio e applica `check_scale_invariant` (BLF·|F| costante entro 1 %); un laminato che fallisce vale −1,0 (come una solve
fallita) e consuma la sua valutazione. Identici: bracci (8), semi (0..19), budget (688), file di set-up (b/d/e_setup.json,
letti e non riscritti), generatori, mu, beta. In piu' si registrano per ogni run i 10 migliori laminati ammissibili
distinti (verificati) e le valutazioni respinte.

Run: B 960 (Σ4/Σ8 × 3 casi × 8 bracci × 20 semi, 48/50/54 lamine), D 480 (Σ4, 100), E 480 (Σ8, 100, tabella C++).

**Controlli prima dei numeri (cancelli):**
- C-POS (fatto 16/11 in locale, ccx 2.21): il laminato del 9,974 di B (Σ8 taglio) e' respinto dall'obiettivo verificato
  (9,974 → 2,216 al doppio carico, invece di 4,987); il consegnato dello stesso blocco passa (4,2146). ✅
- C-RIPRO: una run senza alcuna valutazione respinta deve dare lo STESSO `best` della campagna originale (entro 1e-6,
  tolleranza fra ccx 2.21 e 2.23 gia' misurata il 03/10). Si controlla su TUTTE le run con `rejected == 0`; una sola
  discordanza ferma l'analisi finche' non e' spiegata.
- C-CONTEGGIO: 960 + 480 + 480 righe, nessun duplicato (alpha, case, arm, seed), nessuna mancante.

**Ipotesi e misure (le stesse dei PREREG B/D/E, rifatte sui dati verificati):** HB1-HB3/HD/HE con gli stessi test
(Mann-Whitney unilaterale, p = max(asintotico, permutazione 20 000), Holm sui blocchi). In piu', dichiarato ora:
- effect size: Cliff's delta con IC 95 % bootstrap (10 000 ricampionamenti, percentili) per ogni confronto guidato/originale;
- **nota per R3.6:** i semi sono condivisi solo come INDICE (`random.Random(104729*seed+7)` per tutti i bracci, stream che
  divergono subito); i campioni sono trattati come indipendenti, come nel paper. Riportato anche il Wilcoxon appaiato sul
  seme come analisi di sensibilita', non come test primario;
- per ogni run: numero di valutazioni respinte; confronto `best` verificato contro `best` originale.

**Gate a posteriori (solo B; D/E non hanno gate statico/frequenza, come nei PREREG originali):** i 10 migliori laminati
di ogni run passano per `full_screen` (sforzi e spostamento shell, f1 > 600 Hz, Q < 1) piu' invariante di scala. Misure:
quota di run il cui best e' pienamente fattibile; quota di run con almeno un laminato pienamente fattibile fra i 10;
miglior fattore pienamente fattibile per run (R1.3, R1.4). Bande di variabilita' (IQR e 10-90 %) sulle tracce (R1.3).

### Emendamento A1 (16/11, ~12:50, dopo 16 run di B; nessuna ipotesi guardata)
Le prime 16 run con la regola «respinto = −1» hanno dato 31 disaccordi, tutti con fattore ≈ 1 al nominale e ≈ 4,4 al
doppio. Diagnosi in locale (ccx 2.21), prodotto BLF·F alle scale 0,25/0,5/1/2/4: laminato della valutazione 4 di ACO-U s5
(S4 assiale) 0,97822 esatto a 0,25-1, 8,67606 esatto a 2-4 → il solve di CONTROLLO salta il modo piu' basso; laminato
del 9,97 (S8 taglio) 10,09/10,04/9,97 (deriva, non e' un autovalore) e 4,43267 esatto a 2-4 → il solve NOMINALE lo
salta; consegnati costanti alla 5a cifra. In entrambi i guasti il solutore salta il modo piu' basso e ne restituisce uno
superiore, mai uno inferiore. **Regola nuova:** in caso di disaccordo vale il prodotto PIU' BASSO (normalizzato al
nominale); −1 solo se il nominale fallisce. Registrati `rejected` (disaccordi) e `corrected` (disaccordi in cui il
nominale era il piu' alto, cioe' la campagna originale avrebbe usato un valore spurio). **C-RIPRO diventa:** ogni run
con `corrected == 0` riproduce il best originale (regola piu' forte: i falsi allarmi non cambiano piu' la traiettoria).
Output della regola −1 conservati sui nodi come `regola-meno1_*` (16 run di B, D parziale), non usati nelle analisi.

## W2 — sensibilita' dell'indice di delaminazione Q (R1.5)
I sei disegni consegnati: Q con mesh in y di 10, 25, 50 elementi (Δy 5, 2, 1 mm) e banda di 1, 2, 3 righe dove sta
dentro 2-5 mm, piu' la banda pari a d0 = 2 mm esatti (Δy = 2 mm, una riga). Esito: se Q < 1 regge per tutti.

### Emendamento A2 (16/11, ~16:00; W2, nessun risultato di 40x25/20x50/40x50 visto)
Prima corsa di W2 persa: il solido 40x50 con SPOOLES chiede ~12 GB e >900 s (OOM del cgroup con 2 processi), e
SPOOLES va in segfault (segnale 11, ~3 GB, dopo ~60 s) gia' a 40x25 e 20x50, con ccx 2.23 sui nodi e 2.21 in locale.
**W2 si fa con `*STATIC,SOLVER=ITERATIVE CHOLESKY` su tutte e cinque le mesh** (serie coerente). Controllo di
equivalenza a 20x10 e 20x25 (S4|c1_axial, S8|c3_combo, tre D0): Q entro 0,07 %, spostamento entro 0,005 % da
SPOOLES. Un solve per (laminato, mesh), Q per ogni D0 dallo stesso campo (la banda e' post-processing). Righe SPOOLES
20x10/20x25 conservate come `spooles_w2_*`; laminati: i sei consegnati piu' LP46 e LP52.

## W3 — margine di frequenza del laminato a 46 lamine (R1.6)
Il 46 (assiale, Σ8, f1 = 603,7 Hz) e i sei consegnati: f1 su 5 mesh (10×5 … 80×40) e con E1, E2, G12, densita' e
spessore di lamina a ±5 % (uno alla volta). Esito: la mesh converge entro 0,5 %? Quanta perturbazione porta il 46 sotto 600?

## Host
nodi del cluster (node02-node08, nodeR2-nodeR4); un sistema HPC esterno solo se i nodi non bastano. Stima (da misurare sulla
prima ora): ~1 070 core-h per W1 (2 solve per valutazione: ~1 s a 48 lamine, ~1,7 s a 100), W2-W3 < 20 core-h.
