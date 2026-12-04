# Esplorazione del 29 novembre - 2 dicembre 2026: cosa emerge rileggendo il progetto (versione 2)

Documento di lavoro per Davide (non per il professore). La versione 1 è stata verificata da due revisori indipendenti
(santa-method): entrambi l'hanno bocciata per frasi di sintesi troppo forti e per la descrizione di due lavori vicini.
Questa versione applica tutte le loro correzioni; i numeri sono stati ricontrollati con codice sui file.

Aggiornato il 4 dicembre 2026 dopo l'audit esterno (vedi `docs/findings.md`, sezione "External review and fixes"):
la concentrazione dei disaccordi sugli input che l'exit 9 sbaglia è ristretta a dove vale davvero (sezioni 0 e 1.1),
le righe della tabella 1.1 dicono che sono probabilità condizionate, e la sezione 1.5 aggiunge le tabelle ImageNet
della Fase D, dove sotto corruzione la concentrazione sparisce (`ESPL/check_imagenet_d10.py` e `.log`).

Cartelle: `ESPL = outputs/fable_review/esplorazione_30nov/` (script, riepiloghi, questo documento) e
`RUNS = outputs/esplorazione_30nov_runs/` (CSV per rete, fuori da git). Nessun file preesistente è stato modificato.

## 0. In breve

Ambito: 24 ResNet-20 multi exit su CIFAR-10-C e CIFAR-100-C (corruzioni sintetiche), più i logit ImageNet puliti
di Fast yet Safe. ε = 0,05 e δ = 0,1 se non detto altrimenti.

- Non c'è una scoperta rivoluzionaria. C'è un risultato solido che spiega il calo dei savings, la domanda concordata
  con il professore: alla soglia ricalibrata, da severity 3 su CIFAR-10 e a ogni severity su CIFAR-100, meno della
  metà del consistency risk realizzato viene da disaccordi dannosi (exit usato sbagliato, exit 9 giusto). Il resto
  sono casi in cui sbaglia anche l'exit 9 o in cui l'exit usato ha ragione e l'exit 9 no. La quota dannosa scende
  soprattutto perché l'exit 9 sbaglia più spesso. Sulle corruzioni di CIFAR i disaccordi si concentrano sugli input
  che l'exit 9 sbaglia (rapporto mediano da circa 5 sul pulito a circa 2 a severity 5), ma non ovunque: la
  concentrazione sparisce nel 4% dei domini di CIFAR-10 (rumore e glass blur) e nel 3% di CIFAR-100, e sulle tabelle
  ImageNet della Fase D sotto corruzione il rapporto è tra 0,77 e 1,18.
- La soglia pulita tenuta sotto shift viola la consistency nel 79-90% dei casi su CIFAR-10 a severity 3-5, ma
  l'accuracy netta del sistema resta entro ε da quella dell'exit 9 nel 97-99% dei casi (100% su CIFAR-100). I soli
  disaccordi dannosi però superano ε nel 16% dei casi su CIFAR-10 (contro il 9-11% di un controllo valido su di
  loro), nel 34-38% con il regime disjoint, e nel 35% a severity 5 sulle corruzioni di conferma.
- Ricalibrare (M2) costa su CIFAR-10 da 0,076 a 0,126 di savings e porta in media da 0,2 a 0,7 punti di accuracy (fino
  a 11,8 in singoli casi: tutti i 53 casi sopra 5 punti sono del regime disjoint); su CIFAR-100 costa da 0,011 a 0,025
  e non porta accuracy.
- I confronti a parità di compute, quelli equi, danno risultati negativi netti: joint_sd ha più savings certificati
  di joint e di mixed ma meno accuracy a parità di compute su 3 seed su 3 a ogni severity su CIFAR-100; l'adattamento
  delle teste dà al più 0,8 punti su CIFAR-10 e nulla su CIFAR-100; la BN adaptation dà da 8 a 17 punti (2 reti per
  dataset) e il certificato non la vede.
- Le cinque previsioni scritte prima di aprire le 4 corruzioni di conferma (mai usate per questa analisi) sono giuste,
  con soglie larghe: confermano la direzione più che la misura.
- Novità: da quello che ho trovato al 2 dicembre 2026 nessuno ha misurato questi fatti per gli early exit sotto shift.
  L'idea di fondo però non è nuova: il disaccordo dice dove cambia la risposta e non se è un guadagno (submission ICLR
  2027 22325, non riletta); il controllo dei disaccordi dannosi con poche label c'è già (Einbinder et al. 2024, in
  i.i.d.); la 22466 mostra un caso misurato in cui il modello completo sbaglia più dell'uscita anticipata.

Definizioni (per ogni input, all'exit usato con soglia λ):
- consistency: 1[predizione dell'exit usato ≠ predizione dell'exit 9] (il rischio di Fast yet Safe, senza label);
- E1 = 1[exit usato sbagliato e exit 9 giusto] (disaccordo dannoso; è il prediction-gt-gap di Fast yet Safe troncato
  a zero e il rischio di Einbinder et al. 2024, serve la label);
- E2 = 1[exit usato giusto e exit 9 sbagliato]; E3 = 1[entrambi sbagliati, classi diverse];
- consistency = E1 + E2 + E3 e accuracy gap G = acc(exit 9) − acc(sistema) = E1 − E2.
Metodi: M1 = soglia calibrata sul pulito e tenuta (come Fast yet Safe); M2 = soglia ricalibrata sul dominio
shiftato; il suffisso dice la loss usata per calibrare (cons; e1, con label: certificato sui disaccordi dannosi; w =
consistency pesata con la max softmax dell'exit 9, senza label; wT = lo stesso con l'exit 9 temperature-scaled sul
val pulito, quindi con label del pulito ma senza label del dominio nuovo). UCB WSR con δ = 0,1, fixed sequence da
λ = 1, stessi 5 split di `results.csv` (3.000 righe di cal, 3.000 di eval). Ricontrollo con `results.csv` su 3 reti
(un revisore) e su 1 rete (io): savings e λ identici, rischio entro 2,7e-8, su 2.265 righe per rete.

## 1. Sotto shift il consistency risk misura sempre meno disaccordi dannosi

### 1.1 Scomposizione alla soglia ricalibrata (M2_cons)

Fonte: `ESPL/summary_eps005.txt` (DECOMPOSITION), `ESPL/intervals_standard.txt`; le probabilità condizionate sono
ricalcolate dai CSV di `RUNS/out/` (media sui domini). Quota E1 = E1 / consistency realizzato (circa 0,042).

| CIFAR-10 | Pulito | Sev 1 | Sev 2 | Sev 3 | Sev 4 | Sev 5 |
|---|---|---|---|---|---|---|
| Quota E1 | 0,623 | 0,538 | 0,498 | 0,451 [0,396, 0,499] | 0,392 | 0,320 [0,253, 0,385] |
| Accuracy exit 9 | 0,896 | 0,796 | 0,728 | 0,662 | 0,587 | 0,482 |
| P(disaccordo \| exit 9 giusto) | 0,031 | 0,029 | 0,030 | 0,030 | 0,029 | 0,029 |
| P(disaccordo \| exit 9 sbagliato) | 0,160 | 0,116 | 0,093 | 0,081 | 0,071 | 0,061 |

| CIFAR-100 | Pulito | Sev 1 | Sev 2 | Sev 3 | Sev 4 | Sev 5 |
|---|---|---|---|---|---|---|
| Quota E1 | 0,310 | 0,261 | 0,229 | 0,202 [0,165, 0,240] | 0,179 | 0,141 [0,109, 0,174] |
| Accuracy exit 9 | 0,645 | 0,512 | 0,431 | 0,370 | 0,310 | 0,236 |
| P(disaccordo \| exit 9 giusto) | 0,021 | 0,022 | 0,023 | 0,024 | 0,026 | 0,028 |
| P(disaccordo \| exit 9 sbagliato) | 0,084 | 0,067 | 0,059 | 0,055 | 0,052 | 0,048 |

(Le ultime due righe sono probabilità condizionate: disaccordo dato exit 9 giusto, e dato exit 9 sbagliato.)

- Se il disaccordo fosse indipendente dalla correttezza dell'exit 9, la quota E1 sarebbe uguale all'accuracy
  dell'exit 9. È più bassa nel 96,1% (CIFAR-10) e nel 97,1% (CIFAR-100) dei 912 domini per dataset (96,8% e 99,2% sui
  252 domini di conferma): i disaccordi stanno di più sugli input che l'exit 9 sbaglia, con un rapporto mediano che
  scende da 5,4 sul pulito a 2,3 a severity 5 su CIFAR-10 e da 4,4 a 1,9 su CIFAR-100. Non è una costante: nei 36
  domini di CIFAR-10 dove la quota E1 arriva all'accuracy dell'exit 9 o la supera ci sono solo gaussian noise (20),
  shot noise (13) e glass blur (3), dei regimi disjoint (16), joint_sd (13) e joint (7), da severity 1 a 5; su
  CIFAR-100 sono 26, a severity 4 e 5 (contrast 10, rumore 12, glass blur 3, fog 1; joint_sd 13, disjoint 5, joint
  5, mixed 3).
- La quota scende con la severity soprattutto per il base rate: la probabilità di disaccordo quando l'exit 9 ha ragione
  resta quasi costante, mentre l'exit 9 sbaglia sempre più spesso. Una retta della quota contro l'errore dell'exit 9
  descrive bene i dati osservati (correlazione −0,86 e −0,88), con pendenze diverse tra regimi (su CIFAR-100 da −0,38
  per joint a −0,57 per joint_sd): è una relazione empirica nell'intervallo osservato, non una legge.
- Alla soglia di M2 l'accuracy gap medio G è tra −0,002 e +0,015 su CIFAR-10 e tra −0,007 e −0,006 su CIFAR-100: su
  CIFAR-100 il sistema early exit è più accurato dell'exit 9 a ogni severity.
- Quello che era già noto nel progetto: il README (revisione del blocco 3) trovava l'exit 9 giusto solo nel 28-31% dei
  disaccordi su CIFAR-100 pulito, il pilot B1 che i savings a parità di accuracy persa non calano sotto shift, e il
  piano v3 elencava la scomposizione dei disaccordi alla λ certificata tra i contributi rimasti. Qui c'è la misura
  sistematica, con la conferma e le conseguenze delle sezioni 1.2-2.

### 1.2 La soglia pulita sotto shift (M1_cons)

Fonte: `ESPL/intervals_standard.txt`, `ESPL/summary_eps005.txt` (RATE), `ESPL/summary_eps002.txt`,
`ESPL/summary_eps01.txt`. Quota dei casi (rete, corruzione, split) sopra ε:

| | consistency > ε | E1 > ε (solo disaccordi dannosi) | G > ε (accuracy gap netto) |
|---|---|---|---|
| CIFAR-10, severity 3 | 0,79 [0,60, 0,93] | 0,16 [0,05, 0,32] | 0,026 [0,000, 0,087] |
| CIFAR-10, severity 5 | 0,90 [0,79, 0,98] | 0,16 [0,06, 0,29] | 0,009 [0,000, 0,043] |
| CIFAR-100, severity 3 | 0,42 [0,23, 0,62] | 0,000 | 0,000 |
| CIFAR-100, severity 5 | 0,55 [0,35, 0,76] | 0,000 | 0,000 |

- La rottura della garanzia sotto shift (H2 del progetto) è soprattutto una rottura della consistency. Sull'accuracy
  netta la soglia pulita resta quasi sempre entro ε. Sui soli disaccordi dannosi supera ε nel 16% dei casi su
  CIFAR-10, sopra il δ nominale e sopra il 9-11% di un certificato valido su E1 (M2_e1, stesse righe), e mai su
  CIFAR-100 con le 15 corruzioni standard.
- Il regime conta: su CIFAR-10 disjoint (exit 9 forte, early exit deboli) E1 supera ε nel 34% dei casi a severity 3 e
  nel 38% a severity 5, e G nel 7,6% e nel 3,6%.
- Accuracy gap medio di M1 su CIFAR-10: 0,014, 0,016, 0,012 [0,006, 0,018], 0,007 e 0,000 [−0,007, 0,008] da severity
  1 a 5; su CIFAR-100 −0,007 a ogni severity.
- Con ε = 0,02 e 0,1: G > ε al più nel 4% dei casi su CIFAR-10 e mai su CIFAR-100.

**Il prezzo della ricalibrazione** (confronto appaiato M1 contro M2 sugli stessi casi):

| | Savings persi ricalibrando | Accuracy guadagnata ricalibrando (media; casi con guadagno) |
|---|---|---|
| CIFAR-10, severity 3 | 0,076 [0,045, 0,111] | +0,7 punti; 77% |
| CIFAR-10, severity 5 | 0,126 [0,084, 0,174] | +0,2 punti; 56% |
| CIFAR-100, severity 3 | 0,011 [−0,002, 0,024] | 0,0 punti |
| CIFAR-100, severity 5 | 0,025 [0,007, 0,047] | −0,1 punti |

- Su CIFAR-10 ricalibrare dimezza E1 (da 0,037 a 0,019 a severity 3) e toglie i casi con E1 > ε, ma il guadagno di
  accuracy medio è piccolo rispetto ai savings che costa. Il guadagno massimo in un singolo caso è 11,8 punti, e tutti
  i 53 casi con un guadagno sopra 5 punti sono del regime disjoint. 10 celle (rete, corruzione, severity) su 540 a
  severity 3-5 hanno G medio sopra 0,05 con la soglia pulita: 9 sono disjoint, 8 di una sola rete
  (cifar10_disjoint_seed2), la peggiore con impulse noise a severity 3 (0,123 contro 0,014 dopo la ricalibrazione).

### 1.3 Quanto costa la consistency rispetto ai soli disaccordi dannosi

Fonte: `ESPL/summary_eps005.txt` (SAVINGS), `ESPL/intervals_standard.txt`.

| Savings | CIFAR-10 pulito / sev 3 / sev 5 | CIFAR-100 pulito / sev 3 / sev 5 |
|---|---|---|
| M2_cons (Fast yet Safe ricalibrato) | 0,526 / 0,311 / 0,219 | 0,231 / 0,123 / 0,091 |
| M2_e1 (stesso UCB su E1, con label) | 0,574 / 0,411 / 0,383 | 0,340 / 0,313 / 0,433 |
| M1_cons (soglia pulita tenuta) | / 0,386 / 0,345 | / 0,134 / 0,116 |

- La differenza M2_e1 − M2_cons vale 0,101 [0,081, 0,123] e 0,164 [0,127, 0,206] su CIFAR-10 a severity 3 e 5, e 0,191
  [0,140, 0,256] e 0,341 [0,227, 0,459] su CIFAR-100; cresce con l'errore dell'exit 9 (correlazione 0,84 su CIFAR-10).
- M2_e1 è un riferimento con label, non un metodo senza label. Su CIFAR-100 i suoi savings salgono sotto shift (0,433 a
  severity 5 contro 0,340 sul pulito) perché è facile non essere peggiori di un exit 9 al 24% di accuracy: anche il
  certificato su E1, essendo relativo all'exit 9, ha un difetto speculare (sezione 2.2).

### 1.4 Conferma sulle 4 corruzioni di conferma

Previsioni: `ESPL/PREVISIONI_conferma.md`, creato alle 18:16:29 del 29 novembre, prima del lancio sui dati di
conferma (18:16:40) e del primo risultato (18:17:02); l'intestazione dice "18:2x" per errore. Risultati:
`ESPL/summary_extra_eps005.txt`, `ESPL/intervals_extra.txt`. Le 4 corruzioni (speckle noise, gaussian blur, spatter,
saturate) non erano mai state usate per questa analisi; erano già servite nella Fase D (conferma dei metodi online) e
in `summarize_networks.py` (accuracy per exit).

| Previsione | Esito |
|---|---|
| P1: M1 consistency > ε in almeno il 50% su CIFAR-10 da severity 3; G > ε al più 5% (CIFAR-10) e 1% (CIFAR-100) | Giusta: 82%, 97%, 99,6%; G da 0 a 2,5% e 0% |
| P2: quota E1 a severity 5 al più 0,40 e 0,20, in calo con la severity | Giusta: 0,358 e 0,145, monotona |
| P3: differenza M2_e1 − M2_cons da severity 3 almeno 0,08 e 0,15 (media sulle severity 3-5) | Giusta: 0,113 e 0,220; per severity il minimo è 0,092 e 0,157, margine stretto su CIFAR-100 |
| P4: il rischio pesato recupera il 10-40% della differenza, E1 > ε al più 2% (media sulle severity 3-5) | Giusta: 27% e 22% (da 16% a 33% con altre aggregazioni), E1 > ε 0% |
| P5: M1 − M2 a severity 5 almeno 0,08 su CIFAR-10 | Giusta: 0,144 |

- Le soglie erano larghe rispetto ai valori dell'esplorazione: la conferma riguarda la direzione più che la misura.
- Risultati sfavorevoli sulla conferma: con la soglia pulita a severity 5, E1 > ε nel 35% [12,5%, 61%] dei casi su
  CIFAR-10 (75% con il regime disjoint, G > ε nel 2,1% sul totale) e nell'1,2% su CIFAR-100.

### 1.5 ImageNet, solo pulito (logit pubblicati con Fast yet Safe)

Fonte: `ESPL/imagenet_spike.csv` (4 modelli, 20 split, 1.000 righe di calibrazione, ε = 0,05, costo proporzionale
all'indice dell'exit).
- Alla soglia certificata sulla consistency la quota E1 è 0,496 (MSDNet), 0,517 (L2W-DEN), 0,587 (DViT) e 0,566
  (DynPerc): già sul pulito circa metà del consistency risk viene da disaccordi non dannosi.
- Certificando E1 con le label i savings salgono di 0,05-0,08 (MSDNet da 0,442 a 0,512, L2W-DEN da 0,488 a 0,569,
  DViT da 0,494 a 0,543, DynPerc da 0,550 a 0,599).
- Non ci sono logit ImageNet-C per questi modelli: con loro lo shift su ImageNet non è misurato.
- Sotto shift c'è solo il modello debole della Fase D (voce D.10: teste lineari su una ResNet50 congelata, gli exit
  1-6 non escono quasi mai), letto con lo split e le soglie di `fase_d/imagenet/imagenet_offline.py`
  (`ESPL/check_imagenet_d10.log`). Alla soglia M2 la quota E1 è 0,574 sul pulito contro un'accuracy dell'exit 9 di
  0,760 (rapporto dei disaccordi 2,34) e 0,492 contro 0,624 su ImageNet-V2 (1,72). Sotto corruzione a severity 3 e su
  ImageNet-R la quota segue invece l'accuracy dell'exit 9: fog 0,542 contro 0,553 (1,05), jpeg 0,554 contro 0,595
  (1,18), R 0,221 contro 0,241 (1,12), defocus blur 0,430 contro 0,386 (0,83) e gaussian noise 0,372 contro 0,313
  (0,77). Qui la quota scende solo per il base rate, e su rumore e blur i disaccordi stanno perfino di più dove l'exit
  9 ha ragione. La concentrazione vista su CIFAR non si generalizza.

### 1.6 Un rimedio esatto, non nuovo: label solo sui disaccordi

Fonte: `ESPL/labels_needed.log` (split 0, ε = 0,05, 24 reti, pulito e severity 3 e 5 delle 15 corruzioni).
- E1 vale zero dove l'exit usato concorda con l'exit 9, qualunque sia la label. Per calcolare esattamente M2_e1
  servono quindi le label delle sole righe di calibrazione in disaccordo con l'exit 9 a qualche λ visitata.
- Su 3.000 righe, in media: CIFAR-10 207 label sul pulito (6,9%), 310 a severity 3 (10,3%), 479 a severity 5 (16,0%;
  massimo 1.323); CIFAR-100 346 (11,5%), 742 (24,7%), 1.262 (42,1%; massimo 2.970).
- È l'idea della 22325 (label sui disaccordi) e il rischio di Einbinder et al. 2024 (che riducono le label anche con
  pseudo label). Su CIFAR-10 costa poco, su CIFAR-100 sotto shift forte no.

## 2. I certificati relativi all'exit 9 distorcono i confronti tra metodi

### 2.1 joint_sd: più savings certificati, meno accuracy a parità di compute

Fonte: `ESPL/frontier.csv` (accuracy del sistema al variare di λ, su tutte le 10.000 righe) e `RUNS/out/` (M2_cons).
Confronti appaiati per seed: joint_sd contro joint e contro mixed, con le stesse 3 reti joint_sd.
- CIFAR-100, severity 0, 3 e 5: savings certificati da +0,019 a +0,066 su 3 seed su 3 a ogni severity, contro
  entrambi; accuracy del sistema a savings 0,1 da −0,007 a −0,047, a savings 0,2 e 0,3 da −0,007 a −0,056, sempre
  negativa.
- CIFAR-10: contro mixed, savings certificati da +0,008 a +0,084 e accuracy a savings 0,2 da −0,005 a −0,043, su 3
  seed su 3 a ogni severity; contro joint i savings certificati cambiano segno tra i seed (positivi in 5 casi su 9),
  l'accuracy è sempre più bassa.
- Esempio, CIFAR-100 a severity 3, accuracy a savings 0,3: joint_sd 0,350, joint 0,369, mixed 0,381, disjoint 0,373.
- La differenza di accuracy a parità di compute segue quella dell'exit 9: la self distillation abbassa il riferimento
  e avvicina gli exit al riferimento, e il certificato lo premia. Il README (blocco 3) legge joint_sd come il regime
  che "keeps the most savings under shift"; il documento del 23 novembre aggiunge che perde circa 2,4 punti sul final
  exit, ma non dice che a parità di compute è peggiore a ogni livello.

### 2.2 BN adaptation: invisibile al certificato di consistency, penalizzata da quello su E1

Fonte: `ESPL/bn_spike.log` e `ESPL/bn_spike.csv`: logit con BN adattata del pilot B2, solo 2 reti per dataset (seed 0,
joint e joint_sd), split 0, 15 corruzioni.

| | Savings cons: BN / originale | Accuracy del sistema: BN / originale | Savings e1: BN / originale |
|---|---|---|---|
| CIFAR-10, sev 3 | 0,338 / 0,342 | 0,717 / 0,638 | 0,458 / 0,463 |
| CIFAR-10, sev 5 | 0,264 / 0,246 | 0,630 / 0,464 | 0,394 / 0,450 |
| CIFAR-100, sev 3 | 0,152 / 0,150 | 0,433 / 0,352 | 0,300 / 0,393 |
| CIFAR-100, sev 5 | 0,112 / 0,117 | 0,348 / 0,221 | 0,284 / 0,533 |

- Su queste 2 reti per dataset la BN adaptation porta da 7,9 a 16,6 punti di accuracy a parità di savings certificati
  sulla consistency, e il certificato non la distingue. Con il certificato su E1 i savings scendono, fino quasi a
  dimezzarsi su CIFAR-100 a severity 5, perché un exit 9 migliore rende più facile perdere accuracy rispetto a lui.
  Che la BN adaptation riduca gli effetti delle corruzioni sui multi exit lo riportano già Mehra et al. 2022.
- Avevo ipotizzato che il certificato su E1 premiasse la BN adaptation: falso.
- Con B2 (M8b copia gli errori del riferimento su CIFAR-100) il quadro è coerente: ogni certificato relativo all'exit
  9 dipende dalla qualità dell'exit 9, in direzioni opposte per consistency ed E1. Per confrontare training regime e
  adattamenti serve la frontiera accuracy contro compute.

## 3. Cosa non funziona

- **Rischio pesato senza label (w) e con la temperatura del pulito (wT).** Pesare ogni disaccordo con la confidence
  dell'exit 9 recupera, della differenza M2_e1 − M2_cons, il 38%, 31% e 20% (w) e il 64%, 53% e 34% (wT) su CIFAR-10 a
  severity 1, 3 e 5, e il 37%, 25% e 14% (w) e il 54%, 38% e 21% (wT) su CIFAR-100. Sotto shift l'exit 9 resta sicuro
  di sé (0,83 di confidence con 0,48 di accuracy su CIFAR-10 a severity 5). Il rischio pesato è conservativo solo se
  l'ultimo exit non è sottoconfidente: su ImageNet DViT (0,756 contro 0,828) e DynPerc (0,632 contro 0,798) lo è, e con
  DynPerc E1 supera ε nel 20% degli split a ε = 0,05 (massimo 0,066) e nel 45% a ε = 0,1 (massimo 0,118): una
  violazione vera. Non è un metodo da proporre.
- **Agreement on the line dentro una rete** (`ESPL/aotl.log`). I 9 exit come ensemble gratuito per stimare senza label
  l'accuracy sotto shift: l'errore medio sull'exit 9 va da 0,046 a 0,237 su CIFAR-10 (ATC da 0,029 a 0,155), anche se
  la linea degli agreement regge (correlazione in probit mediana 0,98). Chiusa.
- **Il certificato su E1 come rimedio**: richiede label (sezione 1.6) e ha il difetto della sezione 2.2.

## 4. Novità: cosa c'è già

Ricerche del 29 novembre e del 2 dicembre 2026:
- API di arXiv: early exit con conformal, risk control o guarantee (ordinati per data); early exit con distribution
  shift, domain shift, corruptions o covariate shift; multi-exit con shift, corruption o robust; cascade, deferral o
  routing con label-free e guarantee o risk control; disagreement con "both wrong"; agreement-on-the-line con layer,
  exit o intermediate; semi-supervised risk control.
- Sei ricerche web: early exit con risk control, distribution shift e consistency troppo conservativa; Fast yet Safe
  sotto distribution shift nel 2026; risk control senza label per cascate con disaccordo pesato dalla confidence del
  modello forte; disaccordo con il classificatore finale, entrambi sbagliati, overthinking sotto corruzioni;
  test-time adaptation di early exit con risk control e BN adaptation; il titolo "Support Before Sign".
- Testi letti: arXiv 2606.30852, 2602.03043 (SAFE-KD), 2508.21495 (Kubaty et al.), 2412.11174 v2 (Einbinder et al.).
- Non riuscito: OpenAlex ha risposto 429; OpenReview chiede una verifica del browser, quindi la 22325 non è stata
  riletta (descrizione dalle note del progetto, basate sull'abstract).

| Lavoro | Cosa fa | Sovrapposizione |
|---|---|---|
| Submission ICLR 2027 22325 ("Support Before Sign", cascate di LLM) | Il disaccordo identifica dove cambia la risposta ma non il segno del guadagno; label sui disaccordi | Concettuale: la stessa idea di fondo |
| Einbinder, Ringel e Romano 2024 (arXiv 2412.11174) | Risk control semi-supervisionato; su un early exit di un LLM (recensioni IMDb) controlla la frazione di input giusti a testo intero e sbagliati all'uscita anticipata, cioè E1, con poche label e pseudo label, in i.i.d.; lo shift è lavoro futuro | Diretta per il rimedio con label (1.6) |
| Submission ICLR 2027 22466 | Audit del disaccordo dopo il deployment; la qualità del riferimento va valutata a parte; con pixelation il modello completo è meno accurato dell'uscita anticipata (errore da 0,477 a 0,496) | Un caso misurato del fenomeno, senza misura sistematica |
| arXiv 2606.30852 (giugno 2026) | Certifica E1 con label per LLM di ragionamento; su un task diverso la garanzia si rompe in 18 coppie su 44 | Usa E1 con label, nessun confronto con la consistency |
| Ringel et al., ICML 2024 | Learn then Test sull'accuracy gap nella early classification di serie temporali, con label, i.i.d. | Il rischio con label, senza shift |
| Mehra et al. 2022 (arXiv 2212.01562) | Sotto corruzioni crescono overthinking, underthinking e inconsistenza tra exit; BN adaptation e AugMix riducono gli effetti | Fenomeno vicino, nessun risk control |
| Kubaty et al. (arXiv 2508.21495, ICML 2026) | Calibrazione degli early exit e failure prediction; appendice con shift DomainNet | Nessun risk control né consistency |
| SAFE-KD (arXiv 2602.03043) | CRC sul selective misclassification risk (con label), mCE su CIFAR-10-C | Nessuna analisi consistency contro accuracy |
| Fast yet Safe (Jazbec et al. 2024) | Definisce consistency e performance gap; lo shift è lavoro futuro | Base |

Non trovato al 2 dicembre 2026: (1) la misura che, sotto shift, la garanzia di consistency di Fast yet Safe si rompe
mentre l'accuracy gap netto resta quasi sempre nel budget; (2) la scomposizione sistematica della consistency alla
soglia certificata contro la severity, con il confronto con il base rate; (3) il ribaltamento della classifica dei
training regime tra savings certificati e frontiera accuracy contro compute.

## 5. Limiti

- Sotto shift una sola architettura buona (ResNet-20) e solo corruzioni sintetiche; su ImageNet sotto shift solo il
  modello debole della Fase D, dove la concentrazione dei disaccordi non regge (sezione 1.5).
- CIFAR-10.1 (shift naturale) non è stato rifatto dopo la perdita del Mac: servono di nuovo i dati.
- E1 e G usano le label per valutare; M2_e1 è un riferimento con label, non un metodo deployabile.
- 3 seed; gli split condividono immagini; la BN solo su 2 reti per dataset e uno split.
- Le affermazioni sull'accuracy sono relative all'exit 9: sotto shift l'accuracy assoluta crolla comunque.

## 6. Cosa risponde alla domanda concordata

Il professore ha scritto che il progetto deve rispondere alla domanda concordata e che un risultato negativo ben
supportato è valido, per esempio un confronto equo che mostra che una modifica proposta non migliora nelle condizioni
concordate. La domanda concordata: come cambiano i savings computazionali sotto shift con il risk control di Fast yet
Safe sulla consistency, considerando una fase di adattamento.

- **Quanto calano** (già nel progetto): a severity 3 resta il 59% dei savings puliti su CIFAR-10 e il 53% su CIFAR-100.
- **Perché calano** (nuovo): il certificato di consistency spende il budget soprattutto su disaccordi in cui sbaglia
  anche l'exit 9 o ha ragione l'early exit; la quota dannosa scende con l'errore dell'exit 9 (sezione 1.1).
- **Confronti equi a parità di compute**, con le label solo per valutare:
  1. Ricalibrare la soglia (M2) contro tenere quella pulita (M1): su CIFAR-10 costa da 0,076 a 0,126 di savings per da
     0,2 a 0,7 punti di accuracy in media; su CIFAR-100 nessun guadagno di accuracy (sezione 1.2).
  2. La fase di adattamento delle teste: a parità di compute con M2, +0,75 e +0,15 punti su CIFAR-10 e −0,14 e −0,21 su
     CIFAR-100 a severity 3 e 5 (mappe sui logit, 24 reti, voce B2.03 del quaderno); M8b +0,8 e 0,0 su CIFAR-10, −0,2 e
     −0,3 su CIFAR-100 (4 reti, voce B2.01). Il suo guadagno in savings certificati su CIFAR-100 è in buona parte
     accordo con gli errori dell'exit 9 (voce B2.01). È il risultato negativo dell'esempio del professore.
  3. La self distillation nel training (joint_sd): più savings certificati, meno accuracy a parità di compute (sezione
     2.1).
  4. L'unica modifica che migliora a parità di compute è la BN adaptation (da 8 a 17 punti su 2 reti per dataset), e il
     certificato concordato non la vede (sezione 2.2).

## 7. File

In `ESPL/`: `spike_rw.py` (scomposizione e calibrazioni), `summarize_rw.py`, `summarize_extra.py`, `intervals_rw.py`,
`spike_bn.py`, `spike_frontier.py`, `spike_imagenet.py`, `spike_aotl.py`, `spike_labels.py`; i riepiloghi `.txt`,
`.csv` e `.log`; `PREVISIONI_conferma.md`; la versione 1 di questo documento, bocciata dai revisori
(`RISULTATI_esplorazione_v1_bocciata.md`, da non citare). Gli script sono stati eseguiti dallo scratchpad della sessione;
`summarize_rw.py` rieseguito da qui ridà `summary_eps005.txt` identico. Nota: in git i file `.log` di questa cartella
sono esclusi dal `.gitignore` esistente.
