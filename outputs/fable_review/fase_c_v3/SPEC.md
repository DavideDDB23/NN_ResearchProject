# Fase C v3: correzioni del simulatore online e rilancio (dal 4 dicembre 2026)

Approvato da Davide il 4 dicembre 2026 ("modifica direttamente sullo stesso branch"), dopo l'audit esterno e il
controllo incrociato. Le cartelle dei risultati vecchi (main, main_v2, variants_v2, guard_*) restano intatte.

## Correzioni
1. **Pool disgiunti.** Le 10.000 immagini di test si dividono una volta (seed 0) in calibrazione (4.000), adattamento
   (3.000) e valutazione (3.000). M1, M2, M8 e M8c usano la calibrazione (M8 e M8c: mappe su cal[:3000], λ con la
   UCB su cal[3000:]). Lo stream pesca dal pool di adattamento fino a t_switch e dal pool di valutazione da t_switch in
   poi, con gli stessi indici per tutti i metodi (numeri casuali comuni). t_switch = inizio del primo segmento che
   parte da 20.000 in poi, altrimenti 25.000 (salto: 25.000; ritorno al pulito: 25.000; corruzioni miste: 20.000).
2. **Holdout del restart per ID immagine.** Ogni immagine del pool di adattamento è assegnata in modo fisso al
   training delle mappe (3/4) o all'holdout del restart (1/4), invece di ogni quarta riga in ordine di arrivo.
3. **Niente clip superiore su λ** (lam_max = inf), come in src/eesavings/controller.py e nella dimostrazione di
   docs/controller_bound.md.
4. **Salti di λ registrati** anche per swap (M8c) e guard_fire (M7wg), e sommati nel bound di c_read.py.
5. **Controllo nel log**: quota di run in cui il fit della fase finisce prima di t_switch. I metodi che adattano dopo
   t_switch (M7c, M7cw, M6, forse M5) restano esposti al riuso delle immagini: vanno segnalati nei risultati.

## Rilancio (cartelle nuove in outputs/fable_review/fase_c_v3/)
- main: 24 reti, 15 corruzioni, severity 3 e 5, 10 ripetizioni; M1, M2, M4, M7, M7w, M8, M8c.
- variants: 8 reti del seed 0, severity 3; M4, M7, M7f, M7c, M5, M6, M7t.
- guard: calibrazione della soglia del rilevatore sul pulito, poi salto, ritorno e corruzioni miste con M4, M7w, M7wg.
- confirm: le 4 corruzioni extra, 24 reti, salto con M1, M2, M4, M7w, M8c.
Poi: M7wg con trigger del rilevatore TV invece dell'oracolo, e la baseline statica cost-aware a costo zero.

## Test
tests/test_fase_c_sim.py: ID disgiunti tra calibrazione, adattamento, valutazione e tra training e holdout; lo stream
cambia pool a t_switch; il controller senza clip rispetta il bound sul controesempio che con il clip lo violava.

## Due controlli in più (scritto il 4 dicembre 2026 alle 15:00, dopo la lettura di main, confirm, variants e guard, prima di ogni run dei due controlli)

### 1. M7wgd: la fase parte dal rilevatore, non dal trigger oracolo
- **Perché.** M7, M7w e M7wg fanno partire la fase di adattamento all'input esatto dello shift (trigger oracolo): un
  sistema vero non lo conosce. M7t (trigger sulla media di λ) lo sostituiva male: scatta nel 53% e 23% delle
  ripetizioni e recupera 0,008 e 0,000.
- **Metodo.** Come M7wg (fit pesato, guardia dopo il fit, una sola fase), ma la fase parte quando la distanza in
  variazione totale tra la media mobile delle probabilità dell'exit 1 (testa sorgente, finestra 1.000, la stessa
  della guardia) e la loro media sulle 4.000 righe pulite di calibrazione supera κ_start. Nessuna label, nessun audit
  in più per decidere.
- **Scelta di κ_start, solo sul pulito.** La stessa regola della guardia (guard_calibrate.py): stream puliti di
  40.000 input, le 4 reti del seed 0, 10 ripetizioni; falso allarme se la distanza supera κ in un qualsiasi input;
  il κ più piccolo della griglia con falsi allarmi in al più l'1% delle run. Script trigger_calibrate.py.
- **Run.** Salto: 24 reti, 15 corruzioni, severity 3 e 5, 10 ripetizioni, M4 e M7wgd (M7w e M7wg dalle cartelle main
  e guard, stesse estrazioni; M4 rifatto come controllo di riproducibilità). Ritorno e corruzioni miste: reti del
  seed 0, severity 3, 6 ripetizioni, M4 e M7wgd, da confrontare con guard_return e guard_mixed.
- **Previsioni.**
  1. κ_start tra 0,04 e 0,10 su CIFAR-10 e tra 0,08 e 0,15 su CIFAR-100.
  2. Sul salto il rilevatore fa partire la fase nell'80% dei casi o più a severity 3 e nel 90% o più a severity 5,
     con ritardo mediano sotto i 1.000 input. I casi mancati sono soprattutto brightness, contrast basso e le
     corruzioni digitali lievi.
  3. Ultimi 10.000 input: M7wgd − M4 almeno il 70% di M7w − M4 in ogni cella dataset × severity.
  4. Su tutto il tratto dopo lo shift (post_all) M7wgd non perde più di 0,002 rispetto a M7w: dove non scatta
     risparmia la fase, e lì il guadagno era piccolo.
  5. Prima dello shift (10.000 input puliti) la fase parte in al più l'1% delle ripetizioni.
  6. Ritorno e corruzioni miste: come M7wg (la guardia scatta dopo il cambio), con savings su tutto lo stream entro
     0,005 da M7wg.

### 2. La regola di uscita consapevole del costo, statica e a costo zero, nel simulatore online
- **Perché.** Nel pilota B3 lo score `hist_clean_cost` (una regressione logistica per exit sulle statistiche degli exit
  già calcolati, allenata sulle 5.000 righe pulite di val della rete, con la regola di uscita proporzionale al costo
  residuo) guadagnava +0,008/+0,010 su CIFAR-10 e +0,014/+0,012 su CIFAR-100 rispetto a M2 a severity 3/5, senza
  alcun costo di adattamento. Va confrontato online con l'adattamento, che a parità di stream paga la fase.
- **Metodo.** Lo stesso codice di B3 (b3_scores.py: feature_sets, fit_models, predict_scores, cost_aware). M1h: λ fissa
  con la UCB sulle righe pulite di calibrazione con questo score, senza audit. M2h: λ di ogni segmento sulle sue righe
  di calibrazione (oracolo), senza audit. M4h: il controller sullo score, che parte dalla λ di M1h.
- **Run.** Salto, 24 reti, 15 corruzioni, severity 3 e 5, 10 ripetizioni, nella stessa cartella di M7wgd.
- **Previsioni.**
  7. Ultimi 10.000 input, M4h − M4: tra 0,000 e +0,015 su CIFAR-10 e tra +0,008 e +0,018 su CIFAR-100, con rischio
     di M4h a ε ± 0,003 come M4.
  8. Prima dello shift (pulito) M4h − M4 tra −0,010 e +0,010.
  9. Su tutto il tratto dopo lo shift (post_all) M4h batte M7w su CIFAR-100 e pareggia (±0,005) su CIFAR-10.

### Esito dei due controlli (letto il 4 dicembre 2026 alle 15:45)

Run dalle 14:27 alle 15:26 (`run_extra.sh`, log `run_extra.log`), lettura con `extra_read.py` in
`read_extra_checks.txt`. κ_start scelto sul pulito: 0,08 su CIFAR-10 e 0,10 su CIFAR-100 (`trigger_calibrate.log`).
M4 rifatto nelle cartelle nuove coincide con main e guard_* (differenza massima 0,0). Savings netti, media sui casi,
intervalli a due vie su reti e corruzioni; CIFAR-10 e CIFAR-100, severity 3 e 5 in quest'ordine.

- **Il rilevatore al posto del trigger oracolo non costa quasi nulla.** La fase parte nel 98,3%, 99,5%, 100% e 100%
  delle ripetizioni, mai prima dello shift, con ritardo mediano 387, 269, 312 e 215 input (entro 1.000 input
  nell'86-97%). Tardi o mai soprattutto brightness e jpeg, poi pixelate, elastic e snow. Il fit avviene dopo il
  cambio di pool solo nel 3,3% delle ripetizioni di CIFAR-10 a severity 3. M7wgd − M7w negli ultimi 10.000 input:
  −0,005 [−0,017, +0,000], −0,000, +0,000, −0,000; sui 30.000 input dopo lo shift tra −0,0002 e +0,0001. Con ritorno
  al pulito e corruzioni miste M7wgd fa come M7wg (savings sull'intero stream entro 0,0014).
- **Lo score statico consapevole del costo guadagna ovunque sul controller, a costo zero.** M4h − M4: sul pulito
  +0,006 [0,004, 0,010] e +0,020 [0,015, 0,026]; negli ultimi 10.000 input +0,009 [0,001, 0,018], +0,009 [−0,001,
  +0,021], +0,015 [0,011, 0,018], +0,014 [0,011, 0,017]; sui 30.000 input dopo lo shift +0,008, +0,009, +0,016,
  +0,016, a pari rischio (differenze entro 0,003). M2h − M2 (offline): +0,007, +0,008, +0,012, +0,011, come in B3.
- **Contro l'adattamento.** Negli ultimi 10.000 input M7w resta davanti su CIFAR-10 (M4h − M7w −0,025 e −0,036),
  pari su CIFAR-100 (+0,003 [−0,003, +0,009] e −0,008 [−0,021, +0,002]). Sui 30.000 input dopo lo shift M4h − M7w:
  +0,007 [−0,003, +0,017], −0,009 [−0,028, +0,006], +0,014 [0,007, 0,019], +0,004 [−0,008, +0,013]. Per corruzione
  M4h vince su brightness, jpeg e snow (da +0,02 a +0,04) e perde su contrast (−0,073 e −0,032), impulse noise e fog.
- **Garanzia.** Rischio medio sui 40.000 input sotto il bound in tutte le ripetizioni per M4, M4h e M7wgd; M4h su
  CIFAR-100 ha media 0,0503 e massimo 0,090 (M4 0,0494 e 0,077).
- **Previsioni.** 1 giusta. 2 giusta sulle quote e sui ritardi, sbagliata in parte sui casi mancati (contrast viene
  rilevato; mancano invece jpeg, pixelate ed elastic). 3, 4, 5, 6 e 7 giuste. 8 giusta su CIFAR-10 (+0,006),
  sbagliata su CIFAR-100 (+0,020 contro al più +0,010). 9 giusta su CIFAR-100 a severity 3 (+0,014), non
  significativa a severity 5 (+0,004), sbagliata su CIFAR-10: +0,007 e −0,009 invece di un pareggio entro ±0,005, con
  intervalli che comprendono lo zero.
