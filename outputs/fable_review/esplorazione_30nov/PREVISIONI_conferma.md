# Previsioni scritte prima di aprire i dati di conferma (29 novembre 2026, ore 18:2x)

Dati di conferma: le 4 corruzioni extra di CIFAR-10-C e CIFAR-100-C (speckle_noise, gaussian_blur, spatter,
saturate), severity 1-5, 24 reti, 5 split, eps = 0,05, delta = 0,1. Mai usate finora per questa analisi.
Stesso codice (spike_rw.py con la lista di corruzioni cambiata), nessun parametro toccato.

Esplorazione (15 corruzioni standard) da cui vengono le previsioni: summary_eps005.txt.

P1. Soglia pulita fissa (M1_cons). Su CIFAR-10 il consistency risk supera eps in almeno il 50% dei casi a severity
    3 e oltre. L'accuracy gap G supera eps in al più il 5% dei casi a ogni severity su CIFAR-10 e in al più l'1% su
    CIFAR-100.
P2. Alla soglia ricalibrata (M2_cons) la quota del consistency risk dovuta ai disaccordi dannosi (E1/cons) a
    severity 5 è al più 0,40 su CIFAR-10 e al più 0,20 su CIFAR-100, e scende con la severity.
P3. La tassa (savings di M2_e1 meno M2_cons) a severity 3 e oltre è almeno 0,08 su CIFAR-10 e almeno 0,15 su
    CIFAR-100.
P4. Il rischio pesato senza label (M2_w) recupera tra il 10% e il 40% della tassa, con E1 sopra eps in al più
    il 2% dei casi.
P5. A severity 5 la soglia pulita (M1_cons) ha almeno 0,08 di savings in più della ricalibrata (M2_cons) su CIFAR-10.

Avvertenza: saturate è una corruzione lieve (come brightness), quindi la media sulle 4 può essere meno severa
delle 15 standard; le previsioni sono sulle medie delle 4 insieme.
