# DataLab A3 — Robustesse adversariale sur CIFAR-10 (groupe 6)

Matéo Deschildre, Léon Hogenmuller, Damien Roy. Rapport : [report.pdf](report.pdf) (source dans [report/](report/)) ;
présentation : [slides.pdf](slides.pdf) (source dans [slides/](slides/)).

**Question étudiée.** Le score de la plateforme additionne deux précisions robustes sous APGD-CE :
S = acc∞ (ε∞ = 0,03) + acc₂ (ε₂ = 0,5). L'entraînement adversarial classique n'attaque qu'en L∞, et attaquer chaque
image dans les deux normes double presque le coût. **Avec une seule attaque par image, faut-il choisir *quelles* images
attaquer en L2, ou seulement *combien* ?** Notre idée de départ était un critère du premier ordre ρ qui prédit, image par
image, la norme la plus dangereuse ; nous le comparons à un tirage au hasard du même nombre d'images, dans TRADES.

**Réponse courte** (validation B, 3 seeds sauf mention, IC à 95 % dans la section 3) :

1. **Ce qui compte, c'est d'avoir un terme L2.** Tirer au hasard 25 à 50 % des images en L2 apporte +4,2 à +5,0 points
   sur TRADES-`linf`, proche des +5,7 de `both` (les deux attaques sur chaque image), au coût d'une seule attaque.
2. **Au-delà, chaque choix restant déplace le score d'environ 1 point au plus en moyenne** : la part entre 25 et 50 %,
   une attaque tirée au lieu de deux, le classement des images par ρ (qui reste sur la frontière tracée par le hasard ;
   sur le test à p = 25 %, un avantage de plus de 1,5 point est exclu).
3. **Choisir les images par leur pire norme (`max`, un oracle) apporte +1,0 point à part égale** (8 seeds, IC au-dessus
   de 0), mais envoie trop peu d'images en L2 (7 %) et perd 2,0 points face à `both` sur le test.
4. **Les gains tiennent sur le test et sous AutoAttack complet.**

L'explication est surtout théorique : en espérance, chaque variante à une attaque est TRADES avec deux termes KL
pondérés, et pour les critères testés, avoir un terme L2 compte bien plus que la façon de le pondérer ou le choix des
images qui le reçoivent.

**Checkpoint soumis** (`models/default_model.pth`, 44,8 Mo) : `trades_b9_both_s1`, PreActResNet-18 entraîné par TRADES
`both` (β = 9, une attaque L∞ et une attaque L2 par image). Validation B : **propre 83,2 / L∞ 51,8 / L2 68,1 / score
119,9**. Test officiel, évalué une seule fois à la fin : **propre 81,7 / L∞ 50,4 / L2 67,0 / score 117,35**, et **113,1
sous AutoAttack complet**. **Score officiel de la plateforme : 117,41** (propre 81,67 / L∞ 50,43 / L2 66,98), contre
108,0 pour notre premier checkpoint (PGD-AT, `relu_k5`).

## 1. Démarche

1. **Idée de départ : le critère de norme duale ρ.** Pour une image, soit g = ∇ₓ CE(f(x), y). Au premier ordre, la
   meilleure attaque L∞ de rayon ε∞ fait monter la perte de ε∞‖g‖₁, et la meilleure attaque L2 de rayon ε₂ de ε₂‖g‖₂.
   L2 est donc prédite plus dangereuse quand ρ = ‖g‖₁/‖g‖₂ < ε₂/ε∞ ≈ 15,9 (avec 1 ≤ ρ ≤ √d ≈ 55,4). ρ est petit quand le
   gradient est concentré sur peu de pixels, et coûte une passe avant-arrière de plus ([src/multinorm.py](src/multinorm.py)).
2. **Le seuil se ramène à un entraînement L∞** ([src/analyse_rho.py](src/analyse_rho.py), 5 000 images, 15 checkpoints
   PGD-AT). L∞ est la pire norme (PGD-10, CE) pour 98 à plus de 99,9 % des images, et seulement 0,04 à 1,6 % passent sous
   le seuil. Sur TRADES-`linf`, avec la KL comme vérité terrain, 15 % des images sont pires en L2 mais 3,4 % seulement
   passent sous le seuil, et ρ les classe moins bien qu'avec la CE (AUC 0,71 contre 0,92). Une règle « pire norme par
   image », pensée pour l'union des menaces (Tramèr et Boneh, 2019), entraîne donc surtout en L∞, alors que le score
   **additionne** les précisions : la robustesse L2 d'une image compte même quand L∞ est sa pire norme. ρ n'a été gardé
   que pour **classer** les images.
3. **TRADES multi-normes ([src/trades.py](src/trades.py)).** TRADES (Zhang et al., 2019) minimise
   CE(f(x), y) + β·KL(f(x) ‖ f(x′)), où x′ maximise la KL dans une boule. Nous ne changeons que la boule. Toutes les
   attaques d'un batch tournent en un seul PGD (pas et projection propres à chaque image).

   | variante | attaque(s) par image | coût / `linf` |
   |---|---|---|
   | `linf` / `l2` | une seule norme pour tout le batch | 1× |
   | `both` (β∞ ; β₂) | les deux attaques, perte CE + β∞·KL∞ + β₂·KL₂, par défaut (β/2 ; β/2) | 1,69× |
   | `rand` (p) | L2 pour round(p·n) images tirées au hasard, retirées à chaque batch, L∞ pour les autres | 0,99× |
   | `rand_batch` (p) | toute la norme du batch tirée au hasard (comme SAT) | 0,99× |
   | `rho` (p) | L2 pour la part p d'images de ρ le plus bas : `rand` (p) est son contrôle | 1,10× |
   | `max` | les deux attaques, on garde par image celle de plus grande KL (le « max » de Tramèr et Boneh) : une seule KL par image, la 2ᵉ attaque ne sert qu'à choisir ; contrôle `rand` 7 % (la part qu'il envoie en L2) | ≈ 1,7× |
   | `rand` (p) `--l2-box 8` | attaque L2 interne plafonnée à ‖δ‖∞ ≤ 8/255 (test du mécanisme, section 3.6) | 0,99× |
   | `rho_thr` | le seuil théorique sur ρ | implémentée, non lancée |

4. **Toutes ces variantes pondèrent deux termes KL.** Dans `rand` (p), chaque image est attaquée en L2 avec probabilité p,
   donc E[L_rand(p)] = CE + β·[(1 − p)·KL∞ + p·KL₂] : en espérance, `rand` (p) est `both` avec les poids
   ((1 − p)β ; pβ), estimé avec une attaque au lieu de deux, et `rand` 50 % a exactement l'objectif de `both`. Balayer p
   revient à balayer le poids du terme L2 ; `both` − `rand` 50 % mesure le coût d'un gradient plus bruité, pas un autre
   objectif ; un critère par image (ρ, `max`) est une pondération qui dépend des données. Quand p varie, `rand` (p) trace
   une courbe dans le plan (acc∞, acc₂), que nous appelons la **frontière** : un critère n'aide que s'il passe au-dessus.

## 2. Protocole

- **Modèle** : PreActResNet-18 (largeur 64), normalisation CIFAR dans le modèle (ε mesuré dans l'espace des pixels
  [0, 1]), sortie en log-probabilités ([model.py](model.py)). Pas de données externes, pas de pré-entraînement.
- **Entraînement** : 60 epochs, SGD Nesterov (moment 0,9, weight decay 5e-4), learning rate 0,1 divisé par 10 à 50 % et
  75 % de l'entraînement, batch 128, crop aléatoire et flip, bf16 sur une A100 (Juliet). Attaque interne : PGD à K = 5 pas
  (10 chez Zhang et al., pour le coût) de taille 2,5ε/K, ε∞ = 8/255, ε₂ = 0,5. TRADES part de x + 0,001·𝒩(0, I) en mode
  eval, PGD-AT d'un point uniforme de la boule en mode train, avec le même K donc le même coût.
- **Trois usages disjoints des données** ([src/data.py](src/data.py)) : les images 0 à 4 999 du train officiel servent
  de validation, les 45 000 autres à l'entraînement.
  - **Jeu A** (0-999) : PGD-10 dans les deux normes après chaque epoch ; l'epoch de meilleure somme devient `best/`
    (early stopping contre le robust overfitting, Rice et al., 2020).
  - **Jeu B** (1 000-4 999) : APGD-CE réglé comme la plateforme (100 itérations, 1 restart) sur `best/`
    ([src/evaluate.py](src/evaluate.py) `--offset 1000 --n 4000`). **Toutes les comparaisons et tous les choix (β, p,
    checkpoint soumis) sont faits sur B**, qui est donc optimiste pour les configurations retenues.
  - **Test officiel** : évalué une seule fois, après toutes les décisions. La plateforme a vu deux de nos checkpoints
    (`relu_k5`, puis le checkpoint final) ; aucune décision n'a utilisé ses scores.
- **Comparaisons** : 3 seeds par configuration (8 pour `max` et `rand` 7 %), moyenne ± écart-type (n − 1). Un seul
  réglage change entre deux configurations comparées. Écarts appariés par seed avec IC de Student à 95 % (t = 4,30 pour
  3 seeds, 2,36 pour 8), calculés sur les valeurs non arrondies. Pas de correction pour comparaisons multiples : un IC
  limite isolé est lu comme un indice. Le ± ne couvre que le bruit d'entraînement ; le tirage des 4 000 images ajoute
  environ ± 0,75 point à chaque précision, qui s'annule en grande partie dans les écarts appariés.
- **Contrôles contre les attaques faibles et le masquage de gradient** (écrits dans chaque JSON d'évaluation) : sur les
  94 évaluations de B, PGD-20 ≥ APGD dans les deux normes, précision ≤ 5 % sous PGD-50 à ε∞ = 0,3, ‖δ‖ ≤ ε et pixels
  dans [0, 1] ; sur 52 d'entre elles ([results/checks/](results/checks/)), aussi FGSM ≥ PGD-20 et précision ≤ 0,5 % à
  ε₂ = 5. Un bug bf16 qui bloquait tout gradient vers les convolutions dans nos premiers runs TRADES (précision propre
  bloquée vers 44 %) a été corrigé (2d4ec33, test de non-régression [tests/test_trades_amp.py](tests/test_trades_amp.py))
  et tous les runs refaits.
- **Coût** : secondes par epoch d'entraînement sur la même A100, moyenne des epochs 2 et 3, dans un seul job
  ([scripts/batches/bench_cost.txt](scripts/batches/bench_cost.txt), job 148839) : `linf` 18,0 s, `rand` 25 % 17,9 s,
  `rho` 25 % 19,8 s, `both` 30,5 s. Les runs de l'étape 2 ont été entraînés avec une première version qui attaquait les
  deux sous-batchs l'un après l'autre (25 à 27 s par epoch pour `rho`/`rand`) ; l'attaque fusionnée (2fd8adc) fait le
  même calcul image par image ([tests/test_trades_mixed.py](tests/test_trades_mixed.py)), seules les durées changent.

## 3. Résultats

Validation B (APGD-CE, en %), moyenne ± écart-type sur les seeds 0 à 2, sauf mention. Données brutes :
[results/step1_beta.csv](results/step1_beta.csv), [step2_norms.csv](results/step2_norms.csv),
[step3_100epochs.csv](results/step3_100epochs.csv), [step4_beta4p5.csv](results/step4_beta4p5.csv),
[step5_grid.csv](results/step5_grid.csv), [step8.csv](results/step8.csv), [step9.csv](results/step9.csv),
[results/final/](results/final/) (test et AutoAttack).

### 3.1 Tableau principal (β = 9, 60 epochs ; tableau 1 du rapport)

p : part attaquée en L2 (`max` : part moyenne). Δ : écart de score apparié avec TRADES-`linf`, moyenne [IC 95 %].
\* non chronométré, même calcul qu'une ligne chronométrée ; † d'après les logs d'entraînement.

| configuration | p | coût | propre | L∞ | L2 | score | Δ vs `linf` |
|---|---|---|---|---|---|---|---|
| PGD-AT (L∞) | 0 | 1,0† | 82,1 ± 1,2 | 51,6 ± 0,3 | 61,0 ± 0,1 | 112,6 ± 0,4 | −1,1 [−3,1 ; +1,0] |
| TRADES `linf` | 0 | 1 | 80,9 ± 0,2 | **53,5** ± 0,6 | 60,2 ± 0,2 | 113,7 ± 0,7 | — |
| `linf`, β = 4,5 | 0 | 1 | 83,8 ± 0,5 | 52,3 ± 0,2 | 60,9 ± 0,1 | 113,2 ± 0,2 | −0,5 [−2,8 ; +1,8] |
| `rand` | 7 % | 0,99\* | 81,0 ± 0,3 | 53,3 ± 0,3 | 62,3 ± 0,3 | 115,6 ± 0,6 | +1,9 [−1,2 ; +5,0] |
| `max` | 7,4 % | 1,7\* | 80,5 ± 0,2 | 53,4 ± 0,2 | 63,4 ± 0,2 | 116,8 ± 0,3 | +3,1 [+1,7 ; +4,4] |
| `rand` | 25 % | 0,99 | 81,9 ± 0,1 | 52,7 ± 0,3 | 65,2 ± 0,4 | 117,9 ± 0,6 | +4,2 [+1,4 ; +7,0] |
| `rand`, L2 plafonnée à 8/255 | 25 % | 0,99\* | 81,4 ± 0,5 | 52,8 ± 0,4 | 63,5 ± 0,1 | 116,3 ± 0,3 | +2,6 [+0,3 ; +4,9] |
| `rand` par batch (comme SAT) | 25 % | 0,99\* | 81,5 ± 0,4 | 52,6 ± 0,4 | 65,5 ± 0,8 | 118,0 ± 1,1 | +4,3 [+3,4 ; +5,2] |
| `both` (0,75 ; 0,25)·β | 2 att. | 1,69\* | 81,9 ± 0,3 | 52,8 ± 0,2 | 65,5 ± 0,3 | 118,3 ± 0,4 | +4,6 [+3,5 ; +5,6] |
| `rho` | 25 % | 1,10 | 81,8 ± 0,1 | 52,3 ± 0,3 | 66,2 ± 0,3 | 118,5 ± 0,1 | +4,8 [+3,1 ; +6,5] |
| `rand` | 35 % | 0,99\* | 82,1 ± 0,3 | 52,3 ± 0,3 | 66,4 ± 0,6 | 118,7 ± 0,3 | +5,0 [+3,5 ; +6,4] |
| `rand` | 50 % | 0,99\* | 82,5 ± 0,3 | 51,3 ± 0,2 | 67,3 ± 0,4 | 118,6 ± 0,4 | +4,9 [+2,2 ; +7,7] |
| `rho` | 50 % | 1,10\* | 82,8 ± 0,3 | 50,3 ± 0,5 | 68,5 ± 0,5 | 118,8 ± 1,0 | +5,1 [+2,7 ; +7,5] |
| `rand` | 75 % | 0,99\* | 84,2 ± 0,5 | 48,6 ± 0,1 | 68,8 ± 0,3 | 117,4 ± 0,4 | +3,7 [+2,4 ; +5,0] |
| **`both`** (soumis : seed 1) | 2 att. | 1,69 | 83,4 ± 0,3 | 51,4 ± 0,4 | 68,0 ± 0,3 | **119,4** ± 0,7 | +5,7 [+3,6 ; +7,7] |
| `l2` | 100 % | 1 | **85,3** ± 0,7 | 40,7 ± 0,4 | **69,3** ± 0,8 | 110,0 ± 0,5 | −3,7 [−4,5 ; −2,9] |

Figure : [report/figures/share_p.pdf](report/figures/share_p.pdf) (score en fonction de p, et plan des deux précisions avec la frontière de `rand` (p)).

### 3.2 Le poids du terme L2 fixe le score

- **`both` gagne +5,7 sur `linf`, par L2** (+7,7 en L2, −2,1 en L∞, +2,5 en propre). Contre `linf` à β = 4,5, son
  propre poids L∞, il gagne encore +6,1 [4,4 ; 7,9] : c'est le terme L2 qui apporte le gain, pas la moitié de poids L∞.
- **Courbe de `rand` (p)** : 113,7 / 115,6 / 117,9 / 118,7 / 118,6 / 117,4 / 110,0 pour p = 0 / 7 / 25 / 35 / 50 / 75 /
  100 %. Rendements vite décroissants : plateau entre 35 et 50 % (compatible avec une métrique qui pèse les deux normes
  également, sans que rien n'oblige les meilleurs poids de perte à s'y aligner), puis baisse à 75 %, où le poids L∞
  0,25β coûte 2,7 points de L∞ pour 1,5 de L2. La précision propre monte tout le long.
- **Tirer une attaque au lieu de deux coûte peu.** À poids attendus égaux, `both` − `rand` 50 % = +0,7 sur B (+0,4 sur
  le test) et `both` (0,75 ; 0,25)β − `rand` 25 % = +0,4 [−1,8 ; 2,6]. Les deux sont dans le bruit et positifs : un
  petit coût, de l'ordre de 0,5 point, n'est pas exclu.
- **Tirer la norme par batch** (comme SAT, Madaan et al., 2021) plutôt que par image : +0,1, sans différence détectable,
  mais l'IC est large ([−3,5 ; 3,7]) et les seeds plus dispersées.
- **Grille des poids de `both`** (étape 5, règle fixée avant : meilleure moyenne sur B, écart < 0,5 → la plus proche de
  (4,5 ; 4,5)). Écarts appariés avec la référence (4,5 ; 4,5) = 119,4 :

  | (β∞ ; β₂) | propre | L∞ | L2 | score | − (4,5 ; 4,5) |
  |---|---|---|---|---|---|
  | (3 ; 3) | 84,7 | 50,0 | 68,2 | 118,2 ± 0,5 | −1,16 [−1,83 ; −0,49] |
  | (6 ; 6) | 82,4 | 52,0 | 67,4 | 119,4 ± 1,0 | +0,04 [−1,85 ; +1,92] |
  | (6 ; 3) | 81,9 | 52,5 | 65,8 | 118,3 ± 0,9 | −1,05 [−1,65 ; −0,45] |
  | (3 ; 6) | 84,0 | 49,7 | 68,6 | 118,3 ± 1,2 | −1,02 [−4,15 ; +2,11] |

  La règle garde (4,5 ; 4,5) : le checkpoint soumis ne change pas et le test n'a pas été rouvert.

### 3.3 ρ reste sur la frontière ; l'oracle `max` la quitte d'un point

- **ρ déplace de la robustesse de L∞ vers L2** dans les 6 comparaisons appariées sur B et les 3 sur le test, **sans effet
  net détectable sur le score** : `rho` − `rand` = +0,6 à 25 % ([−0,7 ; 1,8]) et +0,2 à 50 % ([−2,9 ; 3,3], qui n'exclut
  pas 2 à 3 points) sur B, et 0,0 sur le test à 25 % ([−1,5 ; 1,4]). `rho` 25 % est sur la frontière, `rho` 50 % 0,6 point
  de L2 au-dessus, dans la dispersion des seeds.
- **ρ sur des modèles TRADES** ([src/analyse_rho_trades.py](src/analyse_rho_trades.py),
  [results/rho_trades.csv](results/rho_trades.csv)) : avec la KL comme vérité terrain, l'AUC tombe à 0,71 (TRADES `linf`,
  0,92 avec la CE) et 0,77 (PGD-AT, 0,96). Sur les modèles qui voient déjà des exemples L2 (`rho` 25 %, `both`), il ne
  reste presque plus d'images pires en L2 (2 à 3 % avec la KL) et le ρ médian monte de 23 à 31-33. ρ utilise le gradient
  de la CE, qui dépend du label, alors que l'attaque L2 de TRADES suit le vecteur propre dominant de la matrice de Fisher
  (lecture du second ordre, section 2 du rapport) : cela peut expliquer qu'il classe moins bien sous la KL.
- **`max` contre `rand` 7 %, 8 seeds** (seeds 3 à 7 ajoutées après les seeds 0 à 2 selon une règle fixée avant, toutes
  rapportées) : 116,5 contre 115,6, soit **+0,98 [+0,55 ; +1,42]**, positif pour chaque seed, entièrement par L2. Un choix
  oracle des images aide donc, d'environ un point. Mais `max` envoie trop peu d'images en L2 : il perd 2,6 points face à
  `both` sur B ([−3,8 ; −1,4]) et 2,0 sur le test ([−3,4 ; −0,6]), et `rand` 25 %, avec une seule attaque, le bat sur
  le test (+1,3 [0,8 ; 1,7] ; non significatif sur B). Pour une somme de précisions, le pire cas n'est pas la bonne cible,
  et la 2ᵉ attaque est mieux employée dans `both`.

### 3.4 TRADES L∞ : balayage de β (étape 1)

| config | propre | L∞ | L2 | score | s/epoch |
|---|---|---|---|---|---|
| PGD-AT | 82,0 ± 1,2 | 51,6 ± 0,3 | 61,0 ± 0,1 | 112,6 ± 0,4 | 17,6 |
| TRADES β = 1 | 88,2 ± 0,2 | 46,3 ± 0,2 | 61,2 ± 0,3 | 107,5 ± 0,4 | 17,3 |
| TRADES β = 3 | 85,7 ± 0,3 | 50,6 ± 0,5 | 61,2 ± 0,6 | 111,8 ± 1,0 | 17,3 |
| TRADES β = 4,5 (contrôle, lancé après) | 83,8 ± 0,5 | 52,3 ± 0,2 | 60,9 ± 0,1 | 113,2 ± 0,2 | — |
| TRADES β = 6 | 81,9 ± 0,8 | 52,1 ± 0,4 | 60,2 ± 0,6 | 112,3 ± 1,0 | 17,3 |
| **TRADES β = 9** | 80,9 ± 0,2 | **53,5** ± 0,6 | 60,2 ± 0,2 | **113,7** ± 0,7 | 17,3 |
| TRADES β = 12 | 79,4 ± 0,5 | 53,4 ± 0,3 | 59,4 ± 0,5 | 112,8 ± 0,8 | 17,3 |

Un entraînement L∞ plus fort n'achète pas de robustesse L2 : de β = 1 à 12, la précision propre passe de 88,2 à 79,4 et
la précision L∞ de 46,3 à 53,5, tandis que la précision L2 reste entre 59,4 et 61,2. Le score culmine à β = 9 ; β = 4,5
à 9 sont dans le bruit entre seeds. Sur la validation de sélection A (PGD-10), β = 6 et β = 9 sont à égalité (117,1
contre 116,9) : les chiffres de β = 9 sont donc légèrement optimistes.

![Score APGD en fonction de β](results/figures/beta_score.png)

### 3.5 Coût et durée d'entraînement (étape 3)

Mélanger au hasard est le chemin le moins cher vers le gain : `rand` coûte 0,99× `linf`, `rho` 1,10× (la passe en plus
pour ρ), `both` 1,69×. Nous avons gardé 25 % pour la suite comme la plus petite part qui capte l'essentiel du gain, un
choix fait après avoir vu 50 % (limite assumée).

100 epochs au lieu de 60 (baisses du learning rate aux epochs 50 et 75, seul changement) :

| config | propre | L∞ | L2 | score à 100 epochs | score à 60 epochs | écart apparié (seeds 0 / 1 / 2) | perte de validation après le pic |
|---|---|---|---|---|---|---|---|
| `linf` | 82,2 ± 0,4 | **53,6** ± 0,2 | 60,5 ± 0,8 | 114,1 ± 1,0 | 113,7 ± 0,7 | +0,4 (+1,3 / 0,0 / 0,0) | −2,7 |
| `rand` 25 % | 82,5 ± 0,4 | 52,9 ± 0,8 | 66,0 ± 0,2 | 118,8 ± 0,9 | 117,9 ± 0,6 | +0,9 (+1,7 / +1,7 / −0,7) | −1,2 |
| `both` | **84,0** ± 0,1 | 50,9 ± 0,6 | **68,1** ± 0,2 | **119,0** ± 0,8 | 119,4 ± 0,7 | −0,3 (+0,8 / −0,3 / −1,5) | −3,6 |

Aucune configuration TRADES ne gagne de façon mesurable à 100 epochs, et `both` à 60 epochs ne se distingue pas de
`rand` 25 % à 100 (même coût total). Sur A, le score culmine entre les epochs 76 et 98, puis retombe : indice faible
(1 000 images) de robust overfitting. PGD-AT (une seule seed) gagne +3,1 à 100 epochs et finit 0,4 point au-dessus de
TRADES-`linf` (seed 0), non exploré.

Figure : [report/figures/cost_epochs.pdf](report/figures/cost_epochs.pdf) (L∞ en fonction de β, score en fonction du coût, 60 contre 100 epochs).

### 3.6 Mécanisme : les grands déplacements de pixels expliquent une partie du gain, pas tout

Les perturbations L2 déplacent certains pixels bien au-delà de 8/255 (‖δ‖∞ médian ≈ 0,13 pour APGD-L2 sur `linf`), ce
qu'un entraînement L∞ ne voit jamais. Deux tests retirent ces déplacements
([src/analyse_mechanism.py](src/analyse_mechanism.py), [results/mechanism.csv](results/mechanism.csv),
[results/mechanism_boxes.csv](results/mechanism_boxes.csv), [results/step9.csv](results/step9.csv)) :

- **À l'évaluation** : ajouter ‖δ‖∞ ≤ 8/255 à l'attaque L2 (PGD-50 ; APGD n'a pas cette option) ramène l'avance de `rand`
  25 % sur `linf` en précision L2 de +4,8 à +2,3 points (48 % conservés) ; les plafonds 16, 32 et 64/255 la rendent
  progressivement (+3,7 [2,5 ; 4,9], +4,6, +4,8).
- **À l'entraînement** (étape 9a) : le même plafond sur l'attaque L2 interne de `rand` 25 % laisse la KL atteinte presque
  inchangée (0,0335 contre 0,0338) mais coûte 1,6 point ([0,9 ; 2,3]) : 62 % du gain sur `linf` restent (+2,6 contre
  +4,2).

Les deux tests s'accordent : la moitié à deux tiers du gain survit sans qu'aucun pixel bouge au-delà de 8/255, dans la
boule L∞ où `linf` a été entraîné. Selon la règle fixée avant le test d'entraînement (tranché sous 50 % ou au-dessus de
80 % conservés), le mécanisme **n'est pas tranché**. Enfin, les images que `rand` 25 % « répare » sont à peine plus
concentrées que les autres (AUC 0,52 à 0,58) : un critère fondé sur la concentration, comme ρ, avait peu à cibler.

### 3.7 Test officiel (évalué une seule fois) et AutoAttack

Toutes les décisions (β = 9, p = 25 %, configuration et checkpoint soumis) ont été prises sur B avant d'ouvrir le test.
APGD-CE réglé comme la plateforme, 10 000 images, 3 seeds ([scripts/final_eval.sh](scripts/final_eval.sh) modes `test`
et `test_extra`, jobs 148932 et 152580) :

| configuration (60 epochs) | propre | L∞ | L2 | score | Δ vs `linf` [IC 95 %] |
|---|---|---|---|---|---|
| PGD-AT | 81,0 ± 1,0 | 50,9 ± 0,0 | 60,2 ± 0,3 | 111,2 ± 0,3 | −0,5 [−1,0 ; −0,1] |
| TRADES `linf` | 80,0 ± 0,5 | 52,4 ± 0,2 | 59,3 ± 0,2 | 111,7 ± 0,3 | — |
| `max` | 79,2 ± 0,1 | 52,3 ± 0,3 | 62,8 ± 0,3 | 115,1 ± 0,2 | +3,4 [+2,3 ; +4,5] |
| `rand` 25 % | 80,4 ± 0,1 | 51,7 ± 0,1 | 64,7 ± 0,2 | 116,3 ± 0,3 | +4,7 [+3,3 ; +6,1] |
| `rho` 25 % | 80,4 ± 0,1 | 50,9 ± 0,1 | 65,4 ± 0,2 | 116,3 ± 0,3 | +4,6 [+3,8 ; +5,5] |
| `rand` 50 % | 81,3 ± 0,3 | 50,2 ± 0,4 | 66,6 ± 0,2 | 116,7 ± 0,3 | +5,1 [+4,0 ; +6,1] |
| `both` | 81,8 ± 0,4 | 50,4 ± 0,4 | 66,8 ± 0,2 | **117,1 ± 0,5** | +5,4 [+3,6 ; +7,3] |

- **Les conclusions de B tiennent sur le test.** Chaque configuration perd 1,4 à 2,3 points entre B et le test, et les
  gains appariés sur `linf` gardent leur signe. Autres écarts appariés : `rho` 25 % − `rand` 25 % = 0,0 [−1,5 ; 1,4],
  `rand` 50 % − `both` = −0,4 [−1,3 ; 0,5], `max` − `both` = −2,0 [−3,4 ; −0,6], `rand` 25 % − `max` = +1,3 [0,8 ; 1,7].
- **Checkpoint soumis** (`both`, seed 1, la meilleure des trois sur B) : 119,9 sur B, 117,35 sur le test, cohérent avec
  cette sélection. La plateforme lui donne **117,41** (même propre et même L2, L∞ à 0,1 point près : APGD part d'un point
  aléatoire). L'écart B → test mêle la sélection et le changement d'images (le checkpoint `relu_k5`, jamais sélectionné
  sur B : 110,3 sur B, 108,0 sur la plateforme), qu'on ne peut donc pas séparer.
- **AutoAttack complet** (standard : APGD-CE, APGD-T, FAB-T, Square), sur le checkpoint soumis :

  | | APGD-CE L∞ | AutoAttack L∞ | APGD-CE L2 | AutoAttack L2 | score APGD-CE | score AutoAttack |
  |---|---|---|---|---|---|---|
  | validation B | 51,8 | 49,1 | 68,1 | 66,5 | 119,9 | 115,6 |
  | test | 50,4 | 47,8 | 67,0 | 65,4 | 117,3 | 113,1 |

  Toute la baisse (4,2 points sur le test) vient d'APGD-T, la version ciblée d'APGD. FAB-T et Square, une attaque boîte
  noire qui n'utilise pas le gradient, trouvent au plus une erreur de plus : aucun signe de masquage de gradient. Les
  budgets sont respectés (‖δ‖∞ = 0,0300, ‖δ‖₂ = 0,5000). Détail par attaque dans `results/final/submitted_*_aa_*.log`.
- **AutoAttack ne réduit pas les gains** (3 seeds, 1 000 premières images du test, 24 runs,
  `results/final/test1k_*`) : il retire 5,7 points à `linf` contre 4,4 à 5,0 à `rand` 25 %, `rand` 50 % et `both`, encore
  sans erreur de plus de FAB-T ni de Square. Sur ces mêmes images, les gains sur `linf` valent +4,9 / +5,1 / +6,2 sous
  APGD-CE et **+5,8 / +6,4 / +6,9 sous AutoAttack** (tous les IC au-dessus de 0). Sur `max` (seed 1, test complet),
  AutoAttack retire 4,8 points, toujours par APGD-T.

### 3.8 Étape 0 : réglage du protocole (seed 0, avant TRADES)

| run | propre | L∞ | L2 | score |
|---|---|---|---|---|
| `relu_k5` : PGD-AT, 15 epochs, schedule cyclique | 77,5 | 50,9 | 59,5 | 110,3 |
| `pgd_pw100` : PGD-AT, 100 epochs | 82,3 | 53,3 | 62,0 | 115,3 |
| `pgd_pw60_s0` : PGD-AT, 60 epochs | 83,3 | 51,3 | 60,9 | 112,2 |
| `pgd_pw60_ema_s0` : idem, avec EMA 0,999 | 74,5 | 50,5 | 57,7 | 108,1 |

### 3.9 Hypothèses et verdicts

| | hypothèse | verdict |
|---|---|---|
| P1 | 60 epochs suffisent par rapport à 100 (écart ≤ 2 points) | **Oui pour TRADES** (3 seeds) : −0,3 à +0,9 point selon la configuration. Pour PGD-AT, +3,1 sur la seed 0 (112,2 contre 115,3), une seule seed. |
| P2 | L'EMA des poids améliore le score | **Non concluant** : 108,1 et −9 points de précision propre, ce qui suggère un défaut d'implémentation (statistiques BN de l'EMA copiées du modèle courant). Non corrigé. |
| T1 | Plus β est grand, plus la précision propre baisse et plus la précision L∞ monte | **Oui** : propre 88,2 → 79,4, L∞ 46,3 → 53,5, plateau à partir de β = 9. |
| T2 | Le terme CE de TRADES suffit à couvrir L2 | **Non** : L2 reste entre 59 et 61 % quel que soit β. |
| T3 | TRADES(β\*) fait mieux que PGD-AT à coût égal | **Légèrement** : +1,1 sur B (IC [−1,0 ; 3,1]), +0,5 sur le test (IC [0,1 ; 1,0]), gagné en L∞. |
| T5 | Attaquer aussi en L2 (`both`) améliore le score | **Oui, résultat principal** : +5,7 sur `linf` (B), +5,4 (test), par L2 ; +6,1 contre `linf` à β = 4,5. |
| T6 | Choisir les images L2 par ρ fait mieux que le hasard, à p égal | **Non détectable** : ρ déplace L∞ vers L2 mais reste sur la frontière ; sur le test à 25 %, un avantage > 1,5 point est exclu ; à 50 %, non concluant. |
| T6′ | Un choix oracle des images (`max`) fait mieux que le hasard à part égale | **Oui, d'environ 1 point** : +0,98 [+0,55 ; +1,42] sur 8 seeds, mais `max` perd 2,0 face à `both` sur le test (trop peu d'images en L2). |
| T7 | `rho` et `rand` coûtent environ autant que `linf` | **Oui, après correction** : 0,99× et 1,10× contre 1,69× pour `both`. `rand` 50 % obtient +4,9 des +5,7 de `both` pour 59 % de son coût. |
| T8 | Le score en fonction de p a un maximum intérieur | **Oui** : plateau entre 35 et 50 % (118,7 / 118,6), 113,7 à p = 0 et 110,0 à p = 100 %. |
| M | Le gain de L2 vient des grands déplacements de pixels hors de la boule L∞ | **En partie** : 48 % (évaluation) à 62 % (entraînement) du gain survivent sans ces déplacements ; non tranché selon la règle fixée avant. |
| — | Biais de sélection (« malédiction du gagnant ») | **Non séparable** du changement d'images (voir 3.7). |

## 4. Ce qui a échoué, limites et suite

- **Échecs** : le seuil sur ρ ; le classement par ρ, indiscernable du hasard à p = 25 % ; la pire norme par image comme
  règle d'entraînement (`max`) ; 100 epochs pour TRADES ; l'EMA (non corrigée).
- **Sélection** : β, p et le checkpoint soumis ont été choisis sur B, qui produit tous les chiffres de validation ; seul
  le test (3.7) est exempt de ce biais. β a été réglé sur `linf` ; la grille des deux poids de `both`, avec une règle
  fixée avant, a gardé (4,5 ; 4,5).
- **Portée** : une architecture ; K = 5 pas internes, non vérifié avec une attaque interne plus forte ; β = 9 pour `rand`
  et `rho` ; 3 seeds (8 pour `max` et `rand` 7 %), donc ± 1 point relève du bruit. Un critère bon marché (ρ) et un oracle
  (`max`) testés ; SAT, E-AT et MSD n'ont pas été réimplémentés. Toutes les comparaisons à 60 epochs.
- **Modèle de menace** : l'entraînement utilise ε∞ = 8/255, un peu au-dessus du 0,03 de l'évaluation ; les comparaisons
  utilisent APGD-CE, l'attaque de la plateforme, qu'AutoAttack abaisse de 4,4 à 5,7 points.
- **Pistes ouvertes** : un critère de vulnérabilité absolue (ε₂‖g‖₂) et un critère cohérent avec la KL (construit sur le
  vecteur propre dominant de la matrice de Fisher). Les fichiers des étapes 6 (seeds 3-4 de `both` et `max`, `max` à
  β = 6) et 7 (grille élargie des poids de `both`, [scripts/make_grid.py](scripts/make_grid.py),
  [scripts/collect_grid.py](scripts/collect_grid.py)) sont prêts mais n'ont pas été lancés.

## 5. Reproduire

```bash
# un run (ici le checkpoint soumis) ; sortie dans runs/<name>/{log.csv,best,last,epochs}
python src/train.py --name trades_b9_both_s1 --method trades --variant both --beta 9 \
  --steps 5 --epochs 60 --schedule piecewise --lr-max 0.1 --seed 1
# mesure sur les images qui n'ont pas servi à choisir best/ (jeu B)
python src/evaluate.py --ckpt-dir runs/trades_b9_both_s1/best --split val --offset 1000 --n 4000
# sur Juliet : un fichier de runs par job (étapes 1-5 : un par seed ; 8c et 9 : un run par job)
mkdir -p logs && sbatch --account="$DATALAB_ACCOUNT" --time=04:00:00 scripts/batch_slurm.sh scripts/batches/step2_seed0.txt
# compilation des étapes 5, 8 et 9 (depuis la racine, là où se trouve runs/ ; A3_RUNS=<copie> sinon)
python3 scripts/collect_step5.py && python3 scripts/collect_step8.py && python3 scripts/collect_step9.py
# test officiel (une seule fois, après toutes les décisions) et AutoAttack du checkpoint soumis
sbatch --account="$DATALAB_ACCOUNT" --time=02:00:00 scripts/final_eval.sh test
sbatch --account="$DATALAB_ACCOUNT" --time=01:00:00 scripts/final_eval.sh test_extra   # rand 50 % et max
sbatch --account="$DATALAB_ACCOUNT" --time=08:00:00 scripts/final_eval.sh aa
# contrôles de la relecture (aucune décision n'en dépend)
sbatch --account="$DATALAB_ACCOUNT" --time=02:30:00 scripts/review_checks.sh aa trades_b9_s1
sbatch --account="$DATALAB_ACCOUNT" --time=01:00:00 scripts/review_checks.sh rho
sbatch --account="$DATALAB_ACCOUNT" --time=01:30:00 scripts/review_checks.sh mech_boxes
sbatch --account="$DATALAB_ACCOUNT" --time=01:30:00 scripts/review_checks.sh checks
for c in trades_b9 trades_b9_rand25 trades_b9_rand50 trades_b9_both; do
  sbatch --account="$DATALAB_ACCOUNT" --time=01:30:00 scripts/review_checks.sh aa1k $c; done
# rapport (figures et chiffres relus dans results/)
(cd report && python make_figures.py && latexmk -pdf report.tex && cp report.pdf ../report.pdf)
(cd slides && python make_figures.py && latexmk -pdf slides.tex && cp slides.pdf ../slides.pdf)
```

| fichier | rôle |
|---|---|
| [model.py](model.py) | `Net` (PreActResNet-18), le seul fichier lu par le correcteur |
| [src/train.py](src/train.py) | entraînement : standard, PGD-AT ou TRADES (`--variant`, `--beta`, `--p`, `--l2-box`) |
| [src/trades.py](src/trades.py) | attaques KL (une seule passe PGD à norme choisie par image), critère ρ, variantes multi-normes |
| [src/attacks.py](src/attacks.py), [src/evaluate.py](src/evaluate.py) | PGD, FGSM, et évaluation APGD-CE / AutoAttack alignée sur la plateforme |
| [src/multinorm.py](src/multinorm.py), [src/analyse_rho.py](src/analyse_rho.py), [src/analyse_rho_trades.py](src/analyse_rho_trades.py) | critère de norme duale et son analyse sur PGD-AT (CE) et TRADES (KL) |
| [src/analyse_mechanism.py](src/analyse_mechanism.py) | mécanisme du gain L2 (attaque L2 plafonnée en ‖δ‖∞) |
| [scripts/batch_slurm.sh](scripts/batch_slurm.sh), [scripts/batches/](scripts/batches/) | enchaînement des runs sous Slurm, et fichiers de runs réellement lancés (règles fixées avant les résultats dans les en-têtes) |
| [scripts/collect_step5.py](scripts/collect_step5.py), [collect_step8.py](scripts/collect_step8.py), [collect_step9.py](scripts/collect_step9.py) | compilation des étapes 5, 8 et 9 dans `results/` et application des règles |
| [scripts/final_eval.sh](scripts/final_eval.sh), [scripts/review_checks.sh](scripts/review_checks.sh) | test officiel, AutoAttack, contrôles de la relecture |
| [results/](results/), [results/figures/](results/figures/) | résultats agrégés ; [results/final/](results/final/) : test et AutoAttack ; [results/checks/](results/checks/) : FGSM et budgets extrêmes |
| [report/](report/), [slides/](slides/) | rapport et présentation (rendus : [report.pdf](report.pdf) et [slides.pdf](slides.pdf) à la racine) ; les `make_figures.py` relisent les chiffres dans `results/` |

---

# Annexe : consignes du starter (non modifiées)

CIFAR-10 starter for the IASD DataLab course. The starter retains the original
small convolutional network and checkpoint interface. The objective is to study
and improve robustness through well-controlled experiments.

## Submission contract

Keep `model.py` at the repository root and expose a `torch.nn.Module` subclass
called `Net`, constructible with no arguments. Keep this method signature:

```python
def load_for_testing(self, project_dir='./'):
    ...
```

The evaluator constructs `Net()`, moves it to the evaluation device, then calls
`load_for_testing(project_dir=...)`. All checkpoint paths must be relative to
that directory. The default checkpoint is `models/default_model.pth`; commit the
selected checkpoint, not the dataset. A custom training checkpoint is not selected
automatically by the evaluator.

`forward` receives floating-point images with shape `(N, 3, 32, 32)` and pixel
values in `[0, 1]`, produced by `ToTensor()` without external normalisation.
Return finite class scores with shape `(N, 10)`. The baseline returns
log-probabilities. Keep the input differentiable so gradient-based attacks can be
computed; apply any required normalisation inside your model. Do not rely on
absolute paths, network access or the caller's current working directory.

## Local environment and baseline

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_data.py --data-dir ./data
python model.py --device cpu --data-dir ./data
# Force a new training run (this replaces the selected checkpoint):
python model.py --force-train --num-epochs 10 --data-dir ./data
python test_project.py . --data-dir ./data --num-samples 5
```

`--download` is also accepted by `model.py` and `test_project.py` when downloads
are appropriate. Compute jobs should use data downloaded in advance. The baseline
uses the first 1,024 examples of the **training split** for local validation;
the platform uses the separate CIFAR-10 test split. Do not tune on test labels.
Local and platform values need not match.

The local test measures natural accuracy only; it does **not** demonstrate
adversarial robustness. Randomised models can use `--num-samples` to average
correct predictions over repeated forward calls. This is not a majority vote.

Test from another directory using absolute paths:

```bash
project_dir="$PWD"
cd /tmp
"$project_dir/.venv/bin/python" "$project_dir/test_project.py" "$project_dir" \
  --data-dir "$project_dir/data" --device cpu
```

The local natural-accuracy calculation now accumulates every batch, including a
short final batch. Older versions returned only the final batch's accuracy.
`net.eval()` is used for evaluation. Old displayed scores should not be treated
as a numerical reference for this corrected calculation.

## MesoNET / Juliet

Your account profile must be complete and the teacher must have added you to the
IASD project. Use your assigned project account; no teacher account is embedded
in these scripts. Juliet was checked on 11 November 2026: Python 3.9.25 and the
`mesonet` partition are available. No module command was present in that session.

A separate requirements file reproduces the already tested teaching-demo stack:
Torch 2.0.1+cu117, torchvision 0.15.2+cu117, NumPy 1.26.4. These pins are **only**
for that Python 3.9 / CUDA 11.7 environment. Generic `requirements.txt` remains
unpinned for other supported Python environments; do not use the Juliet pins on
Python 3.13. Use an appropriate official PyTorch build if the cluster changes.

```bash
# On Juliet, after copying/cloning your project:
bash scripts/setup_env.sh
export DATALAB_DATA="$PWD/data"  # or a persistent data directory you can access
.venv/bin/python scripts/download_data.py --data-dir "$DATALAB_DATA"
export DATALAB_ACCOUNT=YOUR_ASSIGNED_PROJECT_ACCOUNT
bash scripts/submit.sh --num-epochs 10 --batch-size 64
squeue -u "$USER"
tail -f logs/datalab-a3-JOBID.out
```

The example requests one GPU, four CPU cores, 8 GiB RAM and 30 minutes. Adjust the
request to your measured workload and allocation; it is not a runtime guarantee.
The wrapper creates `logs/` **before** submitting. `DATALAB_VENV` and
`DATALAB_PYTHON` may select a different environment/interpreter. For a generic
installation: `bash scripts/setup_env.sh requirements.txt`.

Optional rsync workflow, from your local project:

```bash
export DATALAB_REMOTE=juliet:/home/YOUR_ID/datalab-a3
bash scripts/push.sh
# Later, retrieve logs without checkpoints or datasets:
bash scripts/pull.sh
```

Push excludes data, logs, environments and checkpoints. The initial checkpoint is
therefore not copied by push; the training job creates it. Retrieve the selected
checkpoint explicitly before committing it for evaluation. No `--delete` is used.

## Experiments and submission checks

Study one or two ideas thoroughly. Keep seeds, configuration, validation split,
training cost and checkpoint selection explicit. Compare attack budgets and
computation fairly, perform ablations, interpret trends and report limitations.
A weak attack is not proof of robustness. Randomised defences need attacks that
account for the randomness (EOT).

Before submission, test a fresh clone, verify `load_for_testing` loads the intended
checkpoint, and run `python -m unittest discover -s tests -v`. The controlled tests
need only CPU and do not download CIFAR-10 or train a network.

Course deadlines and oral/report requirements are announced on the course site.
This README does not invent an A3 Classroom link or change the presentation format.

## Starter provenance

Adapted from the original private Master-IASD A3 starter:
`Master-IASD/data-science-lab-autumn-2025-assignment3-2025-prds_assignment3_base_repos`
at commit `a4d66cc763897ad462e8fb6cbba27514e3012411`. The original repository and its history are preserved.
This clean starter contains the original lightweight baseline checkpoint and the
2026 MesoNET and validation updates, without copying the former LFS history.
