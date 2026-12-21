# Script oral — présentation finale A3 (groupe 6)

**Question : avec une seule attaque par image, est-ce que ça compte de choisir *quelles* images reçoivent l'attaque
L2, ou seulement *combien* ?**

**Durée visée : 3 min 30** (limite stricte : 4 min). Les slides sont en anglais, l'oral en français. Le texte compte
environ 480 mots, soit environ 3 min 10 de parole à 150 mots par minute, plus 20 à 25 s de changements de slide et de
respirations. Pas d'animation : un clic = une slide. Les durées incluent les transitions.

| Slide | Durée | Cumul |
|---|---|---|
| Titre | 0:07 | 0:07 |
| 1. Two kinds of attack, one training budget | 0:45 | 0:52 |
| 2. What we compared | 0:55 | 1:47 |
| 3. How many matters; which barely | 0:50 | 2:37 |
| 4. Choose how many images, not which | 0:50 | **3:27** (au plus 3:45) |

Si vous arrivez à la slide 3 après 1:55, sautez les phrases entre crochets […] : elles font gagner environ 10 s.

Règle d'or : parler **simplement**. Les formules des slides 2 et 4 se lisent avec des mots (« un poids », « en
moyenne ») ; ne pas les lire symbole par symbole. Les chiffres techniques sont réservés aux questions (en bas).

---

## Titre — 0:07 (cumul 0:07)

> Bonjour, nous sommes Matéo, Léon et Damien. Notre question : peut-on rendre un réseau robuste à deux types
> d'attaques, pour le prix d'une seule ?

## Slide 1 — Two kinds of attack, one training budget — 0:45 (cumul 0:52)

*Montrer les deux grilles à gauche.*

> Une attaque, c'est une toute petite modification de l'image qui trompe le réseau. Il y en a deux sortes : en
> L-infini, chaque pixel bouge un peu ; en L2, quelques pixels bougent beaucoup. Le score additionne la précision
> sous les deux.
>
> Pour résister, le réseau s'entraîne sur des images attaquées. Attaquer chaque image des deux façons coûte 1,7 fois
> le temps. Moins cher : une seule attaque par image, L-infini ou L2.
>
> L'idée naturelle : donner à chaque image l'attaque qui lui fait le plus mal. D'où la question : faut-il choisir
> *quelles* images reçoivent l'attaque L2, ou seulement *combien* ? Nous pensions que le choix compterait.

## Slide 2 — What we compared — 0:55 (cumul 1:47)

*Pointer l'encadré, puis suivre les lignes de haut en bas.*

> On part de TRADES, un entraînement robuste classique. Pour chaque image, la perte a un terme par attaque, et un
> poids, m, qui dit combien compte le terme L2. Toutes nos méthodes ne diffèrent que par ce poids.
>
> TRADES de base n'attaque qu'en L-infini : m vaut zéro. Au hasard, on tire une part p des images, qui passent en
> L2. La pire attaque essaie les deux et garde la plus nuisible : c'est le choix idéal, mais il coûte deux attaques.
> Enfin, les deux attaques sur chaque image : m vaut un demi partout.
>
> Chaque méthode est entraînée trois fois. On compare sur des images de validation, et le test n'est utilisé qu'une
> fois, à la fin.

## Slide 3 — How many matters; which barely — 0:50 (cumul 2:37)

*Montrer d'abord les axes, puis la courbe noire, puis le triangle violet.*

> En abscisse, la part d'images attaquées en L2 ; en ordonnée, le score.
>
> Premier constat : *combien* compte. Passer de 0 à 25-50 % d'images en L2 rapporte environ 5 points, sans coût en
> plus. [Au-delà, le score redescend.]
>
> Deuxième constat : le choix idéal, le triangle violet, gagne environ un point à nombre d'images égal. Mais il
> n'envoie que 7 % des images en L2, donc il reste sous les deux attaques.
>
> Le test final, sur 10 000 images nouvelles, donne le même classement : 111,7 pour L-infini seul, 116,7 pour la
> moitié au hasard, 117,1 pour les deux attaques.

## Slide 4 — Choose how many images, not which — 0:50 (cumul 3:27)

> Pourquoi ? Si on tire les images au hasard, en moyenne, c'est exactement la perte des deux attaques avec un poids p
> sur L2. À 50 %, c'est la même perte que les deux attaques, mais avec une seule attaque par image. Choisir
> *combien*, c'est donc choisir le poids de L2.
>
> Et la pire attaque ? Pour la plupart des images, L-infini fait plus mal : elle ne donne à L2 qu'un poids de 7 %.
> Or le score compte la précision L2 de *chaque* image.
>
> Limites : un seul réseau, un seul jeu de données, et trois entraînements par méthode : un écart de moins d'un
> point, c'est du bruit.
>
> Conclusion : attaquez la moitié des images en L2, au hasard. Vous obtenez presque le gain des deux attaques, pour
> le coût d'une seule. Merci.

---

## Questions probables (hors chrono)

Les chiffres « validation » portent sur les images 1 000 à 4 999 du train officiel (3 seeds), les chiffres « test »
sur les 10 000 images du test, évaluées une seule fois. Les crochets sont des intervalles de confiance à 95 %,
appariés par seed.

- **« Que veut dire la formule de la slide 2 ? »** CE est l'erreur de classification sur l'image propre ; KL∞ et KL₂
  mesurent à quel point la réponse du réseau change sous chaque attaque. β (= 9) règle l'équilibre entre précision et
  robustesse ; m_i choisit, image par image, quelle attaque compte.
- **« Avez-vous essayé un critère rapide, sans faire les deux attaques ? »** Oui, c'était notre idée de départ : ρ,
  calculé à partir du gradient de l'image, prédit l'attaque la plus dangereuse. Il ne fait pas mieux que le hasard : sur
  le test, ρ − hasard = 0,0 [−1,5 ; 1,4] à 25 %, un avantage de plus de 1,5 point est exclu. Avec le seuil théorique,
  presque aucune image n'est envoyée en L2 (L-infini est la pire attaque pour 98 % des images).
- **« Avez-vous choisi sur le test ? »** Non. Tous les choix (β, part de L2, modèle soumis) sont faits sur la
  validation ; chaque configuration n'est évaluée qu'une fois sur le test. Le test est 1,4 à 2,3 points plus bas que
  la validation pour toutes les méthodes, avec le même classement.
- **« Votre attaque d'évaluation n'est-elle pas trop faible (masquage de gradient) ? »** AutoAttack complet, l'attaque
  de référence, retire 4 à 6 points à toutes les méthodes. Sur 3 seeds et 1 000 images de test, les gains sur
  L-infini seul passent de +4,9 / +5,1 / +6,2 (APGD) à +5,8 / +6,4 / +6,9 (random 25 %, random 50 %, both). FAB-T et
  Square, dont une attaque boîte noire, n'ajoutent aucune erreur.
- **« Le choix idéal gagne-t-il vraiment 1 point ? »** Oui : pire attaque − hasard à la même part (7 %) = +1,0
  [+0,5 ; +1,4] sur 8 seeds, positif pour chaque seed, entièrement en L2. Mais face aux deux attaques : −2,6 en
  validation, −2,0 [−3,4 ; −0,6] sur le test.
- **« Pourquoi 50 % ? »** C'est exactement le poids de *both* en moyenne. Le score plafonne entre 35 et 50 % (118,7
  et 118,6 en validation) et retombe à 75 % (117,4).
- **« Une seule attaque au lieu de deux, ça coûte combien ? »** Peu : both − random 50 % = +0,7 en validation, +0,4
  sur le test ([−0,5 ; 1,3]), dans le bruit. Un petit coût d'environ 0,5 point n'est pas exclu.
- **« both donne un demi-poids à chaque attaque : le gain vient-il d'un poids L-infini plus faible ? »** Non : TRADES
  L-infini seul avec ce même poids (β = 4,5) fait 113,2 ; both le dépasse de +6,1 [4,4 ; 7,9].
- **« Pourquoi les exemples L2 aident-ils ? »** Ils déplacent quelques pixels très loin (jusqu'à 0,5), ce qu'un
  entraînement L-infini (8/255 par pixel) ne montre jamais. Mais ça n'explique qu'une partie : si on interdit ces
  grands déplacements, 48 % (à l'évaluation) à 62 % (à l'entraînement) du gain restent.
- **« Les temps d'entraînement ? »** Mesurés sur la même A100 : L-infini 18,0 s par epoch, random 25 % 17,9 s, both
  30,5 s (1,7×). La pire attaque fait les deux attaques plus une passe : environ 1,7×.
- **« Et la littérature ? »** Tramèr et Boneh (2019) proposent « max » (notre pire attaque) et « avg » (notre both).
  MSD (Maini et al., 2020) choisit la pire norme à chaque pas de l'attaque. SAT et E-AT tirent la norme au hasard par
  batch : chez nous, tirer par batch ou par image ne change rien de détectable (+0,1, intervalle large).
- **« Plus d'epochs ? »** 100 epochs au lieu de 60 n'apportent rien de mesurable à TRADES (−0,3 à +0,9 point).
- **« Le modèle soumis ? »** both, seed 1 : 119,9 en validation, 117,35 sur le test, **117,4 sur la plateforme**.

### Petit lexique (si on vous demande de préciser)

- **L-infini / L2** : deux façons de mesurer la taille d'une modification. L-infini limite le changement de chaque
  pixel (ici 8/255) ; L2 limite le changement total, qui peut se concentrer sur quelques pixels.
- **TRADES** : un entraînement robuste qui pousse le réseau à donner la même réponse sur l'image et sur sa version
  attaquée (le terme KL).
- **Seed** : un entraînement complet, avec un tirage aléatoire différent ; on en fait 3 par méthode pour mesurer le
  bruit.

## Provenance des chiffres

Validation : `results/step1_beta.csv`, `step2_norms.csv`, `step5_grid.csv`, `step8.csv`, `step9.csv`. Test :
`results/final/test_*.json`. Le tout est lu par `slides/make_figures.py`, qui écrit `slides/numbers.tex` et
`slides/figures/score_share.pdf`. Le reste (AutoAttack, mécanisme, coûts, ρ) vient de `report/report.tex`.
