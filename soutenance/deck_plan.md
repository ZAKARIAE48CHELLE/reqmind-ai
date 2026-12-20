# Plan du support de soutenance

44 diapositives : 31 pour la présentation, 13 annexes. Durée visée : environ 20 minutes, démonstration de 3 minutes comprise.

| N° | Section | Titre | Message ou sous-titre | Source dans le rapport |
|---|---|---|---|---|
| 1 | Ouverture | ReqMind AI | Titre | Page de garde |
| 2 | Ouverture | Plan de la présentation | Six parties | Introduction générale |
| 3 | 1. Contexte | Contexte | Pourquoi relire automatiquement des exigences logicielles | — |
| 4 | 1. Contexte | Un assistant local pour relire les exigences | ReqMind AI signale les défauts ; l'ingénieur garde la décision | Introduction ; 1.1 ; 1.4 |
| 5 | 1. Contexte | Trois défauts reviennent dans les spécifications | Ils se répercutent sur la conception, le développement et les tests | 1.2 |
| 6 | 1. Contexte | Les outils courants organisent le texte sans l'analyser | ReqMind AI ajoute l'analyse linguistique et la trace des décisions | Introduction ; 1.4 |
| 7 | 2. Problématique et démarche | Problématique et démarche | Une question, trois sous-questions, trois réponses | — |
| 8 | 2. Problématique et démarche | Comment assister l'ingénieur sans décider à sa place ? | La question se décompose en trois tâches et une règle de gouvernance | 1.2 ; 1.3 |
| 9 | 2. Problématique et démarche | Une réponse adaptée à chaque défaut | Trois tâches, trois techniques, une même validation humaine | 3.1 ; 3.2 ; 3.3 ; 2.5 |
| 10 | 2. Problématique et démarche | Du document à la décision en cinq étapes | Chaque étape ajoute des informations sans écraser les précédentes | 1.5 ; fig. 1.1 |
| 11 | 3. Architecture et méthodes | Architecture et méthodes | Les données, les modèles et les garde-fous | — |
| 12 | 3. Architecture et méthodes | La prédiction et la décision restent séparées | Deux champs distincts : ce que dit le modèle, ce que décide l'humain | 2.1 ; 2.2 ; 2.5 |
| 13 | 3. Architecture et méthodes | 5 936 exigences, deux tiers fonctionnelles | Le déséquilibre, identique dans les trois partitions, interdit de juger sur la seule exactitude | 4.3 ; tab. 4.3 ; fig. 4.1 |
| 14 | 3. Architecture et méthodes | Trois classifieurs de complexité croissante | Comparer mesure ce que le Transformer apporte vraiment, et à quel prix | 3.1 ; 4.10 |
| 15 | 3. Architecture et méthodes | Six règles pour repérer l'invérifiable | Chaque alerte montre le terme exact et propose une clarification mesurable | 3.2 ; tab. 3.1 |
| 16 | 3. Architecture et méthodes | Deux phrases proches peuvent dire l'inverse | Les garde-fous rattrapent ce que la similarité ne voit pas | 3.3 ; 4.9 |
| 17 | 3. Architecture et méthodes | Trois bancs d'essai, une métrique de synthèse | Le Macro-F1 empêche un modèle de sacrifier la classe minoritaire | 3.4 ; 4.5 ; 4.6 ; 4.7 |
| 18 | 4. Résultats | Résultats | Ce qui est mesuré, et jusqu'où on peut l'affirmer | — |
| 19 | 4. Résultats | Sur des phrases inédites, DeBERTa ne fait que 2 erreurs | 60 exigences rédigées à la main, jamais vues à l'entraînement | 4.5 ; tab. 4.4 |
| 20 | 4. Résultats | Sur le corpus, aucun modèle ne s'impose | À données d'entraînement égales, l'avance de DeBERTa n'est pas significative sur le test | 4.6 ; 4.7 ; tab. 4.5 à 4.7 |
| 21 | 4. Résultats | Ambiguïté : 100 %, un score à relativiser | Il valide la couverture du lexique, pas la généralisation | 4.8 ; tab. 4.8 |
| 22 | 4. Résultats | Similarité : tous les doublons, mais trop d'alertes | Un bon outil de présélection, pas de décision automatique | 4.9 ; tab. 4.9 |
| 23 | 4. Résultats | Deux usages, deux modèles | Le plus robuste aux formulations nouvelles pour l'audit, le plus rapide pour la saisie | 4.10 ; tab. 4.10 |
| 24 | 5. Démonstration | Démonstration | Cinq exigences pour montrer les trois analyses | — |
| 25 | 5. Démonstration | Parcours de démonstration : cinq exigences | Un cas par situation : simple, négative, ambiguë, doublon, faux doublon | 5.4 ; annexe A |
| 26 | 5. Démonstration | Chaque alerte est justifiée à l'écran | Le terme surligné, la règle et le score, puis la décision de l'ingénieur | Annexe B ; 5.3 |
| 27 | 6. Conclusion et perspectives | Conclusion et perspectives | Ce que le projet apporte, ce qu'il reste à faire | — |
| 28 | 6. Conclusion et perspectives | Une chaîne complète, mesurée et auditable | ReqMind AI répond aux trois sous-questions, avec des degrés de maturité différents | Conclusion générale |
| 29 | 6. Conclusion et perspectives | Des limites identifiées, des suites concrètes | Chaque limite ouvre un travail précis | 4.11 ; conclusion générale |
| 30 | 6. Conclusion et perspectives | ReqMind AI : merci | Clôture | — |
| 31 | 6. Conclusion et perspectives | Questions |  | — |
| 32 | Annexes de soutenance | Banc humain : toutes les métriques | DeBERTa est premier sur les huit indicateurs de qualité | 4.5 ; tab. 4.4 |
| 33 | Annexes de soutenance | Banc humain : où se situent les erreurs | Matrices de confusion affichées par l'application | 4.5 ; fig. B.6 |
| 34 | Annexes de soutenance | Validation : 103 erreurs, dont du bruit d'étiquette | DeBERTa confond 56 FR et 47 NFR sur 950 exigences | 4.6 ; fig. 4.3 |
| 35 | Annexes de soutenance | Entraînement : arrêt au meilleur Macro-F1 | Le surapprentissage commence après la troisième époque | 4.6 ; fig. 4.4 |
| 36 | Annexes de soutenance | SVM optimisé : des probabilités exploitables | La calibration sert à repérer les prédictions à relire | 4.4 ; fig. 4.2 |
| 37 | Annexes de soutenance | Étude préliminaire : le piège du changement de projet | Sur PROMISE, les modèles lexicaux chutent face à un projet inédit | 4.2 ; tab. 4.1 |
| 38 | Annexes de soutenance | À quoi ressemblent les exigences d'entraînement | Des phrases courtes : 14 mots en médiane | 4.3 ; tab. 4.2 |
| 39 | Annexes de soutenance | 67 tests automatisés, 66 réussis | Un test ignoré : SetFit, qui n'est pas entraîné dans la version livrée | 5.3 ; tab. 5.1 |
| 40 | Annexes de soutenance | Secours démo (1/4) : charger et analyser | Étape 1 du parcours, si l'application ne démarre pas | Annexe B ; fig. B.1 |
| 41 | Annexes de soutenance | Secours démo (2/4) : lire l'inventaire | 3 FR, 2 NFR, une exigence ambiguë, trois avec doublons candidats | Annexe B ; fig. B.2 |
| 42 | Annexes de soutenance | Secours démo (3/4) : ambiguïté puis doublons | Trois termes surlignés, puis une paire proche à 0,95 | Annexe B ; fig. B.3 et B.4 |
| 43 | Annexes de soutenance | Secours démo (4/4) : approuver avec une note | Le statut et la note s'ajoutent, la prédiction reste inchangée | Annexe B ; fig. B.5 |
| 44 | Annexes de soutenance | Test : les modèles livrés font jeu égal | 1 188 exigences jamais vues, modèles tels qu'ils sont dans l'application | 4.7 ; tab. 4.7 |
