# Plan de rédaction — Rapport de projet TALN "ReqMind AI"

Format court (cible 28-34 pages corps de texte, hors annexes), LaTeX → PDF, français, binôme Zakariae Chelle & Yasmine Isakrouhen, EMSI, Groupe 5IASDT G1, module TALN, année académique 2026.

## Pages de garde / front matter (~4 p.)
- Page de garde (EMSI, module TALN, titre projet, auteurs, groupe, année, pas de template école identifié → mise en page sobre standard)
- Remerciements (1/3 page, générique encadrant du module)
- Résumé (FR) + mots-clés — Abstract (EN) + keywords : doivent annoncer les mêmes chiffres clés (96,67% DeBERTa / 99,68% SVM optimisé / 67 tests)
- Table des matières, liste des figures, liste des tableaux
- Liste des acronymes : FR, NFR, SRS, IEEE, RFC, TALN, NLP, SVM, TF-IDF, HITL, SLA, API, UI, MLflow, OOF, ECE, CV, GroupKFold, PDF, JSON, CSV

## Introduction générale (~1,5-2 p.)
- Contexte : ingénierie des exigences, coût des défauts (70%), 3 fléaux (confusion FR/NFR, ambiguïté, doublons) — fait : final_project_report.md, synthese_pedagogique.md
- Limites de l'existant (revue manuelle, outils non-ML de type Jira/DOORS sans analyse sémantique)
- Présentation en un paragraphe de ReqMind AI et son approche (pipeline local, 3 modèles comparés, HITL)
- Annonce du plan (4 chapitres)

## Chapitre 1 — Contexte, problématique et déroulement du projet (~5-6 p.)
1.1 Cadre académique (module TALN, EMSI, roadmap de référence, règle "first-class session")
1.2 Problématique : les 3 fléaux détaillés + question de recherche formulée
1.3 Objectifs scientifiques et non-buts explicites (tableau des non-buts)
1.4 Organisation et méthodologie du projet : déroulement chronologique réel en 8 phases + 2 étapes d'optimisation (tableau chronologique basé sur git log + rapports de phase), rôle des deux approches successives de données/modèles [G1]→[G2]
- Figure 1.1 : diagramme du pipeline Input→Split→Classify/Ambiguity/Similarity→Review→Export (à partir du schéma ASCII de scope/roadmap, redessiné en TikZ ou Mermaid)
- Tableau 1.1 : chronologie des 8 phases (objectif, statut, livrable)
- Tableau 1.2 : non-buts explicites du projet

## Chapitre 2 — Architecture et conception du système (~6-7 p.)
2.1 Vue d'ensemble du pipeline en 5 étapes (architecture.md v2.0)
2.2 Contrats de données Pydantic v2 (RequirementRecord, AmbiguitySpan, DuplicateCandidate) — extraits de schéma commentés
2.3 Modules du cœur logiciel (`src/reqmind/*`) et leur rôle
2.4 Interface Streamlit à 8 onglets (présentation fonctionnelle, pas encore les résultats)
2.5 Gouvernance Human-in-the-Loop : séparation de provenance, statuts de revue, non-destruction
- Figure 2.1 : architecture détaillée (reprise structurée du diagramme Mermaid d'architecture.md)
- Figure 2.2 : diagramme de séquence simplifié Ingestion→Analyse→Revue→Export
- Tableau 2.1 : les 3 schémas Pydantic et leurs champs clés
- Tableau 2.2 : les 8 onglets et leur fonction

## Chapitre 3 — Approches méthodologiques (~6-7 p.)
3.1 Classification FR/NFR : formulation du problème (classification binaire supervisée), les 3 modèles avec définitions mathématiques
   - TF-IDF + LinearSVC : équation TF-IDF, fonction de décision SVM à marge
   - SVM optimisé calibré : FeatureUnion mots+caractères, pondération balanced, calibration de Platt (équation sigmoïde)
   - DeBERTa-v3-small : attention désenchevêtrée (principe), perte cross-entropy + label smoothing
3.2 Détection d'ambiguïté IEEE 830 : formulation par règles lexicales/regex, les 6 catégories, logique de décision
3.3 Similarité sémantique : TF-IDF cosinus vs embeddings denses MiniLM (équation de similarité cosinus), garde de négation, garde SLA/numérique
3.4 Stratégie d'évaluation : métriques retenues (accuracy, macro-F1, précision/rappel par classe, matrice de confusion, latence, Brier/ECE pour la calibration) et justification (classes déséquilibrées → macro-F1)
- Équations numérotées (3.1) TF-IDF, (3.2) décision SVM, (3.3) sigmoïde de Platt, (3.4) similarité cosinus, (3.5) macro-F1
- Tableau 3.1 : comparatif synthétique des 3 architectures de classification (features, perte, calibration, taille)
- Tableau 3.2 : catalogue des 6 règles d'ambiguïté avec exemples et clarification recommandée

## Chapitre 4 — Expérimentations, résultats et discussion (~9-10 p., chapitre le plus dense)
4.1 Environnement expérimental (Python 3.13.7, Pytest 9.1.1, Windows/Linux/macOS, CPU, pas de GPU mentionné pour l'inférence)
4.2 Les deux générations de données du projet — présentées explicitement comme une évolution méthodologique assumée :
   - 4.2.1 Génération 1 : PROMISE (969 ex., 47 projets, 70/15/15) + ses résultats (SetFit champion, 92,47%/0,9242 test ; 80,68% inter-projets) — présentée comme la phase d'apprentissage initiale du binôme
   - 4.2.2 Génération 2 : dataset élargi (6117 ex., split 80/20, 4748/1188 scellé) → résultats officiels actuels
4.3 Préparation des données [G2] : audit OOF, calibration Platt (Brier 0,0884, ECE 2,10%), seuil d'incertitude τ=0,65, audit quasi-doublons (42 paires, 2 conflits d'étiquette documentés non corrigés)
4.4 Résultats de classification — Banc 1 (60 exemples humains) : tableau complet + matrices de confusion + analyse métrique par métrique + ranking explicite
4.5 Résultats de classification — Banc 2 (950 exemples validation) : tableau complet + matrice DeBERTa détaillée + explication du paradoxe SVM>DeBERTa sur ce split (mémorisation lexicale vs généralisation)
4.6 Études de cas d'erreurs (2 cas qualitatifs détaillés, cf. context_map)
4.7 Résultats ambiguïté (100% sur ambiguity_gold.json) — avec mise en garde explicite sur la nature partiellement synthétique du jeu (score à relativiser, pas célébrer)
4.8 Résultats similarité sémantique (TF-IDF 45,45%/0% vs MiniLM+gardes 58,18%/69,33% F1) — exemples de garde-fous
4.9 Compromis computationnels (latence, taille disque, RAM) et recommandation de déploiement hybride
4.10 Limites scientifiques (synthèse argumentée de limitations.md, pas une simple liste recopiée)
- Tableau 4.1 chronologie/tailles des 2 générations de données
- Tableau 4.2 Banc 1 — 3 modèles × 10 métriques
- Figure 4.1, 4.2, 4.3 : 3 matrices de confusion Banc 1 (texte/ASCII→tableau, pas d'image source disponible → à signaler en gap list si visuel attendu)
- Tableau 4.3 Banc 2 — 3 modèles × métriques clés
- Figure 4.4 : matrice de confusion DeBERTa Banc 2
- Tableau 4.4 compromis latence/taille/RAM
- Tableau 4.5 résultats ambiguïté (sentence-level + span-level)
- Tableau 4.6 résultats similarité (3 configurations × seuil/Acc/F1/P/R)

## Chapitre 5 — Mise en œuvre, validation et démonstration (~3-4 p., chapitre court)
5.1 Application Streamlit : parcours utilisateur résumé (ingestion → table → ambiguïté → doublons → revue → export → benchmarks → évaluation)
5.2 Export traçable multi-canaux (JSON/CSV/MD/PDF) et validation round-trip
5.3 Suite de tests automatisés : 67 tests / 66 passés / 1 ignoré, par module, temps d'exécution — tableau de synthèse QA
5.4 Scénario de démonstration académique (5 requirements, 5 minutes) — référence annexe pour le détail pas-à-pas
- Tableau 5.1 : 12 suites de tests et leur couverture
- Figure 5.1 (optionnelle, placeholder) : capture d'écran de l'onglet Requirements Table

## Conclusion générale (~1,5-2 p.)
- Synthèse des chiffres clés (DeBERTa 96,67% banc humain ; SVM optimisé 99,68% banc validation ; 100% ambiguïté ; 69,33% F1 similarité ; 67 tests)
- Limites explicites reprises (portée anglaise, binaire FR/NFR, Phase 7 non livrée, annotations partiellement synthétiques)
- Perspectives concrètes : extension française, quantization DeBERTa (ONNX/INT8), multi-label NFR, Phase 7 contradiction NLI, annotation humaine complète des jeux ambiguïté/doublons

## Bibliographie (~1-2 p., 12-18 références)
- Réelles et vérifiables uniquement : Cleland-Huang et al. 2007 (confirmée) + recherche documentaire ciblée pour IEEE 830, RFC 2119, ISO/IEC 25010, DeBERTaV3 (He et al.), Sentence-BERT/MiniLM (Reimers & Gurevych), Platt scaling (Platt 1999), SetFit (Tunstall et al. 2022), TF-IDF/SVM (références classiques), macro-F1/calibration (Guo et al. ECE)
- Style numéroté façon IEEE, chaque référence citée au moins une fois dans le texte

## Annexes (~2-3 p.)
- A1. Scénario de démonstration pas-à-pas (mvp_demo_guide.md, demo_scenarios.md)
- A2. Captures d'écran attendues des 8 onglets (placeholders nommés, à fournir par le binôme — gap list)
- A3. Extraits de code des contrats Pydantic (schemas.py) — si le binôme fournit le fichier source (actuellement non lu, gap)

## Figures à générer (TikZ/Mermaid, pas d'images sources disponibles dans les .md)
1. Fig. 1.1 — Pipeline global (scope/roadmap)
2. Fig. 2.1 — Architecture détaillée 5 étapes
3. Fig. 2.2 — Séquence HITL
4. Fig. 4.1-4.3 — 3 matrices de confusion Banc 1 (rendues en tableaux numériques faute d'image source — cf. gap list)
5. Fig. 4.4 — Matrice de confusion DeBERTa Banc 2
6. Fig. 5.1 — Capture d'écran (placeholder, gap list)

## Points de vigilance pour la rédaction
- Ne jamais mélanger les chiffres [G1] et [G2] dans un même tableau sans légender la génération.
- Le score ambiguïté 100% doit être accompagné de la mise en garde sur le jeu partiellement synthétique (règle du skill : scores suspects → limite, pas célébration).
- Chaque nombre doit être traçable au context_map.md.
- Respecter le style : voix impersonnelle, "a été retenu"/"ont été évalués", justification de chaque choix + alternative écartée mentionnée.
