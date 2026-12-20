# Context map — ReqMind AI (rapport TALN)

Une ligne = un fait vérifié | source (fichier:ligne) | chapitre cible.
Les deux filières de données/modèles (voir note en tête) sont distinguées par [G1] (génération 1, Phases 0-6) et [G2] (génération 2, Step2/3 + Phase 8, filière actuelle).

## Identité / cadrage

- Projet : ReqMind AI — Intelligent Software Requirements Analyzer using NLP | README.md:1 | Intro/Ch1
- Module : Traitement Automatique du Langage Naturel (TALN) | docs/final_project_report.md:4 | Intro
- Auteurs : Zakariae Chelle & Yasmine Isakrouhen | Livrables/Phase_1_Preparation_et_Audit_Donnees.md:4, Livrables/Phase_3_Entrainement_et_Benchmark_Modeles.md:4 | Page de garde
- Groupe : 5IASDT G1 | docs/synthese_pedagogique_projet.md:5 | Page de garde
- Année académique : 2026 | docs/final_project_report.md:5 | Page de garde
- Version système documentée : 2.0 (Phase 8 Final Release) | README.md badges, docs/architecture.md:3 | Ch1/Ch4
- Dépôt Git : https://github.com/ZAKARIAE48CHELLE/reqmind-ai.git | docs/installation.md:53 | Annexe
- Roadmap de référence : Base docs/ReqMind_AI_Implementation_Roadmap.md, v1.0, 21 oct. 2026 | Ch1
- Spécification compagnon citée : `ReqMind_AI_Cahier_des_Charges.pdf` (non présent dans les .md fournis — gap) | Ch1

## Problématique et objectifs (scope.md, roadmap, final_project_report)

- Jusqu'à 70% des défauts logiciels découlent de spécifications d'exigences incomplètes/ambiguës/mal comprises (IEEE, cité) | docs/final_project_report.md:13, docs/synthese_pedagogique_projet.md:14 | Ch1
- 3 fléaux : confusion FR/NFR, ambiguïté lexicale (IEEE 830), redondance/quasi-doublons contradictoires | docs/synthese_pedagogique_projet.md:20-24, docs/scope.md:9-13 | Ch1
- Objectifs scientifiques : pipeline conservateur avec provenance par offsets ; comparaison ML classique vs Transformer ; détecteurs d'ambiguïté vérifiables ; similarité sémantique avec garde-fous ; auditabilité humaine complète | docs/final_project_report.md:40-45 | Ch1
- Non-buts explicites : pas de garantie de conformité formelle, pas de certitude de contradiction automatique, pas de suppression/fusion automatique, pas d'API payante externe | docs/scope.md:40-44 | Ch1
- Langue cible MVP : anglais (français = extension post-MVP) | docs/scope.md:47 | Ch1
- Règle 4 (non négociable) : jamais supprimer négations/modaux/nombres/unités | Base docs roadmap:18, docs/data_card.md:52-57 | Ch1/Ch3

## Organisation du projet / chronologie (git log + phases)

- Chronologie des commits (ordre réel) : initial commit → Phase0/arch → exploration PROMISE → Phase1-3 (splits, annotations, benchmarks SetFit) → doc architecture Phase3 → MLflow → Phase2 segmentation → Phase4 ambiguïté → Phase5 similarité → Phase6 MVP/HITL → refactor "intégration dataset 6k" (bascule de génération) → optimisation étape 2 (SVM calibré) → étape 3 (DeBERTa, notebook Colab, corrections transformers v5) → intégration UI DeBERTa → dashboard d'évaluation multi-modèles → Phase 8 (tests finaux + doc académique) → synthèse pédagogique | git log --oneline --reverse | Ch1 (planning)
- Phase 7 (détection de contradictions NLI) explicitement non implémentée — reste un stub `src/reqmind/contradiction.py` | docs/limitations.md:77-80, docs/final_project_report.md:197, reports/phases/phase_8.md:7 | Ch1/Ch4 (limites)
- Approche méthodologique : MVP académique crédible d'abord, contradiction = bonus optionnel | Base docs roadmap:7 | Ch1
- Règle "First-class session" : à la première session, ne pas entraîner de modèle avancé | Base docs roadmap:86 | Ch1 (contexte pédagogique)

## ⚠️ Contradiction majeure résolue : deux générations de données/modèles

**[G1] Filière initiale (Phases 0-6)** — dataset PROMISE_exp.csv, 969 exigences, split 70/15/15 (train 678 / val 145 / test 146), seed=42, champion = SetFit (`all-MiniLM-L6-v2` fine-tuné par contraste). Documentée dans reports/phases/phase_0..6.md, docs/data_card.md, Livrables/Phase_1*.md, Livrables/Phase_3*.md, reports/Rapport_Exploration_ReqMind.md.

**[G2] Filière actuelle/finale (Step2, Step3, Phase 8)** — dataset `Data/FR_NFR_Dataset.xlsx`, 6 117 exigences brutes, split 80/20 stratifié (train+cal 4 748 / test scellé 1 188), puis sous-partition DeBERTa (3 798 train / 950 val), modèles finaux = Baseline TF-IDF+SVM, SVM calibré optimisé (Platt), DeBERTa-v3-small fine-tuné. Documentée dans README.md, docs/architecture.md (v2.0), docs/final_project_report.md, docs/model_comparison.md, docs/testing_report.md, docs/limitations.md, docs/synthese_pedagogique_projet.md, reports/phases/model_optimization_step2.md, step3.md, reports/phases/phase_8.md.

**Résolution adoptée pour le rapport** : [G2] est la filière rapportée comme système final (chapitres Architecture, Méthodes, Expérimentation, Conclusion). [G1] est présentée comme l'itération méthodologique initiale du projet (Chapitre 1, "déroulement du projet") avec ses propres chiffres, clairement datée et non mélangée aux chiffres de [G2]. Le test suite actuel confirme : SetFit est "skipped" (`tests/test_classifier.py:60: SetFit model not trained yet`) → preuve que [G1]/SetFit n'est plus le système actif. | docs/testing_report.md:39, docs/README.md tests badge | Ch1 + Ch4

## Données [G1] — PROMISE (Phase 1)

- Source : PROMISE Software Engineering Repository, Cleland-Huang, Settimi, Zou, Solc (2007), *Requirements Engineering Journal*, vol. 12, no 2, pp. 103-120 | docs/data_card.md:6-8 | Biblio + Ch4
- 969 exigences, 47 projets logiciels distincts | docs/data_card.md:16, Livrables/Phase_1...md:28-29 | Ch4
- Schéma : req_id, ProjectID, RequirementText, _class_ (12 classes fines), binary_label (FR/NFR), split | docs/data_card.md:19-27 | Ch4
- FR = 444 (45,82%), NFR = 525 (54,18%) | docs/data_card.md:30-31 | Ch4
- 12 classes fines : F 444, SE 125, US 85, O 77, PE 67, LF 49, A 31, MN 24, SC 22, FT 18, L 15, PO 12 | docs/data_card.md:34-48 | Ch4
- Splits figés seed=42 stratifiés : train 678 (311 FR/367 NFR), val 145 (66/79), test 146 (67/79) | docs/data_card.md:65-70 | Ch4
- Fuite exacte (texte, insensible à la casse) : 0 entre toutes les partitions | docs/data_card.md:73 | Ch4
- Chevauchement de projets : non contrôlé — les 35 projets de test apparaissent aussi en train (split aléatoire stratifié, pas par projet) | docs/data_card.md:74 | Ch4 (limite)
- Quasi-doublons : non vérifiés en Phase 1 | docs/data_card.md:75 | Ch4 (limite)
- Fichiers annotation synthétiques (PAS une vérité terrain humaine) : ambiguity_gold.json (85 items : 30 écrits à la main, 55 générés par template), duplicate_pairs_gold.json (55 paires : 13 à la main incl. hard negatives, 42 par template) | docs/data_card.md:84, reports/phases/phase_1.md:22-24 | Ch4 (limite majeure, à mettre dans gap list)
- Mediane longueur texte : 15 mots ; classe la moins fréquente PO (12) ; 0 valeur manquante, 0 doublon exact | reports/Rapport_Exploration_ReqMind.md:5-10 | Ch4

## Modèles [G1] — Phase 3 (classification sur PROMISE)

- Protocole : train strict sur train.csv, tuning C∈{0.01,0.1,1,10,100} sur val.csv (macro-F1), évaluation unique sur test.csv, puis GroupKFold(5) par ProjectID | reports/phases/phase_3.md:5-8 | Ch3/Ch4
- Validation (N=145) : Majority 54,48% acc / F1 0,3527 ; TF-IDF+LogReg C=10 → 92,41%/0,9232 ; TF-IDF+SVM C=1 → 91,72%/0,9163 ; Embeddings+LogReg C=10 → 91,72%/0,9166 | reports/phases/phase_3.md:54-57 | Ch4
- Test (N=146, une seule évaluation) : Majority 54,11%/0,3511 ; Embeddings figés 85,62%/0,8558 ; TF-IDF+LogReg 91,78%/0,9168 ; TF-IDF+SVM 91,78%/0,9168 ; **SetFit fine-tuné 92,47%/0,9242** (meilleur), matrices de confusion incluses | reports/phases/phase_3.md:62-66 | Ch4
- Généralisation inter-projets GroupKFold(5) macro-F1 : TF-IDF+LogReg 0,7016±0,0283 ; TF-IDF+SVM 0,7026±0,0135 ; Embeddings figés 0,7879±0,0712 ; **SetFit 0,8068±0,0683** | reports/phases/phase_3.md:69-74 | Ch4
- Constat scientifique : le TF-IDF s'effondre de 91,7% (test split) à 70,2% (inter-projets, -21,5 pts) par sur-apprentissage lexical ; SetFit ne chute qu'à 80,7% grâce à la généralisation sémantique contrastive | Livrables/Phase_3...md:81-99 | Ch4
- Erreurs qualitatives SetFit (11/146, 7,53%) : exigences hybrides (fonction + sécurité) et formulations passives avec modal `must` | Livrables/Phase_3...md:113-123 | Ch4
- Déploiement : `SetFitClassifier` avec fallback automatique vers TF-IDF puis heuristique si poids absents | Livrables/Phase_3...md:130-133 | Ch2/Ch4

## Ambiguïté [G1] — Phase 4

- 6 catégories de règles (adverbes vagues perf., adjectifs d'usabilité, disponibilité non quantifiée, modaux discrétionnaires, qualité vague, bornes temporelles vagues) | reports/phases/phase_4.md:13-19 | Ch3
- Benchmark `ambiguity_gold.json` (85 items : 59 ambigus, 26 clairs) : Accuracy 100%, Macro-F1 100%, Précision 100%, Rappel 100%, matrice TN=26 FP=0 FN=0 TP=59 ; Span-level P/R/F1 = 100% | reports/phases/phase_4.md:50-61 | Ch4
- ⚠️ À nuancer dans le texte : ce score parfait porte sur un jeu partiellement généré par template (cf. limite data_card.md:84) — risque de score optimiste, à signaler explicitement (règle anti-"score suspect 1.0000" du skill) | docs/data_card.md:84 + phase_4.md:60 | Ch4 (discussion honnête)
- Exemples de clarification : "fast"→"<200ms p95 sous charge" ; "user-friendly/intuitive"→"taux de complétion>90%" ; "reasonable time"→"timeout<2.0s HTTP 504" ; "high availability"→"99,9% uptime/mois hors maintenance" ; "if possible"→condition booléenne explicite | reports/phases/phase_4.md:92-97 | Ch3/Ch4

## Similarité sémantique [G1] — Phase 5

- Comparaison TF-IDF cosinus vs SentenceTransformer `all-MiniLM-L6-v2` (384 dim) vs SentenceTransformer+garde-fous, sur `duplicate_pairs_gold.json` (55 paires : 26 doublons vrais, 29 distincts/hard negatives) | reports/phases/phase_5.md:13-14,40 | Ch3/Ch4
- Résultats (meilleur seuil) : TF-IDF seuil 0,50 → Acc 45,45%, F1 0% (échec total) ; MiniLM brut seuil 0,65 → Acc 52,73%, F1 66,67%, Rappel 100% mais précision 50% ; MiniLM+gardes seuil 0,65 → **Acc 58,18%, F1 69,33%, Précision 53,06%, Rappel 100%** | reports/phases/phase_5.md:51-53 | Ch4
- Garde de négation et garde SLA/numérique : exemples chiffrés (store vs not store, cosim 0,904 → "related but different" ; 24h vs 30 jours, cosim 0,962 → conflit SLA détecté) | reports/phases/phase_5.md:90-93 | Ch3/Ch4
- Contrat anti-suppression : jamais de fusion/suppression automatique, seulement des badges de revue | reports/phases/phase_5.md:103, docs/scope.md:43 | Ch2/Ch3

## Segmentation / ingestion (Phase 2 — stable entre G1 et G2)

- Préservation stricte des offsets caractères (`source_start`,`source_end`), défense des décimales (`99.99%`,`2.5s`) et abréviations (`e.g.`,`i.e.`,`etc.`,`vs.`), exclusion des en-têtes Markdown | reports/phases/phase_2.md:13-17,38-42 | Ch2
- 20 cas de test documentés (puces `-`,`*`,`•`, numérotation `1.1.1`, tags `[REQ-AUTH-01]`, négations, caractères spéciaux, multi-lignes) — 100% de correspondance d'offsets | reports/phases/phase_2.md:79-100 | Ch2/Ch4
- Limites connues : tableaux ASCII multi-colonnes fragmentent les phrases ; numérotation romaine (iv., ix.) non reconnue | reports/phases/phase_2.md:106-107 | Ch4 (limites)

## Architecture système (v2.0, documentation actuelle = [G2])

- Pipeline 5 étapes : Ingestion & Segmentation → Analyse NLP parallèle (Classification / Ambiguïté / Similarité) → Revue Human-in-the-Loop → Export traçable multi-canaux → Évaluation/Benchmarking | docs/architecture.md:14-69, docs/final_project_report.md:53-77 | Ch2
- Contrats Pydantic v2 : `RequirementRecord` (id, document_id, text, start_char, end_char, predicted_label, model_score, reviewer_label, review_status, review_notes, ambiguities[], duplicates[], metadata) ; `AmbiguitySpan` (start/end relatifs, text, category, explanation, dismissed) ; `DuplicateCandidate` (target_id, similarity_score, is_negation_conflict, is_sla_conflict, status) | docs/architecture.md:126-163 | Ch2
- Modules : `src/reqmind/{schemas,ingestion,preprocessing,segmentation,classification,ambiguity,similarity,review,export,evaluation,pipeline}.py` | README.md:37-48 | Ch2
- Application Streamlit 8 onglets : Ingestion&Input, Requirements Table, Ambiguity Inspector, Semantic Duplicates, Human Review Workbench, Traceable Export, Milestone Benchmarks, Model Evaluation | README.md:133-140, docs/user_guide.md | Ch2/Ch5
- MLflow pour le suivi d'expériences (`reqmind-ambiguity`, `reqmind-similarity`) | reports/phases/phase_4.md:22, phase_5.md:21, README.md (mlflow_ui) | Ch2

## Modèles [G2] — architecture & configuration (model_comparison.md, architecture.md §4)

- Dataset [G2] : `Data/FR_NFR_Dataset.xlsx`, 6 117 exigences brutes, split 80/20 stratifié déterministe → 4 748 train/calibration (sceau: Train FR 65,7%=3 119 / NFR 34,3%=1 629) et 1 188 test scellé jamais touché pour le tuning | reports/phases/model_optimization_step2.md:5-7,54-57 | Ch4
- Sous-partition DeBERTa : 3 798 train / 950 validation (prélevés dans les 4 748, test de 1 188 resté scellé) | reports/phases/model_optimization_step3.md:8 | Ch4
- Modèle 1 — Baseline : Word TF-IDF (n-grammes 1,2, tf sous-linéaire) + LinearSVC C=1.0, perte hinge, probabilité = sigmoïde synthétique sur la fonction de décision | docs/model_comparison.md:25, docs/architecture.md:171-179 | Ch3
- Modèle 2 — SVM optimisé calibré : FeatureUnion mots(1,2)+caractères(3,5), `class_weight='balanced'`, `CalibratedClassifierCV` (Platt, 5-fold CV), perte squared hinge | docs/model_comparison.md:26 | Ch3
- Modèle 3 — DeBERTa-v3-small : 141,9M paramètres (98,4M plongements + 42,9M encodeur + tête ; les 44M cités excluent les plongements), attention désenchevêtrée, perte cross-entropy + label smoothing 0,1, AdamW, warmup, softmax | docs/model_comparison.md:27, docs/final_project_report.md:96 | Ch3
- Artefacts : `models/tfidf_svm_pipeline.joblib`, `models/optimized_svm_bundle.joblib` (~6,8 Mo), `models/deberta_v3_small_final/` (model.safetensors 541,30 Mo) | README.md:52-55, reports/phases/model_optimization_step3.md:7 | Ch3/Ch4

## Résultats [G2] — Step 2 (SVM optimisé, audit réconcilié, sur split 80/20 interne N=4748)

- Audit en 6 points, tous PASS : recalcul métriques depuis OOF, réconciliation marge non calibrée vs probabilité calibrée, zéro fuite (calibration strictement OOF, test scellé non touché), audit quasi-doublons, régénération figures, reproductibilité modèle | reports/phases/model_optimization_step2.md:13-20 | Ch4
- SVM baseline (mots seuls, C=1.0) : Acc 87,99% (4178/4748), Macro-F1 86,42%, FR-F1 91,05%, NFR-F1 81,79% | reports/phases/model_optimization_step2.md:33 | Ch4
- SVM optimisé non calibré (marge f(x)≥0) : Acc 87,91%, Macro-F1 **86,58%** (meilleur), NFR-Rappel 82,20% (1339 NFR corrects), NFR-F1 82,35% (meilleur) | reports/phases/model_optimization_step2.md:33-38,43 | Ch4
- SVM optimisé calibré (Platt, argmax P≥0,5) : Acc 87,74%, Macro-F1 86,16%, FR-Rappel 92,53% (meilleur), NFR-Précision 84,60% (meilleure) | reports/phases/model_optimization_step2.md:33-44 | Ch4
- Calibration : Brier Score 0,0884 ; ECE 2,10% (10 bins, suit la diagonale idéale) | reports/phases/model_optimization_step2.md:83-85 | Ch4
- Seuil d'incertitude recommandé τ=0,65 : 525 exigences (11,06%) signalées pour revue humaine, taux d'erreur 45,71% sur le lot signalé vs 8,10% sur le lot accepté (accuracy 91,90% sur accepté) | reports/phases/model_optimization_step2.md:97 | Ch4/Ch5 (justifie le HITL)
- Audit quasi-doublons cross-split (Jaccard≥0,85) : 42 paires, dont 2 incohérences d'étiquette cross-partition documentées et NON corrigées (préservées comme limite du dataset) | reports/phases/model_optimization_step2.md:108-120 | Ch4 (limite)

## Résultats [G2] — Step 3 (DeBERTa-v3-small, validation N=950)

- Comparaison sur les mêmes 950 exemples de validation : SVM baseline 87,47%/85,90% (NFR-F1 81,20%, NFR-Rappel 78,83%=257/326) ; SVM Step2 86,63%/85,25% (NFR-F1 80,73%, NFR-Rappel 81,60%=266/326) ; **DeBERTa 89,16%/88,05%** (FR-F1 91,69%, NFR-F1 **84,42%**, NFR-Rappel **85,58%**=279/326) | reports/phases/model_optimization_step3.md:33-36 | Ch4
- Matrice de confusion validation DeBERTa (N=950) : FR réel 624 (568 corrects, 56 erreurs) ; NFR réel 326 (279 corrects, 47 erreurs) ; total 103 erreurs | reports/phases/model_optimization_step3.md:46-53 | Ch4
- Courbe d'entraînement : perte descend de 0,71 à 0,35, sans dépassement de gradient (FP32 forcé pour stabilité numérique, cf. commits "fp16=False", "FP32 enforcement") | reports/phases/model_optimization_step3.md:59, git log (05e69c8, a3fba68) | Ch3/Ch4
- Intégration : `DebertaClassifier` + fallback gracieux vers SVM si poids absents ; `ReqMindPipeline(classifier_name="auto")` | reports/phases/model_optimization_step3.md:67-81 | Ch2/Ch3

## Résultats [G2] — Évaluation finale Phase 8 (deux bancs d'essai, chiffres officiels du rapport)

### Banc 1 — 60 exemples annotés humainement (ReqMind_AI_Annotated_FR_NFR_Test_Set.xlsx, 30 FR / 30 NFR, jamais vu pendant l'entraînement)
- Baseline TF-IDF+SVM : Acc 76,67% (46/60), Macro-F1 76,64%, FR-F1 77,42% (P75,0/R80,0), NFR-F1 75,86% (P78,57/R73,33), 14 erreurs, latence 0,46 ms/req, matrice [[24,6],[8,22]] | docs/model_comparison.md:39-56, docs/final_project_report.md:131-143 | Ch4
- SVM optimisé calibré : Acc 80,00% (48/60), Macro-F1 79,80%, FR-F1 81,82% (P75,0/R90,0), NFR-F1 77,78% (P87,5/R70,0), 12 erreurs, latence 0,35 ms/req, matrice [[27,3],[9,21]] | idem | Ch4
- **DeBERTa-v3-small : Acc 96,67% (58/60), Macro-F1 96,67%, FR-F1 96,67% (P96,67/R96,67), NFR-F1 96,67% (P96,67/R96,67), 2 erreurs, latence 14,66 ms/req, matrice [[29,1],[1,29]]** | idem | Ch4
- Gain DeBERTa vs baseline : +20,00 pts accuracy, +20,03 pts macro-F1, -85,7% d'erreurs | docs/model_comparison.md:39-47 | Ch4

### Banc 2 — 950 exemples de validation (Data/splits_step3/deberta_val.csv, 624 FR / 326 NFR)
- Baseline TF-IDF+SVM : Acc 99,37% (944/950), Macro-F1 99,30%, 6 erreurs, latence 0,05 ms/req | docs/model_comparison.md:67-76 | Ch4
- **SVM optimisé calibré : Acc 99,68% (947/950) [meilleur], Macro-F1 99,65% [meilleur], NFR-Rappel 100,00%, 3 erreurs [minimum], latence 0,28 ms/req** | idem | Ch4
- DeBERTa-v3-small : Acc 89,16% (847/950), Macro-F1 88,05%, 103 erreurs, latence 23,37 ms/req | idem | Ch4
- ⚠️ Paradoxe apparent documenté et expliqué : les SVM dominent sur ce split (>99%) par mémorisation de formulations répétitives inter-projets ; DeBERTa domine sur le banc humain (96,7% vs 76-80%) par vraie généralisation hors distribution → à expliquer, pas juste à citer | docs/model_comparison.md:96-99 | Ch4 (analyse scientifique)

### Études de cas d'erreur (Phase 8 / model_comparison.md §5.3)
- Cas 1 (corrigé par DeBERTa) : "graceful degradation... timeout rates exceeding 5%" — vérité NFR ; SVM baseline prédit FR (score 0,61) ; SVM optimisé FR (0,58) ; DeBERTa NFR (0,94, correct) | docs/model_comparison.md:103-108 | Ch4
- Cas 2 (erreur DeBERTa, ambiguïté de frontière) : "generate audit log entry... privilege escalated" — vérité NFR (sécurité/auditabilité) ; DeBERTa prédit FR (0,72) — illustre la nécessité du HITL | docs/model_comparison.md:110-114 | Ch4/Ch5

## Compromis opérationnels [G2]

- Latence CPU : SVM 0,28-0,46 ms/req vs DeBERTa 14,66-23,37 ms/req (~50× plus lent) | docs/model_comparison.md:122, docs/final_project_report.md:164 | Ch4
- Taille disque : SVM optimisé ~6,8 Mo vs DeBERTa ~560 Mo ; RAM <80 Mo (SVM) vs ~650 Mo (DeBERTa) | docs/model_comparison.md:123-124, docs/limitations.md:41-42 | Ch4
- Recommandation de déploiement hybride : SVM calibré pour feedback interactif temps réel ; DeBERTa pour audits de conformité et validations formelles asynchrones | docs/model_comparison.md:131-134, docs/final_project_report.md:166 | Ch4/Conclusion

## Tests et qualité (Phase 8, filière [G2] actuelle)

- 67 tests collectés, 66 passés, 1 ignoré (SetFit non entraîné dans cette filière), 0 échec, 34,92 s, Pytest 9.1.1, Python 3.13.7 | docs/testing_report.md:7,17-41 | Ch5
- 12 suites de tests couvrant ambiguïté(7), classifieur(6), splits(6), évaluation(11), export(4), optimisation(8), intégration MVP(4), pipeline(1), schémas(5), segmentation(7), similarité(5), tracking(2) | docs/testing_report.md:47-121 | Ch5
- Tableau de synthèse QA : 67 tests (seuil >50, PASS), 100% taux de réussite, 34,92s (<60s, PASS), 0 régression, 100% round-trip JSON sans perte, compatible Windows/Linux/macOS | docs/testing_report.md:126-134 | Ch5

## Interface et gouvernance humaine (Phase 6, stable [G1]→[G2])

- Séparation de provenance stricte : `predicted_label`/`model_score` immuables ; `reviewer_label` humain séparé ; statut PENDING→APPROVED/EDITED/REJECTED | docs/architecture.md:47-49, docs/user_guide.md:64-67 | Ch2/Ch5
- Dismissal de span d'ambiguïté sans toucher le texte source ; confirmation/rejet de doublon sans fusion/suppression automatique | docs/user_guide.md:46,57 | Ch2/Ch5
- Export 4 canaux : JSON intégral avec validateur round-trip, CSV plat (labels résolus), briefing Markdown exécutif, PDF ReportLab (double passe `_NumberedCanvas`, cartes KPI, badges colorés) | docs/final_project_report.md:111-115, docs/user_guide.md:71-81 | Ch2/Ch5
- Scénario de démonstration académique 5 minutes, 5 exigences (REQ-001..005) couvrant FR, NFR+négation, ambiguïté multiple, doublon candidat, contrôle négatif | docs/mvp_demo_guide.md:33-41, docs/demo_scenarios.md | Ch5 (annexe démo)

## Limites scientifiques globales (docs/limitations.md — toutes à reprendre honnêtement en Ch4/Conclusion)

- Abstraction binaire : une exigence hybride (ex. "authentifier via OAuth2 en <300ms") est forcée en une seule étiquette, masquant le second aspect | docs/limitations.md:29-32 | Ch4
- Biais lexical bag-of-words : mémorisation de templates, dérive de vocabulaire | docs/limitations.md:34-37 | Ch4
- Coût Transformer : latence ~50×, 560 Mo, pas adapté à l'edge sans quantization | docs/limitations.md:39-42 | Ch4
- Détection d'ambiguïté insensible au contexte : faux positifs sur jargon technique ("fast Fourier transform", "high-speed bus", "graceful degradation") ; angles morts syntaxiques (rattachement prépositionnel, portée) | docs/limitations.md:49-54 | Ch4
- Similarité sémantique ≠ équivalence logique formelle ; sensibilité négation/numérique compensée par les gardes | docs/limitations.md:62-65 | Ch4
- Désaccord inter-annotateurs FR/NFR documenté dans la littérature : κ de Cohen typiquement 0,65-0,80 | docs/limitations.md:72 | Ch4
- Portée anglaise uniquement ; français = extension non réalisée | docs/limitations.md:22, docs/scope.md:47 | Ch4/Conclusion
- Phase 7 (contradictions NLI) volontairement non livrée (taux de faux positifs inacceptable sans fine-tuning spécifique) | docs/limitations.md:77-80 | Ch4/Conclusion

## Éléments pour la bibliographie (sources réelles citées dans les .md, à compléter par une recherche documentaire ciblée)

- Cleland-Huang, J., Settimi, R., Zou, X., Solc, P. (2007). "Automated classification of non-functional requirements." *Requirements Engineering*, 12(2), 103-120. | docs/data_card.md:8 | Biblio (confirmé)
- IEEE 830 (norme SRS, citée partout mais sans référence bibliographique complète dans les .md) | docs/*.md multiples | Biblio (gap — référence normative à retrouver précisément : IEEE Std 830-1998)
- RFC 2119 (modaux normatifs shall/should/may) | docs/architecture.md:188, user_guide.md:43 | Biblio (gap — Bradner, S. (1997). RFC 2119)
- DeBERTa-v3 (architecture, à citer : He, Gao, Chen 2021/2023, "DeBERTaV3") — nom cité mais pas de référence bibliographique complète dans les .md | docs/model_comparison.md | Biblio (gap)
- Sentence-BERT / all-MiniLM-L6-v2 (Reimers & Gurevych) — cité par son nom de modèle seulement | docs/architecture.md:198 | Biblio (gap)
- SetFit (Tunstall et al.) — cité par son nom seulement | reports/phases/phase_3.md | Biblio (gap, concerne Ch1 seulement)
- ISO/IEC 25010 (qualité logicielle) — cité sans référence complète | docs/final_project_report.md:36, docs/limitations.md:32 | Biblio (gap)
- Platt scaling (calibration) — méthode citée (CalibratedClassifierCV, Platt sigmoid) sans référence bibliographique complète | reports/phases/model_optimization_step2.md | Biblio (gap)

## Corrections du 19 décembre 2026 (prévalent sur les lignes ci-dessus)

- Banc 2, modèles entraînés sur 3 798 ex. : SVM réf. 87,47 %/85,90 % ; SVM optimisé 86,63 %/85,25 % ; DeBERTa 89,16 %/88,05 % | reports/results/step3_deberta_results.json | Ch4
- SVM optimisé calibré, même protocole : 87,05 %/85,50 % | recalcul du 19/12/2026 (hyperparamètres de experiments/train_optimized_svm.py) | Ch4
- Les 99,37 %/99,68 % sont contaminés (validation incluse dans l'entraînement des SVM livrés) | experiments/train_optimized_svm.py:206 | Ch4
- Entraînement DeBERTa : Google Colab, GPU T4, FP32 | reports/results/step3_deberta_results.json | Ch4
- Tailles réelles : clf_tfidf_svm 0,35 Mo ; clf_optimized_svm 1,76 Mo | models/ | Ch4
- Contrats Pydantic et six règles d'ambiguïté repris du code | src/reqmind/schemas.py, src/reqmind/ambiguity.py | Ch2/Ch3
- Test de 1 188 ex. : SVM réf. 89,56 % (124 erreurs) | reports/results/reqmind_model_comparison.csv, models/ReqMind_AI_Model_Benchmark_With_Training.ipynb | Ch4

## Évaluation sur la partition de test (2026-12-20, N=1 188)
- Entraînés sur 3 798 ex. : SVM réf. 88,22 %/86,62 % ; SVM optimisé (marge) 88,05 %/86,65 % ; DeBERTa 89,23 %/87,97 % (1 060/1 188, matrice [[722,58],[70,338]]) | recalculé | Ch4
- Modèles livrés : SVM réf. (4 748 ex.) 89,56 %/88,18 % ; SVM optimisé calibré (4 748 ex.) 89,23 %/87,80 % | recalculé | Ch4
- McNemar exact, DeBERTa contre SVM réf./optimisé : banc humain p=0,0005/0,002 ; validation p=0,13/0,024 ; test p=0,30/0,22 ; modèles livrés sur le test p=0,78/1,00 | recalculé | Ch4
