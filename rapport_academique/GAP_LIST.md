# Liste des manques — rapport ReqMind AI

Tout ce qui suit n'a pas pu être rempli à partir des fichiers `.md` du projet et doit être complété par
le binôme avant l'impression ou la soutenance finale. Rien dans le rapport n'a été inventé pour combler
ces manques : là où une information était absente, le rapport la signale explicitement (sauf pour les
captures d'écran, en placeholder nommé).

## 1. Documents sources non lus
- `ReqMind_AI_Cahier_des_Charges.pdf`, cité comme spécification compagnon par la feuille de route
  (`Base docs/ReqMind_AI_Implementation_Roadmap.md:6`), n'a pas été fourni en `.md` et n'a donc pas été lu.
  S'il contient des exigences de forme imposées par l'enseignant (template, barème, sections obligatoires),
  elles ne sont pas reflétées ici.
- Aucun template officiel EMSI (page de garde, charte graphique, police imposée) n'a été trouvé dans le
  dépôt. La page de garde (`frontmatter/cover.tex`) est une mise en page sobre générique — à remplacer par
  le gabarit de l'école s'il existe.
- Le code source réel (`src/reqmind/schemas.py`, etc.) n'a pas été lu ; l'annexe A3 envisagée dans le plan
  initial (extraits de code Pydantic) a été volontairement omise plutôt que reconstruite de mémoire.

## 2. Captures d'écran et visuels
Les six captures de l'annexe B (`figures/screenshot_onglet*.png`) ont été réalisées sur l'application lancée
(scénario 1, modèle DeBERTa). L'onglet 7 n'a pas été capturé.

Les figures 1.1 et 2.1 (pipeline global, architecture détaillée) ont été redessinées en TikZ à partir des
schémas ASCII/Mermaid des fichiers `.md` sources ; elles ne sont pas des images exportées de l'application.
Les trois matrices de confusion du banc d'essai humain (chapitre 4) et celle du banc de validation sont
rapportées comme tableaux numériques, faute d'image source (`.png`) listée ou fournie dans les fichiers
`.md` ; si le binôme dispose des fichiers `reports/figures/*.png` correspondants, les remplacer par de
vraies figures améliorerait la présentation.

## 3. Annotations non humaines (limite à corriger si le temps le permet)
`Data/annotations/ambiguity_gold.json` (85 items, 55 générés par gabarit) et
`Data/annotations/duplicate_pairs_gold.json` (55 paires, 42 générées par gabarit) ne sont pas des
annotations humaines indépendantes complètes, selon `docs/data_card.md` et `reports/phases/phase_1.md`. Le
rapport le signale explicitement (chapitre 4) plutôt que de présenter le score de 100 % comme une
performance en conditions réelles. Une relecture humaine indépendante de ces deux jeux reste à faire.

## 4. Incohérences de données non corrigées (documentées, pas résolues)
- Deux paires quasi-dupliquées train/test avec étiquette contradictoire (`REQ-DS-01617`/`REQ-DS-01623` et
  `REQ-DS-03370`/`REQ-DS-03378`), identifiées dans l'audit Step 2, n'ont pas été corrigées dans le jeu de
  test officiel — conformément au protocole, mais cela reste une tâche ouverte.

## 5. Contradictions résolues pendant la rédaction (voir `context_map.md`)
- Deux générations de données/modèles ([G1] PROMISE/SetFit vs [G2] jeu 6 117/DeBERTa) : résolues en
  présentant [G2] comme système final et [G1] comme historique méthodologique, conformément au choix
  validé avec l'utilisateur.
- Auteurs du rapport : résolu en binôme (Zakariae Chelle & Yasmine Isakrouhen), conformément au choix
  validé avec l'utilisateur, malgré `docs/synthese_pedagogique_projet.md` qui créditait un travail solo.

## 6. Éléments administratifs non fournis
- Date de soutenance, composition du jury, numéro de version du cahier des charges : absents des sources,
  non inventés, non inclus dans la page de garde.

## 7. Mise à jour du 19 décembre 2026
- Les phases du projet sont volontairement absentes du rapport (demande de l'auteur).
- Scores SVM de 99,37 % / 99,68 % sur les 950 exemples : écartés, car `clf_tfidf_svm.joblib` et
  `clf_optimized_svm.joblib` ont été entraînés sur les 4 748 exemples, validation comprise. Les valeurs
  retenues (87,47 % / 86,63 %) viennent de `reports/results/step3_deberta_results.json` et ont été reproduites.
  `README.md`, `docs/` et `reports/phases/phase_8.md` affichent encore les anciens scores.
- Les deux études de cas de `docs/model_comparison.md` (§5.3) sont absentes du banc de 60 exigences et la
  première contredit le modèle livré ; elles ont été remplacées par des erreurs réellement enregistrées.
- Année universitaire de la page de garde (2025 -- 2026) à confirmer : le dépôt date d'octobre-novembre 2026.

## Données d'entraînement (section 4.3)
- La source du jeu élargi (6 117 exigences) et son protocole d'étiquetage ne sont documentés nulle part dans
  le projet : à compléter par le binôme (lien, auteurs, licence) si l'origine est connue.
