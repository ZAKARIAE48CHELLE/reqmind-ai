# Script oral

Durée totale visée : environ 20 minutes, dont 3 minutes de démonstration. Le texte est aussi dans les notes du présentateur.

Les intercalaires de section se passent sans commentaire. Si le temps manque, abréger d'abord les diapositives 6, 15 et 23.

## Ouverture

### Diapositive 1 : ReqMind AI (20 s, repère 0:00)

Bonjour Madame, bonjour à toutes et à tous. Nous allons vous présenter ReqMind AI, le projet que nous avons réalisé dans le module de traitement automatique du langage naturel, sous l'encadrement de la professeure Soumaya Loukili. C'est un outil local qui aide l'ingénieur à relire ses exigences logicielles.

### Diapositive 2 : Plan de la présentation (25 s, repère 0:20)

La présentation suit six parties. Nous partirons du contexte, puis de la question à laquelle le projet répond. Nous décrirons ensuite l'architecture et les méthodes, avant de passer aux résultats mesurés. Une courte démonstration montrera l'outil en situation, et nous terminerons par les limites et les perspectives.

## 1. Contexte

### Diapositive 4 : Un assistant local pour relire les exigences (50 s, repère 0:45)

Commençons par le contexte. En ingénierie logicielle, les exigences sont écrites en langage naturel, donc librement, et cette liberté crée des défauts qui se répercutent sur la conception, le développement et les tests. ReqMind AI prend en entrée un document d'exigences en anglais. Il découpe le texte, analyse chaque exigence et produit un diagnostic que l'ingénieur valide. Tout s'exécute en local, avec des modèles ouverts et sans interface de programmation payante : les documents restent donc sur le poste. Le message à retenir est que l'outil assiste, il ne décide pas.

### Diapositive 5 : Trois défauts reviennent dans les spécifications (50 s, repère 1:35)

Quels défauts cherche-t-on ? Nous en avons retenu trois, que vous retrouverez avec la même couleur tout au long de la présentation. En indigo, la confusion entre exigence fonctionnelle, ce que le système fait, et non fonctionnelle, avec quelle qualité il le fait. En orange, l'ambiguïté : un mot comme « rapide » ne peut pas être vérifié par un test, ce qui contredit la norme IEEE 830. En vert, les quasi-doublons : deux phrases proches peuvent imposer deux heures dans un cas et six heures dans l'autre. Une recherche par mots-clés ne voit pas cette contradiction.

### Diapositive 6 : Les outils courants organisent le texte sans l'analyser (45 s, repère 2:25)

Face à ces défauts, que fait-on aujourd'hui ? Le plus souvent, une relecture manuelle, qui est coûteuse. Ou bien on utilise des outils de gestion comme Jira ou DOORS : ils organisent les exigences, mais n'analysent pas leur contenu linguistique. Notre proposition se place entre les deux : une analyse automatique, locale, qui pointe le mot exact concerné et conserve la trace de la prédiction et de la décision humaine. Nous avons aussi fixé ce que l'outil ne fait pas : il ne supprime rien, ne fusionne rien et ne garantit pas une conformité formelle.

## 2. Problématique et démarche

### Diapositive 8 : Comment assister l'ingénieur sans décider à sa place ? (45 s, repère 3:10)

Après le contexte, nous pouvons formuler la problématique : comment assister, de façon locale, interprétable et auditable, un ingénieur des exigences dans la détection de ces trois défauts, sans jamais prendre de décision irréversible à sa place ? Cette question se décompose en trois sous-questions, une par défaut : distinguer fonctionnel et non fonctionnel, repérer les termes non vérifiables, et rapprocher les doublons sans confondre deux obligations opposées. Le mot important est « irréversible » : il explique plusieurs choix d'architecture que nous verrons ensuite.

### Diapositive 9 : Une réponse adaptée à chaque défaut (50 s, repère 3:55)

À chaque sous-question correspond une réponse, avec la même couleur. Pour classer, nous comparons trois modèles de complexité croissante : un SVM de référence, un SVM optimisé et calibré, et un Transformer, DeBERTa-v3-small. Pour l'ambiguïté, nous avons préféré six règles explicables à un modèle statistique, parce que chaque alerte doit pouvoir être justifiée. Pour les doublons, nous utilisons des plongements de phrases, complétés par deux garde-fous sur la négation et les valeurs numériques. Les trois réponses aboutissent au même endroit : la revue humaine.

### Diapositive 10 : Du document à la décision en cinq étapes (45 s, repère 4:45)

Concrètement, un document traverse cinq étapes. L'ingestion découpe le texte en exigences et garde la position exacte de chaque caractère. L'analyse lance en parallèle la classification, la détection d'ambiguïté et la similarité. Vient ensuite la revue humaine, puis l'export dans quatre formats. La cinquième étape sert à l'évaluation : elle compare les modèles sur un jeu annoté. Le point important est la conservation : une étape ne modifie jamais ce que la précédente a produit, ce qui permet de remonter d'une décision jusqu'au texte source.

## 3. Architecture et méthodes

### Diapositive 12 : La prédiction et la décision restent séparées (50 s, repère 5:30)

Entrons dans l'architecture. Au centre, trois analyses indépendantes alimentent une revue humaine unique. On peut donc remplacer un classifieur sans toucher au moteur d'ambiguïté ni à l'interface. Le choix le plus important se trouve dans le contrat de données : la prédiction du modèle et la décision du relecteur sont deux champs différents. Quand l'ingénieur corrige une étiquette, la prédiction d'origine reste visible. C'est ce qui rend le système auditable : on peut toujours savoir ce que la machine avait proposé, avec quel score, et ce que l'humain a décidé.

### Diapositive 13 : 5 936 exigences, deux tiers fonctionnelles (55 s, repère 6:20)

Voyons les données d'entraînement. Le jeu brut contient 6 117 exigences en anglais. Nous avons retiré 31 entrées sans étiquette, 50 entrées aux étiquettes contradictoires et 100 doublons. Il en reste 5 936. Environ 66 % sont fonctionnelles et 34 % non fonctionnelles, et la stratification conserve cette proportion dans chaque partition. Aucun texte n'est commun à deux partitions. Nous signalons une limite : la provenance du jeu élargi n'est pas documentée. Nous savons seulement que 198 de ses textes viennent aussi du corpus académique PROMISE.

### Diapositive 14 : Trois classifieurs de complexité croissante (50 s, repère 7:15)

Pour la première tâche, nous n'avons pas choisi directement le modèle le plus complexe. Le premier modèle est un SVM linéaire sur TF-IDF : il regarde quels mots sont présents. Le deuxième ajoute des suites de caractères, pondère les classes et calibre ses scores pour en faire des probabilités exploitables. Le troisième, DeBERTa-v3-small, est un Transformer pré-entraîné que nous avons ajusté sur nos données. Il compte environ 142 millions de paramètres, dont 98 pour le seul vocabulaire, et il représente les mots dans leur contexte. Cette progression permet de savoir si la complexité supplémentaire se justifie.

### Diapositive 15 : Six règles pour repérer l'invérifiable (45 s, repère 8:05)

La deuxième tâche, l'ambiguïté, repose sur six règles alignées sur la norme IEEE 830. Par exemple, « fast » déclenche la règle des adverbes de performance, et l'outil suggère de préciser une latence, comme moins de 200 millisecondes au quatre-vingt-quinzième centile. Nous avons préféré des règles à un modèle appris, car l'ingénieur doit comprendre pourquoi un mot est signalé. Cette simplicité a un coût : les règles ignorent le contexte. Elles signaleront « fast » même s'il est suivi d'une valeur chiffrée.

### Diapositive 16 : Deux phrases proches peuvent dire l'inverse (55 s, repère 8:50)

La troisième tâche est la plus délicate. Chaque phrase est transformée en vecteur par MiniLM, et on mesure l'angle entre deux vecteurs : c'est la similarité cosinus. Regardez cet exemple : la seconde phrase ajoute seulement « not ». L'obligation est opposée, et pourtant la similarité atteint 0,904. Nous avons donc ajouté deux garde-fous : l'un détecte une négation présente d'un seul côté, l'autre des valeurs numériques divergentes. Si l'un se déclenche, la paire est reclassée « proche mais différente », quel que soit son score.

### Diapositive 17 : Trois bancs d'essai, une métrique de synthèse (50 s, repère 9:45)

Comment avons-nous évalué la classification ? Sur trois bancs complémentaires. Le premier contient 60 exigences rédigées à la main pour le test, équilibrées, dont aucune ne vient du corpus. Il mesure la capacité à traiter des formulations nouvelles. Les deux autres viennent du corpus : 950 exigences de validation, puis 1 188 exigences de test, qui n'ont servi ni à l'entraînement ni au réglage des modèles comparés. Pour arbitrer, nous utilisons le Macro-F1 : la moyenne des F1 des deux classes, à poids égal. Un modèle qui prédirait toujours « fonctionnel » aurait une exactitude correcte, mais un mauvais Macro-F1.

## 4. Résultats

### Diapositive 19 : Sur des phrases inédites, DeBERTa ne fait que 2 erreurs (55 s, repère 10:35)

Passons aux résultats. Sur le banc humain, DeBERTa atteint 96,67 % d'exactitude, soit 58 exigences sur 60. Le SVM de référence obtient 76,67 % et le SVM optimisé 80 %. Selon le Macro-F1, notre critère, DeBERTa est aussi premier, avec 96,67 %. On passe de 14 erreurs à 2. Il faut rester prudent : 60 exemples, c'est peu. L'intervalle de confiance à 95 % va de 88,6 à 99,1 % pour DeBERTa, et de 68,2 à 88,2 % pour le SVM optimisé. L'écart est statistiquement significatif, mais sa valeur exacte reste incertaine.

### Diapositive 20 : Sur le corpus, aucun modèle ne s'impose (60 s, repère 11:30)

Que devient cet avantage sur des exigences proches du corpus ? Il se réduit fortement. Sur les 1 188 exigences de test, DeBERTa atteint 89,23 % d'exactitude, contre 88,22 % pour le SVM de référence, à données d'entraînement égales. Cet écart d'un point n'est pas significatif. Les SVM livrés, entraînés sur 25 % de données en plus, font jeu égal : 89,56 et 89,23 %. Point positif, DeBERTa obtient presque le même score en validation et en test. Nous avons aussi écarté des scores de 99 %, obtenus par des SVM sur des exemples déjà vus : c'était une fuite de données, pas une performance.

### Diapositive 21 : Ambiguïté : 100 %, un score à relativiser (50 s, repère 12:30)

Pour l'ambiguïté, le moteur obtient 100 % de précision et de rappel. Un score parfait doit toujours interroger, et nous préférons l'expliquer nous-mêmes. Le jeu étalon contient 85 exigences, mais 55 ont été générées par un gabarit, et seulement 30 écrites à la main. Le gabarit utilise les termes mêmes que les règles recherchent : le moteur les retrouve donc mécaniquement. Ce résultat prouve que les règles fonctionnent comme prévu sur leur lexique. Il ne prouve pas qu'elles détecteraient toute ambiguïté dans un vrai cahier des charges.

### Diapositive 22 : Similarité : tous les doublons, mais trop d'alertes (55 s, repère 13:20)

Pour les doublons, nous avons comparé trois configurations sur 55 paires. Le TF-IDF n'en trouve aucun, car les vrais doublons utilisent des mots différents. MiniLM les retrouve tous : le rappel est de 100 %, mais la précision n'est que de 50 %. Les garde-fous portent la précision à 53,06 % et le F1 à 69,33 %. Le gain est modeste, et nous l'assumons : 23 paires distinctes sur 29 sont encore proposées à tort. La configuration avec garde-fous est retenue pour son F1 et parce qu'elle vise l'erreur la plus dangereuse, rapprocher deux obligations opposées.

### Diapositive 23 : Deux usages, deux modèles (45 s, repère 14:15)

Faut-il alors ne garder que DeBERTa ? Pas nécessairement. Il met 14,66 millisecondes par exigence, contre 0,35 pour le SVM optimisé, soit environ 40 fois plus, et il occupe 541 mégaoctets au lieu de 1,8. Nous recommandons donc un déploiement hybride. Le SVM optimisé convient au retour instantané pendant la saisie, avec des probabilités calibrées. DeBERTa convient aux audits par lot, surtout quand les formulations s'éloignent du corpus. Cette recommandation est la nôtre ; l'application laisse aujourd'hui l'utilisateur choisir son modèle.

## 5. Démonstration

### Diapositive 25 : Parcours de démonstration : cinq exigences (180 s, repère 15:00)

Voyons maintenant l'outil en situation. Nous chargeons le premier scénario prédéfini, qui contient cinq exigences, et nous lançons l'analyse. Dans l'inventaire, nous vérifions le résultat : trois fonctionnelles, deux non fonctionnelles. Nous ouvrons ensuite la troisième exigence : trois termes sont surlignés. Puis nous comparons la première et la quatrième, proches à 0,95, et nous confirmons le doublon. La première et la cinquième, à 0,60, sont à rejeter : s'authentifier n'est pas réinitialiser un mot de passe. Enfin, nous approuvons une exigence avec une note, et nous exportons.

### Diapositive 26 : Chaque alerte est justifiée à l'écran (40 s, repère 18:00)

Ces deux écrans résument ce que nous venons de voir. À gauche, les trois termes ambigus sont surlignés dans la phrase, chacun avec sa règle, son explication et un bouton pour écarter l'alerte. À droite, les deux exigences sont côte à côte, avec leur similarité de 0,95, les mots qui diffèrent surlignés et deux boutons : confirmer ou rejeter. Dans les deux cas, l'outil montre pourquoi il alerte et attend une décision. Côté qualité logicielle, l'ensemble est couvert par 67 tests automatisés : 66 réussissent et un est ignoré.

## 6. Conclusion et perspectives

### Diapositive 28 : Une chaîne complète, mesurée et auditable (45 s, repère 18:40)

Que retenir ? Le projet livre une chaîne locale complète, du document brut au rapport exporté. Pour classer, DeBERTa est nettement meilleur sur des formulations nouvelles, mais aucun modèle ne s'impose sur le test issu du corpus. Pour clarifier, les règles donnent des alertes explicables. Pour rapprocher, aucun doublon du jeu étalon n'est manqué, mais la précision reste à améliorer. Au-delà des scores, notre apport tient surtout à deux choix : séparer la prédiction de la décision humaine, et dire clairement ce que chaque mesure prouve et ne prouve pas.

### Diapositive 29 : Des limites identifiées, des suites concrètes (50 s, repère 19:25)

Nous terminons par les limites, car elles orientent la suite. Les données d'abord : les jeux d'ambiguïté et de doublons doivent être annotés par des humains indépendants. La classification est binaire, alors qu'une exigence peut combiner fonction et contrainte : une version multi-étiquette serait plus fidèle. DeBERTa est lourd : la quantification réduirait sa taille et sa latence. Enfin, l'outil ne traite que l'anglais et ne détecte pas les contradictions ; le français et cette détection sont les deux évolutions les plus directement utiles.

### Diapositive 30 : ReqMind AI : merci (15 s, repère 20:15)

En une phrase : ReqMind AI signale et explique, et l'ingénieur décide. Nous vous remercions de votre attention.

### Diapositive 31 : Questions

Nous sommes à votre disposition pour vos questions.

## Annexes : à montrer seulement sur question

### Diapositive 32 : Banc humain : toutes les métriques

À montrer si le jury demande le détail par classe. Les SVM confondent surtout des exigences non fonctionnelles avec des fonctionnelles : 8 pour la référence, 9 pour l'optimisé.

### Diapositive 33 : Banc humain : où se situent les erreurs

À montrer pour localiser les erreurs sur les 60 exigences : 6 et 8 pour le SVM de référence, 3 et 9 pour le SVM optimisé, 1 et 1 pour DeBERTa.

### Diapositive 34 : Validation : 103 erreurs, dont du bruit d'étiquette

À montrer si le jury interroge les erreurs de DeBERTa. L'exemple cité suggère qu'une partie des erreurs vient des étiquettes du corpus. Nous n'avons pas mesuré cette part.

### Diapositive 35 : Entraînement : arrêt au meilleur Macro-F1

À montrer si le jury demande comment le surapprentissage a été contrôlé. Le meilleur modèle est restauré. Comme ce choix utilise la partition de validation, le score de DeBERTa y est légèrement optimiste.

### Diapositive 36 : SVM optimisé : des probabilités exploitables

À montrer si le jury demande l'intérêt du SVM optimisé, qui n'améliore pas l'exactitude. Son apport est la calibration et le seuil d'incertitude.

### Diapositive 37 : Étude préliminaire : le piège du changement de projet

À montrer si le jury demande pourquoi nous avons constitué un banc indépendant. Cette étude sur 969 exigences a montré que le TF-IDF mémorise le vocabulaire des projets. SetFit n'a pas été réentraîné sur le jeu élargi.

### Diapositive 38 : À quoi ressemblent les exigences d'entraînement

À montrer si le jury veut voir des données réelles. Le dernier exemple est étiqueté non fonctionnel alors qu'il décrit une capacité : il illustre le bruit d'étiquetage.

### Diapositive 39 : 67 tests automatisés, 66 réussis

À montrer si le jury interroge la qualité logicielle. L'exécution a duré 34,92 secondes, sans dépendance réseau externe.

### Diapositive 40 : Secours démo (1/4) : charger et analyser

Secours de la démonstration, étape 1 : le scénario prédéfini est chargé, puis analysé. Le bandeau vert confirme que cinq exigences ont été segmentées.

### Diapositive 41 : Secours démo (2/4) : lire l'inventaire

Secours de la démonstration, étape 2 : lire les indicateurs, puis le type prédit et le score de chaque exigence.

### Diapositive 42 : Secours démo (3/4) : ambiguïté puis doublons

Secours de la démonstration, étapes 3 et 4 : commenter d'abord l'écran de gauche, sur les termes ambigus, puis celui de droite, sur la paire à confirmer.

### Diapositive 43 : Secours démo (4/4) : approuver avec une note

Secours de la démonstration, étape 5 : une exigence sur cinq est approuvée, soit 20 %. La note de justification est enregistrée avec le statut, et la prédiction du modèle reste affichée avec son score.

### Diapositive 44 : Test : les modèles livrés font jeu égal

À montrer si le jury demande les résultats sur le test. Les SVM livrés ont été entraînés sur 4 748 exigences, DeBERTa sur 3 798. Le SVM de référence a quatre erreurs de moins que DeBERTa, ce qui n'est pas significatif. Le test de McNemar compare deux modèles sur les seules exigences où un seul des deux se trompe.

## Parcours de démonstration (3 minutes)

1. **Charger** (20 s). Vue « Ingestion & Input » de la barre latérale : choisir le scénario 1, puis lancer l'analyse. Attendre le bandeau vert.
2. **Inventaire** (30 s). Montrer 5 exigences, 3 FR, 2 NFR, 1 ambiguë, 3 avec doublons candidats.
3. **Ambiguïté** (35 s). Exigence 3 : fast, highly available, user-friendly. Montrer la règle et l'explication, puis écarter une alerte.
4. **Doublons** (45 s). Montrer les mots surlignés qui diffèrent. Paire 1 et 4 à 0,95 : confirmer ; la décision vaut pour les deux exigences. Paire 1 et 5 à 0,60 : rejeter, en expliquant pourquoi.
5. **Revue** (30 s). Choisir l'exigence 1 dans la liste, écrire la note, puis cliquer sur « Approve ». L'outil passe à la suivante : revenir sur l'exigence 1. Faire remarquer que la prédiction et le score n'ont pas changé.
6. **Export** (20 s). Télécharger le rapport PDF ou le JSON.

**Plan B.** Si l'application ne démarre pas en 20 secondes, passer aux diapositives 40 à 43 et suivre les mêmes étapes.

## Liste de contrôle avant la soutenance

- [ ] Lancer l'application 10 minutes avant et analyser une fois le scénario 1 : le premier chargement des modèles est plus long.
- [ ] Vérifier que DeBERTa est bien le modèle utilisé (réglage automatique ou choix explicite).
- [ ] Couper le réseau et refaire l'essai, pour confirmer le fonctionnement hors ligne.
- [ ] Recharger la page, pour repartir d'un état vierge.
- [ ] Régler le zoom du navigateur entre 125 et 150 % et garder la barre latérale ouverte : elle sert à changer de vue. Choisir le thème clair ou sombre selon la salle (bouton « Light / dark mode »).
- [ ] Tester la projection et le mode présentateur.
- [ ] Avoir une copie du support sur clé USB.
- [ ] Répéter une fois avec un chronomètre, en répartissant les sections dans le binôme.
