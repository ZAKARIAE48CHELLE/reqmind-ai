# Préparation aux questions du jury

Les renvois « p. » désignent les pages numérotées du rapport, les renvois « diapo » le support de soutenance.

## Les cinq points faibles à assumer

1. La provenance du jeu de 6 117 exigences et son protocole d'étiquetage ne sont pas documentés.
2. Sur la partition de test de 1 188 exigences, l'avance de DeBERTa n'est pas significative, et le SVM de référence livré fait même quatre erreurs de moins.
3. Le 100 % de l'ambiguïté repose sur un jeu dont 55 exemples sur 85 sont générés par gabarit.
4. La similarité propose encore 23 paires distinctes sur 29 à tort (précision de 53,06 %).
5. Le banc humain ne compte que 60 exigences.

## Méthode

**1. Pourquoi trois modèles plutôt que DeBERTa directement ?**
Sans référence simple, on ne peut pas dire ce que le Transformer apporte. La comparaison montre un gain de 20 points sur le banc humain, mais d'environ 1 point sur le test issu du corpus, un écart non significatif, pour une latence environ 40 fois supérieure à celle du SVM optimisé. (3.1, p. 8 ; 4.7, p. 18 ; 4.10, p. 20 ; diapos 14, 19, 20, 23)

**2. Pourquoi DeBERTa-v3-small ?**
Il représente séparément le contenu d'un mot et sa position, ce qui aide à distinguer le verbe d'action de la contrainte. Nous n'avons pas comparé DeBERTa à d'autres Transformers : nous ne pouvons donc pas affirmer qu'il est le meilleur de sa famille. (3.1.4, p. 9)

**3. Pourquoi des règles, et non un modèle, pour l'ambiguïté ?**
Chaque alerte doit être justifiée par un terme exact et une explication. Contrepartie : les règles ignorent le contexte. « fast, in less than 250 ms » est signalé à tort, et « should », « could » et « may » ne sont pas couverts. (3.2, p. 9 ; diapo 15)

**4. Le SVM optimisé n'est pas meilleur que la référence. À quoi sert-il ?**
Il n'améliore pas l'exactitude : 86,63 % contre 87,47 % sur la validation, et 88,05 % contre 88,22 % sur le test. Son apport est la calibration : au seuil de 0,65, il signale 11,06 % des exigences, avec 45,71 % d'erreurs dans ce lot contre 8,10 % dans le lot accepté. Il indique donc où relire. (4.4, p. 15 ; diapo 36)

## Données

**5. D'où viennent vos données ?**
Le jeu élargi contient 6 117 exigences en anglais, dont 5 936 après nettoyage. Sa provenance exacte n'est pas documentée, et nous le signalons comme une limite. À la casse et aux espaces près, 198 des 968 textes distincts du corpus PROMISE y figurent. (4.3, p. 13 ; diapo 13)
*À compléter avant la soutenance si vous connaissez la source.*

**6. Les étiquettes sont-elles fiables ?**
Pas toutes. Nous avons retiré 50 entrées aux étiquettes contradictoires, et d'autres restent discutables. Par exemple, « The administrator shall have the ability to edit a user's system access properties » est étiquetée NFR. Nous n'avons pas mesuré le taux de bruit. (4.3.4, p. 15 ; diapos 34, 38)

**7. Comment traitez-vous le déséquilibre, 66 % contre 34 % ?**
Par une partition stratifiée, la pondération des classes dans le SVM optimisé et le choix du Macro-F1 comme critère. (3.4, p. 10 ; 4.3.3, p. 14)

## Validation

**8. Y a-t-il une fuite de données ?**
Aucun texte n'est commun à deux partitions, à la casse et aux espaces près. Un audit a toutefois trouvé 42 paires très proches entre l'ensemble d'entraînement et le test. Nous avons aussi écarté les 99 % des SVM livrés, car ils avaient vu les 950 exemples. (4.4, p. 15 ; 4.6, p. 17 ; diapo 20)

**9. DeBERTa est-il vraiment le meilleur modèle ?**
Sur des formulations nouvelles, oui : 58 sur 60, contre 46 et 48, un écart significatif (McNemar, p < 0,001 et p = 0,002). Sur le test issu du corpus, nous ne pouvons pas l'affirmer. À entraînement égal, il obtient 89,23 % contre 88,22 et 88,05 % (p = 0,30 et 0,22). Les SVM livrés, entraînés sur 4 748 exigences au lieu de 3 798, atteignent 89,56 et 89,23 %. (4.5, p. 16 ; 4.7, p. 18 ; diapos 19, 20, 44)

**10. Le score de validation de DeBERTa est-il biaisé ?**
Il pouvait l'être, car la meilleure époque a été choisie sur cette même partition. Le test ne montre pas d'optimisme visible : 89,23 % contre 89,16 % en validation. (4.6, p. 17 ; 4.7, p. 18 ; diapos 20, 35)

**11. Soixante exemples, est-ce suffisant ?**
Pour montrer une tendance, oui ; pour une valeur exacte, non. L'intervalle à 95 % va de 88,6 à 99,1 % pour DeBERTa et de 68,2 à 88,2 % pour le SVM optimisé. (4.5, p. 16 ; diapo 19)

**12. Un score de 100 %, est-ce crédible ?**
Il valide la couverture du lexique, rien de plus. Les 55 exemples de gabarit contiennent les termes que les règles recherchent. Il faut un jeu rédigé et annoté par une personne indépendante. (4.8, p. 19 ; diapo 21)

**13. Que vaut une précision de 53 % pour les doublons ?**
C'est une présélection. Aucun des 26 doublons véritables n'est manqué, mais l'ingénieur doit écarter beaucoup de fausses alertes. Les garde-fous n'en suppriment que 3 sur 26. Le seuil de 0,65 a de plus été choisi sur le jeu étalon lui-même. (4.9, p. 20 ; diapo 22)

## Apport et usage

**14. Qu'avez-vous construit, et qu'avez-vous réutilisé ?**
Réutilisé : DeBERTa et MiniLM pré-entraînés, et des bibliothèques existantes pour l'apprentissage et l'interface. Réalisé dans le projet : l'ajustement de DeBERTa, l'optimisation et la calibration du SVM, les six règles, les deux garde-fous, la chaîne de traitement, la revue, les exports et l'évaluation.
*À préciser : qui, dans le binôme, a fait quoi.*

**15. Qu'est-ce qui est original ?**
Pas les algorithmes. L'apport est leur combinaison locale, la trace au caractère près et la séparation entre prédiction et décision. (2.2, p. 5 ; 2.5, p. 7 ; diapo 12)

**16. Que peut faire la machine seule ?**
Proposer une étiquette, une alerte ou une paire. Elle ne supprime rien, ne fusionne rien et ne modifie pas le texte source. (1.4, p. 3 ; 2.5, p. 7)

**17. Que se passerait-il en production ?**
Les risques principaux sont un vocabulaire de projet inconnu, la fatigue due aux fausses alertes de doublons, et le poids de DeBERTa, environ 541 Mo sur disque et 650 Mo en mémoire. Le passage à l'échelle sur de gros documents n'est pas mesuré dans le rapport. (4.10, p. 20)

**18. Pourquoi ne pas détecter les contradictions ?**
Un modèle générique aurait produit trop de faux positifs sans ajustement au domaine. Les garde-fous signalent une tension possible, jamais une contradiction prouvée. (Conclusion générale, p. 25)

**19. Combien de paramètres compte DeBERTa-v3-small : 44 ou 142 millions ?**
Environ 141,9 millions au total, dont 98,4 millions pour la matrice de plongements du vocabulaire et 42,9 millions pour l'encodeur. Les 44 millions souvent cités excluent cette matrice. (3.1.4, p. 9 ; diapo 14)
