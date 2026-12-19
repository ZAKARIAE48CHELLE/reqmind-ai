# Compilation du rapport

Ce dossier contient un rapport LaTeX complet (`main.tex` + `chapters/` + `frontmatter/` + `biblio.bib`).
Il se compile avec l'extension LaTeX Coder (Docker) ou avec une distribution LaTeX locale ; le PDF à jour est
`REQMIND.pdf`. Voir `GAP_LIST.md` pour le détail de ce qui reste à faire.

## Installer une distribution LaTeX (Windows)
1. Installer [MiKTeX](https://miktex.org/download) (recommandé, installation à la demande des paquets
   manquants) ou [TeX Live](https://www.tug.org/texlive/).
2. Vérifier l'installation : `pdflatex --version` dans un terminal.

## Compiler
Depuis ce dossier (`rapport_academique/`) :

```bash
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

Trois passes `pdflatex` plus une passe `bibtex` sont nécessaires : la première pour générer les références
internes (`.aux`), `bibtex` pour résoudre la bibliographie (`.bbl`), puis deux passes supplémentaires pour
stabiliser la table des matières, les renvois de page et les numéros de figures/tableaux/équations.

## Après la première compilation
1. Vérifier dans le journal (`main.log`) l'absence de `Undefined control sequence`, `! LaTeX Error` ou de
   référence `??` dans le PDF.
2. Ajouter les six captures d'écran listées dans `GAP_LIST.md` sous `figures/`, puis les insérer dans
   `chapters/annexes.tex` avec `\includegraphics[width=...]{...}` à la place des puces actuelles.
3. Compter les pages du PDF final et comparer au budget visé (20 à 40 pages de corps de texte, hors
   annexes) ; si le document dépasse ce budget, les sections les plus aisées à raccourcir sans perte
   d'information sont signalées dans `plan.md` (chapitre 4, le plus dense).
4. Remplacer la page de garde (`frontmatter/cover.tex`) par le gabarit officiel de l'EMSI si l'enseignant
   en impose un.
