# DocuMind AI --- Intelligent Document Scanner

DocuMind AI est une application de traitement intelligent de documents.
Elle permet de charger une image de document, de préparer l'image, d'en
extraire le texte avec OCR, puis d'identifier certaines informations
importantes et de consulter les résultats dans une interface Streamlit.

## Fonctionnalités de l'interface

L'interface utilisateur (`ui/`) permet de :

-   téléverser une image de document ;
-   lancer son traitement depuis l'interface ;
-   afficher l'image originale et l'image prétraitée ;
-   consulter le texte reconnu par l'OCR ;
-   visualiser les zones de texte détectées et leur niveau de confiance,
    lorsque l'image `ocr_visualized` est renvoyée par l'API ;
-   consulter les informations extraites ;
-   parcourir les documents déjà enregistrés ;
-   exporter les données disponibles au format CSV.

> La visualisation des détections représente la confiance estimée par
> l'OCR. Une confiance élevée ne garantit pas que le texte reconnu est
> correct.

## Architecture générale

Le traitement suit le flux suivant :

1.  **Interface Streamlit (`ui/`)** : l'utilisateur charge un document
    et consulte les résultats.
2.  **API FastAPI (`api/`)** : reçoit le document et orchestre le
    traitement.
3.  **Prétraitement (`preprocessing/`)** : détecte et redresse le
    document, puis améliore l'image.
4.  **OCR (`ocr/`)** : reconnaît le texte, réorganise les lignes et
    évalue la qualité.
5.  **Extraction (`extraction/`)** : extrait les champs d'information
    prévus par le projet.
6.  **Stockage** : l'API gère l'enregistrement et la consultation des
    documents selon la configuration du projet.

## Prérequis

-   Python installé ;
-   Git ;
-   les dépendances Python du projet ;
-   le dépôt du projet récupéré localement.

Les commandes ci-dessous sont données pour Windows PowerShell et doivent
être exécutées depuis la racine du dépôt.

## Installation

### 1. Ouvrir le projet

``` powershell
cd C:\chemin\vers\deep_learning_project
```

### 2. Créer et activer l'environnement virtuel

Si l'environnement `.venv` n'existe pas encore :

``` powershell
python -m venv .venv
```

Activer l'environnement :

``` powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Installer les dépendances

Si le projet contient un fichier `requirements.txt` à la racine :

``` powershell
pip install -r requirements.txt
```

Si les dépendances sont gérées autrement dans votre version du dépôt,
utilisez le fichier de configuration prévu par le projet.

## Lancer l'application

L'interface Streamlit communique avec l'API FastAPI. **Les deux services
doivent fonctionner en même temps**, dans deux terminaux distincts.

### Terminal 1 --- Démarrer l'API

Depuis la racine du projet, avec l'environnement virtuel activé :

``` powershell
uvicorn api.main:app --port 8000 --reload
```

L'API doit être accessible sur :

-   API : `http://localhost:8000`
-   Documentation interactive : `http://localhost:8000/docs`
-   Vérification de santé : `http://localhost:8000/health`

Attendez que le serveur indique qu'il est démarré avant de lancer
l'interface.

### Terminal 2 --- Démarrer l'interface Streamlit

Ouvrez un deuxième terminal, placez-vous à nouveau dans la racine du
projet et activez le même environnement virtuel :

``` powershell
cd C:\chemin\vers\deep_learning_project
.\.venv\Scripts\Activate.ps1
python -m streamlit run ui/app.py
```

Streamlit affiche une adresse locale, généralement :

``` text
http://localhost:8501
```

Ouvrez cette adresse dans votre navigateur.

## Utilisation de l'interface

1.  Vérifier que l'API est démarrée.
2.  Ouvrir l'interface Streamlit.
3.  Accéder à la section de nouveau document.
4.  Choisir une image de document depuis l'ordinateur.
5.  Cliquer sur le bouton d'analyse.
6.  Attendre la réponse de l'API.
7.  Consulter les images, le texte OCR, les informations extraites et
    les indicateurs de qualité affichés.
8.  Utiliser les sections de consultation et d'export pour retrouver les
    documents et télécharger les données disponibles.

## Dépannage

### L'interface indique que l'API est indisponible

-   Vérifier que le terminal de l'API est toujours ouvert.
-   Vérifier que l'API démarre sans erreur.
-   Ouvrir `http://localhost:8000/health` dans le navigateur.
-   Vérifier l'URL de l'API configurée dans `ui/api_client.py` : elle
    doit correspondre à l'adresse et au port du serveur FastAPI.

### Le lancement de Streamlit échoue

Vérifier que l'environnement virtuel est activé et que Streamlit est
installé :

``` powershell
python -m pip show streamlit
```

Si le paquet manque et que les dépendances du projet ne l'installent pas
:

``` powershell
python -m pip install streamlit
```

### Le traitement d'un document échoue

Consulter les messages d'erreur dans le terminal où FastAPI est lancé.
Vérifier également le format de l'image et la disponibilité des
dépendances OCR et de prétraitement.

## Structure indicative du dépôt

``` text
deep_learning_project/
├── api/
│   ├── main.py
│   └── pipeline.py
├── extraction/
├── ocr/
│   ├── engine.py
│   ├── layout.py
│   ├── quality.py
│   ├── visualization.py
│   └── pipeline.py
├── preprocessing/
├── ui/
│   ├── app.py
│   └── api_client.py
├── samples/
├── .venv/
└── README.md
```

La structure exacte peut varier selon les contributions intégrées dans
le dépôt. Le dossier `.venv/` est un environnement local et ne doit
normalement pas être versionné.

## Équipe et contributions

Projet académique réalisé en équipe. Les modules sont organisés par
responsabilité : prétraitement, OCR, extraction des informations, API et
interface utilisateur.

------------------------------------------------------------------------

**Note :** ce README décrit le lancement local de l'interface et de
l'API. Les résultats visibles dépendent de la configuration du backend,
des modules intégrés et des données de test disponibles dans le dépôt.
