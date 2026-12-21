<p align="center">
  <img src="assets/logo_full.png" alt="DocuMind AI" width="220">
</p>

<h1 align="center">DocuMind AI : Interface</h1>

<p align="center">
  Plateforme de traitement intelligent de documents : déposez une facture ou un reçu,
  suivez chaque étape de l'analyse, vérifiez les informations extraites et exportez-les.
</p>

---

## Aperçu

### Dashboard
Vue d'ensemble de l'activité : indicateurs clés, documents récents, guide rapide et graphique d'activité.

![Dashboard](docs/screenshots/01-dashboard.png)

### New Scan : un workflow en 3 étapes

**1. Upload** : dépôt du document (PNG, JPG, JPEG). L'analyse démarre automatiquement.

![Upload](docs/screenshots/02-upload.png)

**2. Analysis** : le document est scanné pendant que chaque étape du traitement s'active puis se coche.

![Analysis](docs/screenshots/03-analysis.png)

**3. Results** : document et texte extrait côte à côte, champs modifiables, export CSV / TXT.

![Results](docs/screenshots/04-results.png)

**Processing Steps** : la sortie de chaque étape réalisée par le système (prétraitement, détection du texte, texte reconnu, qualité, informations extraites).

![Processing Steps](docs/screenshots/05-processing-steps1.png)
![Processing Steps](docs/screenshots/05-processing-steps2.png)
![Processing Steps](docs/screenshots/05-processing-steps3.png)
![Processing Steps](docs/screenshots/05-processing-steps4.png)

### Documents et Export

| Historique des documents | Export global |
|:---:|:---:|
| ![Documents](docs/screenshots/06-documents.png) | ![Export](docs/screenshots/07-export.png) |

> Captures réalisées avec des données de démonstration.

---

## Fonctionnalités

| Page | Contenu |
|---|---|
| **Dashboard** | Total de documents, activité du jour, confiance moyenne, état du service, documents récents, activité sur 14 jours |
| **New Scan** | Upload, analyse animée, résultats avec vues Original / Enhanced / Detected text, correction des champs, export CSV et TXT, étapes détaillées |
| **Documents** | Historique des documents traités, avec rafraîchissement |
| **Export Data** | Export CSV de l'ensemble des documents |

## Lancer l'application

L'interface Streamlit communique avec l'API FastAPI. **Les deux services
doivent fonctionner en même temps**, dans deux terminaux distincts.

### Terminal 1 : Démarrer l'API

Depuis la racine du projet, avec l'environnement virtuel activé :

```powershell
uvicorn api.main:app --port 8000 --reload
```

L'API doit être accessible sur :

- API : `http://localhost:8000`
- Documentation interactive : `http://localhost:8000/docs`
- Vérification de santé : `http://localhost:8000/health`

Attendez que le serveur indique qu'il est démarré avant de lancer
l'interface.

### Terminal 2 : Démarrer l'interface Streamlit

Ouvrez un deuxième terminal, placez-vous à nouveau dans la racine du
projet et activez le même environnement virtuel :

```powershell
cd C:\chemin\vers\deep_learning_project
.\.venv\Scripts\Activate.ps1
python -m streamlit run ui/app.py
```

Streamlit affiche une adresse locale, généralement :

```text
http://localhost:8501
```

Ouvrez cette adresse dans votre navigateur.

## Utilisation de l'interface

1. Vérifier que l'API est démarrée (le service doit apparaître **Online** dans la sidebar).
2. Ouvrir l'interface Streamlit.
3. Accéder à la section **New Scan**.
4. Choisir une image de document depuis l'ordinateur.
5. L'analyse démarre automatiquement après le dépôt du fichier
   (avec `AUTO_START_ANALYSIS = False`, cliquer sur **Analyze Document**).
6. Attendre la réponse de l'API.
7. Consulter les images, le texte OCR, les informations extraites et
   les indicateurs de qualité affichés.
8. Utiliser les sections de consultation et d'export pour retrouver les
   documents et télécharger les données disponibles.



