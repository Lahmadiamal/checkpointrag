import json
import re
from datetime import date
import requests
from langchain_text_splitters import RecursiveCharacterTextSplitter

# base = des pages web de Wikipedia
titres = [
    "Intelligence artificielle",
    "Apprentissage automatique",
    "Apprentissage profond",
    "Réseau de neurones artificiels",
    "Traitement automatique des langues",
    "Grand modèle de langage"
]

def telecharger(titre):
    parametres = {"action": "query", "format": "json", "prop": "extracts",
                  "explaintext": 1, "redirects": 1, "titles": titre}
    entete = {"User-Agent": "checkpoint-rag"}
    reponse = requests.get("https://fr.wikipedia.org/w/api.php",
                           params=parametres, headers=entete, timeout=10)
    page = list(reponse.json()["query"]["pages"].values())[0]
    return page["extract"]

def nettoyer(texte):
    texte = re.sub(r"=+.*?=+", " ", texte)   # enlever les titres == ... ==
    texte = re.sub(r"\s+", " ", texte)       # enlever les espaces en trop
    return texte.strip()

# morceaux de 300 mots avec un chevauchement de 50 mots
decoupeur = RecursiveCharacterTextSplitter(
    chunk_size=300, chunk_overlap=50,
    length_function=lambda t: len(t.split()))

morceaux = []
for titre in titres:
    texte = nettoyer(telecharger(titre))
    for partie in decoupeur.split_text(texte):
        morceaux.append({
            "texte": partie,
            "source": "Wikipédia",
            "titre": titre,
            "url": "https://fr.wikipedia.org/wiki/" + titre.replace(" ", "_"),
            "date": str(date.today())   # date de collecte
        })
    print(titre, ": ok")

with open("morceaux.json", "w", encoding="utf-8") as f:
    json.dump(morceaux, f, ensure_ascii=False, indent=2)

print("Nombre de morceaux :", len(morceaux))