import json
import time
from getpass import getpass
import os
import faiss
from sentence_transformers import SentenceTransformer
from langchain_groq import ChatGroq

with open("morceaux.json", encoding="utf-8") as f:
    morceaux = json.load(f)
index = faiss.read_index("index.faiss")
model = SentenceTransformer("intfloat/multilingual-e5-small")

os.environ["GROQ_API_KEY"] = input("Entrez votre clé Groq : ").strip()
llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)

# recuperater les k morceaux plus proches
def recuperer(question, k=3):
    vecteur = model.encode(["query: " + question], normalize_embeddings=True)
    scores, numeros = index.search(vecteur, k)
    return [morceaux[n] for n in numeros[0]]

def repondre(question):
    resultats = recuperer(question)

    # limite = 1000 mots
    contexte = ""
    sources = []
    nombre_mots = 0
    for m in resultats:
        mots = len(m["texte"].split())
        if nombre_mots + mots > 1000:
            break
        nombre_mots += mots
        sources.append(m)
        contexte += "[" + str(len(sources)) + "] " + m["titre"] + " : " + m["texte"] + "\n\n"

    prompt = """Réponds à la question en utilisant uniquement le contexte ci-dessous.
Cite les sources avec leur numéro, par exemple [1].
Si la réponse n'est pas dans le contexte, écris : Je ne sais pas.
Réponds en 3 phrases maximum.
Termine par une ligne : Confiance : élevée, moyenne ou faible.

Contexte :
""" + contexte + "Question : " + question

    reponse = llm.invoke(prompt).content
    return reponse, sources

# evaluation 
evaluation = [
    ("Qu'est-ce que l'apprentissage automatique ?",
     "Un domaine de l'IA où la machine apprend à partir de données.",
     "Apprentissage automatique"),
    ("Qu'est-ce que l'apprentissage profond ?",
     "Un apprentissage avec des réseaux de neurones à plusieurs couches.",
     "Apprentissage profond"),
    ("De quoi s'inspire un réseau de neurones artificiels ?",
     "Des neurones biologiques.",
     "Réseau de neurones artificiels"),
    ("À quoi sert le traitement automatique des langues ?",
     "À traiter le langage humain avec l'ordinateur, par exemple pour traduire.",
     "Traitement automatique des langues"),
    ("Qu'est-ce qu'un grand modèle de langage ?",
     "Un modèle de langage avec un très grand nombre de paramètres.",
     "Grand modèle de langage"),
    ("Quel est le prix d'un billet d'avion Tunis-Paris ?",
     "Je ne sais pas.",
     None)   # test
]

trouves = 0
rangs = 0
for question, reference, attendue in evaluation:
    reponse, sources = repondre(question)

    print("\nQuestion :", question)
    print("Réponse :", reponse)
    print("Référence :", reference)
    print("Source attendue :", attendue)
    print("Sources :")
    for i, m in enumerate(sources):
        print("  [" + str(i + 1) + "]", m["titre"], "-", m["url"])

    titres = [m["titre"] for m in sources]
    if attendue in titres:
        trouves += 1
        rangs += 1 / (titres.index(attendue) + 1)

    time.sleep(20)  

# mesures de recuperation 
print("\nTaux de réussite (Hit Rate) :", round(trouves / 5, 2))
print("Rang réciproque moyen (MRR) :", round(rangs / 5, 2))