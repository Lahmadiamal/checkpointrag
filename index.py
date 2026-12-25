import json
import faiss
from sentence_transformers import SentenceTransformer

with open("morceaux.json", encoding="utf-8") as f:
    morceaux = json.load(f)


model = SentenceTransformer("intfloat/multilingual-e5-small")

textes = ["passage: " + m["texte"] for m in morceaux]
embeddings = model.encode(textes, normalize_embeddings=True)

index = faiss.IndexFlatIP(embeddings.shape[1])   
index.add(embeddings)
faiss.write_index(index, "index.faiss")          
print("Vecteurs dans l'index :", index.ntotal)

# validation 
for question in ["Qu'est-ce qu'un réseau de neurones ?", "traduction automatique"]:
    vecteur = model.encode(["query: " + question], normalize_embeddings=True)
    scores, numeros = index.search(vecteur, 3)
    print("\nRequête :", question)
    for score, n in zip(scores[0], numeros[0]):
        print("-", morceaux[n]["titre"], "(score :", round(float(score), 2), ")")