# projet RAG description:

Ce programme répond à des questions en s'aidant de pages Wikipédia. Il montre aussi les sources utilisées.

## Les fichiers
- ingest.py : récupère les pages, les nettoie et les découpe
- index.py : prépare la recherche
- retrieve_generate.py : cherche les passages utiles et répond aux questions

## Pour essayer le prog 
Tapez ces commandes 

1- py -m pip install -r requirements.txt
2- py ingest.py
3- py index.py
4- py retrieve_generate.py   (cette commande demande une clé Groq )