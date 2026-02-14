import os
from entsoe import EntsoePandasClient
from dotenv import load_dotenv

# Charger les variables du .env (remonte d'un cran si on est dans un sous-dossier)
"""
Copiez cette cellule au début de chacun de vos notebooks en cas de requête API

from dotenv import load_dotenv
import os

# On force la recherche un dossier plus haut (..)
load_dotenv("../.env") 

api_key = os.getenv("MY_LIB_API_KEY")

"""
load_dotenv()

def get_client():
    """
    Retourne une instance authentifiée du client ENTSO-E.
    Utilisable pour appeler n'importe quelle méthode du module.
    """
    api_key = os.getenv("MY_LIB_API_KEY")
    if not api_key:
        raise ValueError("Erreur : MY_LIB_API_KEY not found in .env")
    
    return EntsoePandasClient(api_key=api_key)


