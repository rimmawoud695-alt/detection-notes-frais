# Financial Anomaly Detection

Application Streamlit de démonstration pour analyser un fichier CSV et repérer des transactions statistiquement atypiques avec Isolation Forest.

## Lancer en local
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Publier gratuitement avec Streamlit Community Cloud
1. Créez un compte GitHub.
2. Créez un nouveau dépôt public.
3. Ajoutez `app.py` et `requirements.txt` à la racine du dépôt.
4. Ouvrez https://share.streamlit.io/ et connectez GitHub.
5. Choisissez le dépôt, la branche `main` et le fichier `app.py`.
6. Cliquez sur Deploy.

## Important
Cette version utilise Isolation Forest comme modèle intégré de départ. Elle ne reprend pas automatiquement le modèle entraîné dans votre notebook Google Colab. Pour reproduire exactement votre travail académique, il faudra ensuite remplacer ou adapter le modèle selon l'algorithme, les variables et le prétraitement réellement utilisés dans Colab.
