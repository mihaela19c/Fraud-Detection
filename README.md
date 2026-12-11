# Fraud Detection - Detectarea Anunțurilor Frauduloase

Aplicație web realizată în Python și Flask care estimează riscul ca un anunț online să fie o tentativă de fraudă, folosind un model de Machine Learning (`RandomForestClassifier`).

## Structura proiectului

- `01_date_brute.ipynb` – explorarea, curățarea datelor și crearea indicatorilor de risc
- `02_modele.ipynb` – antrenarea modelului Random Forest, evaluarea și graficele de performanță
- `date_procesate.csv` – setul de date final folosit la antrenare
- `train_model.py` – script pentru antrenarea rapidă și salvarea modelului (`best_model.pkl`)
- `best_model.pkl` – modelul salvat
- `app.py` – serverul Flask care procesează datele din formular și afișează predicția
- `templates/index.html` – interfața web a aplicației
- `requirements.txt` – librăriile necesare

## Cum funcționează

Utilizatorul introduce în interfață detaliile unui anunț (categorie, preț, vechimea contului, numărul de imagini, descrierea și dacă textul pare copiat). 

În backend (`app.py`), aplicația calculează automat câțiva indicatori suplimentari:
- `raport_pret` – raportul dintre prețul anunțului și prețul mediu al categoriei
- `cont_nou` – `1` dacă vechimea contului este sub 7 zile, altfel `0`
- `cuvinte_suspecte` – `1` dacă descrierea conține expresii de risc (ex. *avans*, *urgent*, *whatsapp*, *transfer bancar*, *revolut*, *fara verificare*)

Datele sunt trimise apoi către `best_model.pkl`, care returnează verdictul (`ANUNȚ NORMAL` sau `POSIBILĂ FRAUDĂ`) împreună cu procentul de risc estimat.

## Instalare și rulare

1. Instalează librăriile necesare:
```bash
pip install -r requirements.txt