from flask import Flask, request, render_template
import pandas as pd
import joblib

app = Flask(__name__)

model = joblib.load("best_model.pkl")

PRETURI_MEDII = {
    0: 2108.0,  # telefoane
    1: 1168.0,  # electrocasnice
    2: 3099.0,  # laptopuri
    3: 1735.0,  # console
    4: 751.0    # audio
}

CUVINTE_SUSPECTE = ["avans", "whatsapp", "urgent", "transfer bancar", "revolut", "fara verificare"]

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods = ["POST"])
def predict():
    # preluăm datele introduse în formular
    pret = float(request.form["pret"])
    vechime_cont  = float(request.form["vechime_cont"])
    nr_imagini = float(request.form["nr_imagini"])
    categorie_cod = int(request.form["categorie_cod"])
    descriere = request.form["descriere"].lower()
    text_copiat = int(request.form.get("text_copiat", 0))

    pret_mediu_cat = PRETURI_MEDII.get(categorie_cod)
    raport_pret = round(pret/pret_mediu_cat,3)
    cont_nou = 1 if vechime_cont < 7 else 0
    cuvinte_suspecte = 1 if any(cuv in descriere for cuv in CUVINTE_SUSPECTE) else 0

    date_anunt = pd.DataFrame([{
    "pret": pret,
    "vechime_cont": vechime_cont,
    "nr_imagini": nr_imagini,
    "categorie_cod": categorie_cod,
    "raport_pret": raport_pret,
    "cont_nou": cont_nou,
    "cuvinte_suspecte": cuvinte_suspecte,
    "text_copiat": text_copiat
    }])

    predictie = int(model.predict(date_anunt)[0])
    probabilitate = round(model.predict_proba(date_anunt)[0][1] * 100, 1)

    if predictie == 1:
        verdict = f"⚠️ POSIBILĂ FRAUDĂ (Risc estimat: {probabilitate}%)"
        culoare = "red"
    else:
        verdict = f"✅ ANUNȚ NORMAL (Risc fraudă: {probabilitate}%)"
        culoare = "green"

    return render_template("index.html", prediction_text=verdict, culoare=culoare)

if __name__ == "__main__":
    app.run(debug=True)