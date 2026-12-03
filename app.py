import os
import cv2
import joblib
import numpy as np
import streamlit as st
from PIL import Image

st.set_page_config(page_title="Projets Deep Learning", page_icon="🧠", layout="centered")

BASE = os.path.dirname(os.path.abspath(__file__))
M = lambda *p: os.path.join(BASE, "models", *p)


# ---------- chargement (mis en cache) ----------
@st.cache_resource
def charger_modele(chemin):
    from tensorflow.keras.models import load_model
    return load_model(chemin, compile=False)


@st.cache_resource
def charger_joblib(chemin):
    return joblib.load(chemin)


def modele_ou_stop(chemin):
    if not os.path.exists(chemin):
        st.error(f"Fichier introuvable : `{os.path.relpath(chemin, BASE)}`. "
                 "Copiez-le depuis le zip téléchargé à la fin du notebook correspondant.")
        st.stop()
    return charger_modele(chemin)


# ---------- TP1 : Bank Marketing ----------
def page_bank():
    st.header("🏦 TP1 – Bank Marketing")
    st.write("Le client va-t-il souscrire à un dépôt à terme ?")
    model = modele_ou_stop(M("tp1", "DNN_model_tuned.keras"))
    encoders = charger_joblib(M("tp1", "bank_encoders.joblib"))
    scaler = charger_joblib(M("tp1", "bank_scaler.joblib"))
    uniques = charger_joblib(M("tp1", "bank_uniques.joblib"))
    FEATURES = ['age', 'job', 'marital', 'education', 'default', 'housing', 'loan', 'contact',
                'month', 'day_of_week', 'duration', 'campaign', 'pdays', 'previous', 'poutcome']

    c1, c2 = st.columns(2)
    v = {}
    v['age'] = c1.number_input("Âge", 17, 100, 40)
    v['duration'] = c2.number_input("Durée du dernier appel (s)", 0, 5000, 200)
    v['campaign'] = c1.number_input("Nb de contacts (campagne)", 1, 60, 2)
    v['pdays'] = c2.number_input("Jours depuis dernier contact (999 = jamais)", 0, 999, 999)
    v['previous'] = c1.number_input("Nb de contacts précédents", 0, 10, 0)
    for i, col in enumerate([c for c in FEATURES if c in uniques]):
        v[col] = (c1 if i % 2 == 0 else c2).selectbox(col, uniques[col])

    if st.button("Prédire", type="primary"):
        vals = dict(v)
        for col in uniques:
            vals[col] = encoders[col].transform([vals[col]])[0]
        x = np.array([vals[c] for c in FEATURES], dtype=float).reshape(1, -1)
        proba = float(model.predict(scaler.transform(x), verbose=0)[0][0])
        if proba >= 0.5:
            st.success(f"✅ Souscrit (probabilité {proba:.1%})")
        else:
            st.warning(f"❌ Ne souscrit pas (probabilité de souscrire : {proba:.1%})")
        st.progress(min(max(proba, 0.0), 1.0))


# ---------- TP2 : Student Performance ----------
def page_student():
    st.header("🎓 TP2 – Student Performance")
    st.write("Prédiction de l'indice de performance d'un étudiant (10 à 100).")
    model = modele_ou_stop(M("tp2", "DNN_student_model.keras"))
    encoders = charger_joblib(M("tp2", "student_encoders.joblib"))
    scaler = charger_joblib(M("tp2", "student_scaler.joblib"))
    uniques = charger_joblib(M("tp2", "student_uniques.joblib"))

    c1, c2 = st.columns(2)
    heures = c1.slider("Heures d'étude", 1, 9, 5)
    notes = c2.slider("Notes précédentes", 40, 100, 70)
    extra = c1.selectbox("Activités extra-scolaires", uniques['Extracurricular Activities'])
    sommeil = c2.slider("Heures de sommeil", 4, 9, 7)
    papiers = st.slider("Sujets d'examen pratiqués", 0, 9, 4)

    if st.button("Prédire", type="primary"):
        e = encoders['Extracurricular Activities'].transform([extra])[0]
        x = np.array([heures, notes, e, sommeil, papiers], dtype=float).reshape(1, -1)
        pred = float(np.clip(model.predict(scaler.transform(x), verbose=0)[0][0], 10, 100))
        st.metric("Indice de performance prédit", f"{pred:.1f} / 100")


# ---------- TP3 : CIFAR-10 ----------
CIFAR = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
CIFAR_MODELES = {'CNN optimisé': 'cnn_cifar10_tuned.keras',
                 'VGG16': 'vgg16_cifar10_tuned.keras',
                 'DenseNet121': 'densenet121_cifar10_tuned.keras'}


def page_cifar():
    st.header("🖼️ TP3 – CIFAR-10")
    st.write("Classez une image parmi : " + ", ".join(CIFAR))
    dispo = {n: f for n, f in CIFAR_MODELES.items() if os.path.exists(M("cifar10", f))}
    if not dispo:
        st.error("Aucun modèle trouvé dans `models/cifar10/`.")
        st.stop()
    nom = st.selectbox("Modèle", list(dispo))
    model = charger_modele(M("cifar10", dispo[nom]))
    fichier = st.file_uploader("Image (jpg / png)", type=["jpg", "jpeg", "png"])
    if fichier:
        img = Image.open(fichier)
        st.image(img, width=250)
        a = np.asarray(img.convert('RGB').resize((32, 32)), dtype='float32') / 255.0
        p = model.predict(a.reshape(1, 32, 32, 3), verbose=0)[0]
        st.subheader("Top 3")
        for i in np.argsort(p)[::-1][:3]:
            st.write(f"**{CIFAR[i]}** — {p[i]:.1%}")
            st.progress(float(p[i]))


# ---------- TP4/5 : radiographies ----------
def page_radio(titre, dossier, fichier_modele, classes, avertissement):
    st.header(titre)
    st.warning(avertissement)
    model = modele_ou_stop(M(dossier, fichier_modele))
    fichier = st.file_uploader("Radiographie (jpg / png)", type=["jpg", "jpeg", "png"])
    if fichier:
        img = Image.open(fichier)
        st.image(img, width=300)
        gris = cv2.resize(np.asarray(img.convert('L')), (150, 150))
        x = gris.astype('float32') / 255.0
        x = np.repeat(x[..., None], 3, axis=-1)[None, ...]
        p = float(model.predict(x, verbose=0)[0][0])
        probas = {classes[0]: 1 - p, classes[1]: p}
        top = max(probas, key=probas.get)
        st.subheader(f"Résultat : {top} ({probas[top]:.1%})")
        for k, val in probas.items():
            st.write(k)
            st.progress(float(val))


MED = "Outil pédagogique : ne constitue pas un diagnostic médical."

PAGES = {
    "🏦 Bank Marketing": page_bank,
    "🎓 Student Performance": page_student,
    "🖼️ CIFAR-10": page_cifar,
    "🫁 Tuberculose": lambda: page_radio("🫁 Notebook 4 – Tuberculose", "tuberculose",
                                        "tuberculosis_model_tuned.keras", ['Normal', 'Tuberculosis'], MED),
    "🩻 Pneumonie": lambda: page_radio("🩻 Notebook 5 – Pneumonie", "pneumonie",
                                      "pneumonia_model_tuned.keras", ['Normal', 'Pneumonia'], MED),
}

st.sidebar.title("🧠 Projets Deep Learning")
choix = st.sidebar.radio("Navigation", list(PAGES))
PAGES[choix]()
