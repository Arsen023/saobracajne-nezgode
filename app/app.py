"""Streamlit aplikacija: rizik od saobraćajnih nezgoda u Novom Sadu.

Pokretanje (iz korena projekta):
    .venv\\Scripts\\python -m streamlit run app\\app.py
"""

import sys
from pathlib import Path

import folium
import streamlit as st
from streamlit_folium import st_folium

# Streamlit pokreće ovaj fajl iz foldera app/, pa koren projekta dodajemo ručno,
# da bi radio uvoz Lukinog modela (model/predvidi.py).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model.predvidi import predvidi_rizik  # noqa: E402

DANI = ["ponedeljak", "utorak", "sreda", "četvrtak", "petak", "subota", "nedelja"]
# Šta korisnik vidi → šta šaljemo modelu rizika (Luka koristi imena bez kvačica).
VREMENA = {"suvo": "suvo", "kiša": "kisa", "magla": "magla", "poledica": "poledica"}
CENTAR_NOVOG_SADA = (45.2671, 19.8335)


def boja_rizika(rizik: float) -> str:
    """Zeleno ispod proseka, narandžasto do 2×, crveno od 2× naviše."""
    if rizik < 1.2:
        return "green"
    if rizik < 2.0:
        return "orange"
    return "red"


def poluprecnik(rizik: float) -> float:
    """Veći rizik → veći krug (u pikselima), ali najviše 40."""
    return min(6 + rizik * 6, 40)


st.title("Rizik od saobraćajnih nezgoda u Novom Sadu")

# Bočna traka: izbor uslova (koriste ga i mapa i AI upozorenje).
with st.sidebar:
    st.header("Uslovi")
    sat = st.slider("Sat", min_value=0, max_value=23, value=7)
    dan = st.selectbox("Dan u nedelji", options=range(7), index=4, format_func=lambda i: DANI[i])
    vreme_prikaz = st.radio("Vreme", options=list(VREMENA), index=1)

vreme = VREMENA[vreme_prikaz]  # npr. "kiša" → "kisa"

# Rizik za izabrane uslove, iz Lukinog modela.
try:
    rizici = predvidi_rizik(sat=sat, dan=dan, vreme=vreme)
except FileNotFoundError:
    st.error("Model rizika nije napravljen. U terminalu pokreni: "
             ".\\.venv\\Scripts\\python.exe -m model.treniraj")
    st.stop()  # ostatak stranice se ne crta

# ─── Mapa rizika ────────────────────────────────────────────────────────────
st.subheader(f"Mapa rizika: {DANI[dan]}, {sat} h, {vreme_prikaz}")

mapa = folium.Map(location=CENTAR_NOVOG_SADA, zoom_start=13)
for _, red in rizici.iterrows():
    folium.CircleMarker(
        location=(red["lat"], red["lon"]),
        radius=poluprecnik(red["rizik"]),
        color=boja_rizika(red["rizik"]),
        fill=True,
        fill_opacity=0.5,
        tooltip=red["naziv"],  # kad se pređe mišem
        popup=f"<b>{red['naziv']}</b><br>rizik {red['rizik']:.1f}× od proseka<br>{red['faktori']}",  # kad se klikne
    ).add_to(mapa)

st_folium(mapa, height=520, use_container_width=True, returned_objects=[])
st.caption("Veći i crveniji krug = veći rizik. Bez interneta podloga mape ostaje prazna, ali krugovi se vide.")

st.dataframe(
    rizici[["naziv", "rizik", "faktori"]].sort_values("rizik", ascending=False),
    hide_index=True,
    use_container_width=True,
)
