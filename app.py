"""Interfejs systemu ekspertowego „Co zrobić w wolnym czasie?” (spotkanie 3). Uruchom: python -m streamlit run app.py"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "se"))
from silnik import coto, wczytaj_baze, wnioskuj_w_przod, wyjasnij_jak  # noqa: E402
from weryfikacja import weryfikuj  # noqa: E402

PLIK_BAZY = Path(__file__).parent / "wiedza" / "moja_dziedzina.json"  # TODO 1: własna baza
baza = wczytaj_baze(PLIK_BAZY)

st.set_page_config(page_title=baza["nazwa"])
st.title(baza["nazwa"])

with st.sidebar:
    st.header("Weryfikacja bazy wiedzy")
    raport = weryfikuj(baza)
    if not raport:
        st.success("Nie wykryto problemów.")
    for poziom, komunikat in raport:
        (st.error if poziom == "BŁĄD" else st.warning)(komunikat)

with st.form("konsultacja"):
    fakty = {}
    for nazwa, opis in baza["atrybuty"].items():
        if opis["typ"] == "liczba":
            lo, hi = opis.get("zakres", [-100, 100])
            # krok 0,5, żeby dało się wybrać np. 1,5 h albo granicę 0,5 h z reguły R4
            fakty[nazwa] = st.slider(opis["pytanie"], float(lo), float(hi), float((lo + hi) // 2), step=0.5)
        elif opis["typ"] == "wybor":  # TODO 2
            fakty[nazwa] = st.radio(opis["pytanie"], opis["wartosci"], horizontal=True)
    wyslano = st.form_submit_button("Doradź")

if wyslano:
    wynik, slad = wnioskuj_w_przod(baza, fakty)
    cel = wynik.get(baza["cel"])
    # TODO 3: brak reguły -> st.error, w przeciwnym razie wynik i opis „co to?”
    if cel is None:
        st.error("Brak rekomendacji: żadna reguła w bazie nie pasuje do podanych danych "
                 "(np. mniej niż 0,5 h wolnego czasu).")
    else:
        st.success(f"Polecam: **{cel}**")
        opis_coto = coto(baza, slad)
        if opis_coto:
            st.info(f"Co to jest? {opis_coto}")
    # TODO 4: wyjaśnienie „jak?”
    with st.expander("Jak do tego doszedłem?"):
        if slad:
            for krok in wyjasnij_jak(baza, slad):
                st.text(krok)
            st.caption("Ślad: " + " → ".join(slad))
        else:
            st.write("Żadna reguła nie odpaliła.")
