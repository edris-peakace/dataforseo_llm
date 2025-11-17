import json
import requests
import pandas as pd
import streamlit as st
from typing import Dict, Any, List

st.set_page_config(page_title="LLM Mentions DataForSEO by PEAKACE", layout="wide")


def call_llm_mentions_api(
    username: str,
    password: str,
    keyword: str,
    platform: str,
    min_ai_search_volume: int,
    limit: int,
    location_code: int = 2840,
    language_name: str = "English",
) -> Dict[str, Any]:
    """
    Appelle l'endpoint LLM Mentions Search Live de DataForSEO
    et renvoie la réponse JSON décodée.
    """
    url = "https://api.dataforseo.com/v3/ai_optimization/llm_mentions/search/live"

    body = [
        {
            "language_name": language_name,
            "location_code": location_code,
            "target": [
                {
                    "domain": "dataforseo.com",
                    "search_filter": "exclude",
                },
                {
                    "keyword": keyword,
                    "search_scope": ["answer"],
                },
            ],
            "platform": platform,
            "filters": [["ai_search_volume", ">", min_ai_search_volume]],
            "order_by": ["ai_search_volume,desc"],
            "offset": 0,
            "limit": limit,
        }
    ]

    response = requests.post(url, json=body, auth=(username, password))
    response.raise_for_status()
    return response.json()


def extract_items(response_json: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Extrait la liste des items (questions) depuis la réponse DataForSEO.
    """
    try:
        tasks = response_json.get("tasks", [])
        if not tasks:
            return []
        result_blocks = tasks[0].get("result", [])
        if not result_blocks:
            return []
        return result_blocks[0].get("items", [])
    except (KeyError, IndexError, TypeError):
        return []


def build_items_dataframe(items: List[Dict[str, Any]]) -> pd.DataFrame:
    """
    DataFrame synthétique des questions:
    question, ai_search_volume, nb_sources, platform, language_code.
    """
    rows = []
    for it in items:
        sources = it.get("sources", []) or []
        rows.append(
            {
                "question": it.get("question"),
                "ai_search_volume": it.get("ai_search_volume"),
                "platform": it.get("platform"),
                "language_code": it.get("language_code"),
                "sources_count": len(sources),
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def build_monthly_searches_dataframe(items: List[Dict[str, Any]]) -> pd.DataFrame:
    """
    DataFrame des monthly_searches:
    question, year, month, search_volume, year_month.
    """
    rows = []
    for it in items:
        question = it.get("question")
        monthly_searches = it.get("monthly_searches", []) or []
        for ms in monthly_searches:
            year = ms.get("year")
            month = ms.get("month")
            vol = ms.get("search_volume")
            if year is None or month is None:
                continue
            rows.append(
                {
                    "question": question,
                    "year": year,
                    "month": month,
                    "search_volume": vol,
                    "year_month": f"{year}-{month:02d}",
                }
            )
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    return df.sort_values(["year", "month"])


def build_sources_dataframe(items: List[Dict[str, Any]]) -> pd.DataFrame:
    """
    DataFrame des sources (domaines, titres, urls) par question.
    """
    rows = []
    for it in items:
        question = it.get("question")
        for s in it.get("sources", []) or []:
            rows.append(
                {
                    "question": question,
                    "domain": s.get("domain"),
                    "source_name": s.get("source_name"),
                    "title": s.get("title"),
                    "url": s.get("url"),
                    "position": s.get("position"),
                }
            )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


# Interface Streamlit
st.title("Dashboard LLM Mentions (DataForSEO)")

st.markdown(
    "Cette interface permet d'interroger l'API **LLM Mentions** de DataForSEO "
    "et de visualiser les résultats sous forme de tableaux et de graphiques."
)

with st.sidebar:
    st.header("Paramètres API")

    username = st.text_input("DataForSEO username")
    password = st.text_input("DataForSEO password", type="password")

    st.markdown("---")
    st.header("Paramètres de la requête")

    keyword = st.text_input("Mot-clé (keyword)", value="bmw")
    platform = st.selectbox(
        "Plateforme LLM",
        options=["google", "chat_gpt", "perplexity", "claude", "gemini"],
        index=0,
    )
    min_ai_volume = st.number_input(
        "Volume LLM minimum (ai_search_volume >)",
        min_value=0,
        value=1000,
        step=100,
    )
    limit = st.number_input(
        "Nombre de questions à récupérer (limit)",
        min_value=1,
        max_value=100,
        value=3,
        step=1,
    )

    st.markdown("---")
    run_button = st.button("Lancer l'analyse")


if run_button:
    if not username or not password:
        st.error("Merci de renseigner vos identifiants DataForSEO dans la sidebar.")
        st.stop()

    try:
        response_json = call_llm_mentions_api(
            username=username,
            password=password,
            keyword=keyword,
            platform=platform,
            min_ai_search_volume=min_ai_volume,
            limit=limit,
        )
    except requests.HTTPError as e:
        st.error(f"Erreur HTTP lors de l'appel API: {e}")
        st.stop()
    except Exception as e:
        st.error(f"Erreur lors de l'appel API: {e}")
        st.stop()

    st.success("Requête DataForSEO exécutée avec succès.")

    # Vue JSON brut
    st.subheader("Réponse brute JSON")
    st.json(response_json)

    # Extraction des items
    items = extract_items(response_json)
    if not items:
        st.warning("Aucun item trouvé dans la réponse.")
        st.stop()

    # DataFrames
    items_df = build_items_dataframe(items)
    monthly_df = build_monthly_searches_dataframe(items)
    sources_df = build_sources_dataframe(items)

    st.markdown("## Synthèse des questions LLM")
    st.dataframe(items_df, use_container_width=True)

    # Graphique barres: ai_search_volume par question
    if not items_df.empty:
        st.markdown("### Volume de recherche LLM par question")
        vol_chart_df = items_df.set_index("question")[["ai_search_volume"]]
        st.bar_chart(vol_chart_df)

    # Courbe temporelle: monthly_searches
    if not monthly_df.empty:
        st.markdown("### Evolution mensuelle des LLM Mentions")

        pivot_df = (
            monthly_df.pivot_table(
                index="year_month",
                columns="question",
                values="search_volume",
                aggfunc="sum",
            )
            .sort_index()
        )
        st.line_chart(pivot_df)

    # Sources
    st.markdown("## Principales sources utilisées par le LLM")
    if not sources_df.empty:
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### Détail par question")
            st.dataframe(sources_df, use_container_width=True)

        with col2:
            st.markdown("### Top domaines (occurrences)")
            top_domains = (
                sources_df["domain"]
                .value_counts()
                .rename_axis("domain")
                .reset_index(name="count")
            )
            st.dataframe(top_domains, use_container_width=True)
    else:
        st.info("Aucune source disponible dans ces résultats.")

    # Réponses complètes sous forme d'expanders
    st.markdown("## Réponses complètes des LLM")
    for it in items:
        question = it.get("question")
        answer = it.get("answer", "")
        with st.expander(f"Question: {question}"):
            st.markdown("**Réponse du LLM (texte brut)**")
            st.code(answer, language="markdown")

else:
    st.info("Configure les paramètres dans la sidebar puis clique sur 'Lancer l'analyse'.")
