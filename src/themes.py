"""Gerenciamento de temas e preferências visuais da aplicação Data Pilot."""

import streamlit as st


APP_THEMES: dict[str, dict] = {
    "Light": {
        "bg_main": "#f8fafc",
        "bg_sidebar": "#ffffff",
        "bg_card": "#ffffff",
        "bg_input": "#ffffff",
        "text_primary": "#0f172a",
        "text_secondary": "#475569",
        "border_color": "rgba(15, 23, 42, 0.08)",
        "btn_bg": "#f1f5f9",
        "btn_hover": "#e2e8f0",
        "btn_text": "#0f172a",
        "sidebar_btn_bg": "transparent",
        "sidebar_btn_hover": "rgba(15, 23, 42, 0.05)",
        "grid_color": "rgba(15, 23, 42, 0.06)",
        "plotly_template": "plotly_white",
        "card_shadow": "0 1px 2px rgba(15, 23, 42, 0.04), 0 1px 3px rgba(15, 23, 42, 0.06)",
        "chart_shadow": "0 1px 2px rgba(15, 23, 42, 0.04)",
        "sidebar_shadow": "1px 0 0 rgba(15, 23, 42, 0.06)",
    },
    "Dark": {
        "bg_main": "#0b1120",
        "bg_sidebar": "#0f172a",
        "bg_card": "#131c31",
        "bg_input": "#0f172a",
        "text_primary": "#f8fafc",
        "text_secondary": "#cbd5e1",
        "border_color": "rgba(148, 163, 184, 0.10)",
        "btn_bg": "rgba(148, 163, 184, 0.08)",
        "btn_hover": "rgba(148, 163, 184, 0.16)",
        "btn_text": "#f8fafc",
        "sidebar_btn_bg": "transparent",
        "sidebar_btn_hover": "rgba(148, 163, 184, 0.10)",
        "grid_color": "rgba(248, 250, 252, 0.08)",
        "plotly_template": "plotly_dark",
        "card_shadow": "0 1px 2px rgba(0, 0, 0, 0.25)",
        "chart_shadow": "0 1px 2px rgba(0, 0, 0, 0.25)",
        "sidebar_shadow": "1px 0 0 rgba(148, 163, 184, 0.06)",
    },
    "Slate": {
        "bg_main": "#eef2f6",
        "bg_sidebar": "#1e293b",
        "bg_card": "#ffffff",
        "bg_input": "#ffffff",
        "text_primary": "#0f172a",
        "text_secondary": "#475569",
        "border_color": "rgba(15, 23, 42, 0.08)",
        "btn_bg": "#ffffff",
        "btn_hover": "#e2e8f0",
        "btn_text": "#0f172a",
        "sidebar_btn_bg": "transparent",
        "sidebar_btn_hover": "rgba(148, 163, 184, 0.12)",
        "grid_color": "rgba(15, 23, 42, 0.06)",
        "plotly_template": "plotly_white",
        "card_shadow": "0 1px 2px rgba(15, 23, 42, 0.04), 0 1px 3px rgba(15, 23, 42, 0.06)",
        "chart_shadow": "0 1px 2px rgba(15, 23, 42, 0.04)",
        "sidebar_shadow": "1px 0 0 rgba(0, 0, 0, 0.15)",
    },
}


def contrast_ratio(foreground: str, background: str) -> float:
    """Calcula a razão de contraste WCAG (de 1:1 a 21:1) entre duas cores hexadecimais (#rgb ou #rrggbb)."""

    def luminance(color: str) -> float:
        value = color.lstrip("#")
        if len(value) == 3:
            value = "".join(ch * 2 for ch in value)
        channels = []
        for start in (0, 2, 4):
            channel = int(value[start:start + 2], 16) / 255
            channels.append(channel / 12.92 if channel <= 0.03928 else ((channel + 0.055) / 1.055) ** 2.4)
        red, green, blue = channels
        return 0.2126 * red + 0.7152 * green + 0.0722 * blue

    lighter, darker = sorted((luminance(foreground), luminance(background)), reverse=True)
    return (lighter + 0.05) / (darker + 0.05)


def readable_text_color(background: str, preferred: str, minimum: float = 4.5) -> str:
    """Devolve `preferred` se tiver contraste suficiente sobre `background`; senão, o escuro ou o claro de maior contraste."""
    if contrast_ratio(preferred, background) >= minimum:
        return preferred
    return max(("#0f172a", "#f8fafc"), key=lambda candidate: contrast_ratio(candidate, background))


def init_theme_settings() -> None:
    """Inicializa as preferências visuais na sessão do Streamlit."""
    defaults = {
        "app_theme": "Slate",
        "color_accent": "#1f77b4",
        "number_locale": "PT-BR",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def apply_global_theme(theme_name: str, accent_color: str) -> dict:
    """Aplica o tema visual com contornos discretos, sombras suaves e wrappers transparentes."""
    palette = APP_THEMES.get(theme_name, APP_THEMES["Slate"])
    is_dark_sidebar = theme_name in ("Dark", "Slate")
    sidebar_text = "#f8fafc" if is_dark_sidebar else palette["text_primary"]
    # Texto e placeholder dos campos/selects: garantidos com contraste mínimo de 4,5:1 sobre bg_input,
    # mesmo que a paleta ou a regra genérica da barra lateral (texto claro) sugiram outra cor.
    input_text = readable_text_color(palette["bg_input"], palette["text_primary"])
    input_placeholder = readable_text_color(palette["bg_input"], palette["text_secondary"])

    css = f"""
    <style>
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
            background-color: {palette["bg_main"]} !important;
            color: {palette["text_primary"]} !important;
        }}
        header[data-testid="stHeader"] {{
            background-color: {palette["bg_main"]} !important;
            border-bottom: none !important;
        }}
        [data-testid="stBottom"], [data-testid="stBottom"] > div {{
            background-color: {palette["bg_main"]} !important;
        }}
        .stApp p, .stApp label, .stApp span, .stApp li, .stApp .stMarkdown,
        .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp .stCaption,
        div[data-testid="stMetricValue"], div[data-testid="stMetricLabel"] {{
            color: {palette["text_primary"]} !important;
        }}
        section[data-testid="stSidebar"] {{
            background-color: {palette["bg_sidebar"]} !important;
            border-right: none !important;
            box-shadow: {palette["sidebar_shadow"]} !important;
        }}
        section[data-testid="stSidebar"] * {{
            color: {sidebar_text} !important;
        }}
        section[data-testid="stSidebar"] .stButton > button {{
            width: 100%;
            text-align: left;
            justify-content: flex-start;
            background-color: {palette["sidebar_btn_bg"]} !important;
            color: {sidebar_text} !important;
            border: 1px solid transparent !important;
            border-radius: 8px;
            padding: 0.55rem 0.85rem;
            font-weight: 500;
            transition: background-color 0.15s ease, color 0.15s ease;
            box-shadow: none !important;
        }}
        section[data-testid="stSidebar"] .stButton > button > div,
        section[data-testid="stSidebar"] .stButton > button > div > span,
        section[data-testid="stSidebar"] .stButton > button p {{
            justify-content: flex-start !important;
            text-align: left !important;
        }}
        section[data-testid="stSidebar"] .stButton > button:hover {{
            background-color: {palette["sidebar_btn_hover"]} !important;
            border-color: transparent !important;
        }}
        section[data-testid="stSidebar"] .stButton > button[kind="primary"] {{
            background-color: {accent_color} !important;
            color: #ffffff !important;
            border-color: {accent_color} !important;
            font-weight: 600;
        }}
        section[data-testid="stSidebar"] .stButton > button[kind="primary"] * {{
            color: #ffffff !important;
        }}
        .stMain .stButton > button,
        .stMain .stDownloadButton > button,
        .stMain .stFormSubmitButton > button,
        div[data-testid="stForm"] button {{
            background-color: {palette["btn_bg"]} !important;
            color: {palette["btn_text"]} !important;
            border: 1px solid {palette["border_color"]} !important;
            border-radius: 8px !important;
            font-weight: 500 !important;
            transition: background-color 0.15s ease, border-color 0.15s ease;
            box-shadow: none !important;
        }}
        .stMain .stButton > button *,
        .stMain .stDownloadButton > button *,
        .stMain .stFormSubmitButton > button *,
        div[data-testid="stForm"] button * {{
            color: {palette["btn_text"]} !important;
        }}
        .stMain .stButton > button:hover,
        .stMain .stDownloadButton > button:hover,
        .stMain .stFormSubmitButton > button:hover,
        div[data-testid="stForm"] button:hover {{
            background-color: {palette["btn_hover"]} !important;
            border-color: {accent_color} !important;
            color: {palette["btn_text"]} !important;
        }}
        .stMain .stButton > button[kind="primary"],
        .stMain .stDownloadButton > button[kind="primary"],
        .stMain .stFormSubmitButton > button[kind="primary"],
        div[data-testid="stForm"] button[kind="primary"] {{
            background-color: {accent_color} !important;
            color: #ffffff !important;
            border-color: {accent_color} !important;
            font-weight: 600 !important;
        }}
        .stMain .stButton > button[kind="primary"] *,
        .stMain .stDownloadButton > button[kind="primary"] *,
        .stMain .stFormSubmitButton > button[kind="primary"] *,
        div[data-testid="stForm"] button[kind="primary"] * {{
            color: #ffffff !important;
        }}
        div[data-testid="stMetric"],
        div[data-testid="stExpander"],
        div[data-testid="stForm"],
        div[data-testid="stChatMessage"] {{
            background-color: {palette["bg_card"]} !important;
            border: none !important;
            border-radius: 12px !important;
            box-shadow: {palette["card_shadow"]} !important;
        }}
        div[data-testid="stMetric"] {{
            padding: 0.85rem 1rem !important;
        }}
        div[data-testid="stExpander"] details,
        div[data-testid="stExpander"] summary,
        div[data-testid="stExpander"] > div {{
            background-color: transparent !important;
            color: {palette["text_primary"]} !important;
            border: none !important;
        }}
        div[data-testid="stChatMessage"] {{
            padding: 0.5rem 0.75rem !important;
        }}
        div[data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: transparent !important;
            border: none !important;
            box-shadow: none !important;
        }}
        div[data-testid="stPlotlyChart"] {{
            background-color: {palette["bg_card"]} !important;
            border: none !important;
            border-radius: 12px !important;
            padding: 0.25rem !important;
            box-shadow: {palette["chart_shadow"]} !important;
        }}
        .stTextInput input,
        .stNumberInput input,
        .stTextArea textarea,
        div[data-baseweb="select"] > div,
        div[data-baseweb="base-input"],
        div[data-testid="stChatInput"] textarea,
        div[data-testid="stChatInput"] > div {{
            background-color: {palette["bg_input"]} !important;
            color: {input_text} !important;
            border-color: {palette["border_color"]} !important;
            box-shadow: none !important;
        }}
        div[data-testid="stTextInputRootElement"],
        div[data-testid="stNumberInputContainer"] {{
            background-color: {palette["bg_input"]} !important;
            border-color: {palette["border_color"]} !important;
        }}
        .stNumberInput button,
        .stTextInput button {{
            background-color: {palette["btn_bg"]} !important;
            color: {palette["btn_text"]} !important;
            border-color: {palette["border_color"]} !important;
        }}
        section[data-testid="stSidebar"] div[data-baseweb="select"] * {{
            color: {input_text} !important;
        }}
        section[data-testid="stSidebar"] div[data-baseweb="select"] svg,
        section[data-testid="stSidebar"] div[data-baseweb="select"] svg * {{
            fill: {input_text} !important;
        }}
        /* Selectbox das versões recentes do Streamlit (React Aria): o fundo fica em role="group" e o
           texto em um input role="combobox"; sem isto herdam o texto claro da barra lateral. */
        div[data-testid="stSelectbox"] [role="group"] {{
            background-color: {palette["bg_input"]} !important;
            border-color: {palette["border_color"]} !important;
            box-shadow: none !important;
        }}
        div[data-testid="stSelectbox"] input,
        div[data-testid="stSelectbox"] [role="combobox"] {{
            color: {input_text} !important;
            caret-color: {input_text} !important;
            background-color: transparent !important;
        }}
        div[data-testid="stSelectbox"] button,
        div[data-testid="stSelectbox"] svg,
        div[data-testid="stSelectbox"] svg * {{
            color: {input_text} !important;
        }}
        div[data-testid="stSelectbox"] svg {{
            fill: currentColor !important;
        }}
        /* Lista aberta do select (portal fora da barra lateral; ul nas versões antigas, div nas recentes). */
        [data-testid="stSelectboxVirtualDropdown"],
        div[data-baseweb="popover"]:has([data-testid="stSelectboxVirtualDropdown"]),
        div[data-baseweb="popover"]:has([data-testid="stSelectboxVirtualDropdown"]) > div {{
            background-color: {palette["bg_input"]} !important;
        }}
        [data-testid="stSelectboxVirtualDropdown"] {{
            border: 1px solid {palette["border_color"]} !important;
        }}
        [data-testid="stSelectboxVirtualDropdown"] * {{
            color: {input_text} !important;
        }}
        [data-testid="stSelectboxVirtualDropdown"] li,
        [data-testid="stSelectboxVirtualDropdown"] [role="option"] {{
            background-color: transparent !important;
        }}
        [data-testid="stSelectboxVirtualDropdown"] li:hover,
        [data-testid="stSelectboxVirtualDropdown"] li[aria-selected="true"],
        [data-testid="stSelectboxVirtualDropdown"] [role="option"]:hover,
        [data-testid="stSelectboxVirtualDropdown"] [role="option"][aria-selected="true"] {{
            background-color: {palette["btn_hover"]} !important;
        }}
        .stTextInput input::placeholder,
        .stNumberInput input::placeholder,
        .stTextArea textarea::placeholder,
        div[data-testid="stSelectbox"] input::placeholder,
        div[data-testid="stChatInput"] textarea::placeholder {{
            color: {input_placeholder} !important;
            opacity: 1 !important;
        }}
        button[data-baseweb="tab"] {{
            background-color: transparent !important;
            color: {palette["text_secondary"]} !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: {accent_color} !important;
            border-bottom-color: {accent_color} !important;
        }}
        div[data-testid="stAlert"] {{
            background-color: {palette["bg_card"]} !important;
            border: 1px solid {palette["border_color"]} !important;
            border-radius: 10px !important;
            color: {palette["text_primary"]} !important;
            box-shadow: none !important;
        }}
        div[data-testid="stAlertContainer"] {{
            background-color: {palette["bg_card"]} !important;
            color: {palette["text_primary"]} !important;
        }}
        hr {{
            border-color: {palette["border_color"]} !important;
        }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)
    return palette


def style_plotly_figure(fig, palette: dict):
    """Sincroniza o fundo, fontes e grades dos gráficos Plotly com o tema ativo."""
    fig.update_layout(
        template=palette["plotly_template"],
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=palette["text_primary"]),
        legend=dict(font=dict(color=palette["text_primary"])),
    )
    fig.update_xaxes(
        gridcolor=palette["grid_color"],
        zerolinecolor=palette["border_color"],
        tickfont=dict(color=palette["text_primary"]),
        title_font=dict(color=palette["text_primary"]),
    )
    fig.update_yaxes(
        gridcolor=palette["grid_color"],
        zerolinecolor=palette["border_color"],
        tickfont=dict(color=palette["text_primary"]),
        title_font=dict(color=palette["text_primary"]),
    )
    return fig


def render_theme_settings() -> None:
    """Renderiza na aba de Configurações os controles de tema, cor de destaque e formato numérico."""
    st.subheader("Tema da Aplicação Inteira e Formatação")
    theme_names = list(APP_THEMES.keys())
    new_app_theme = st.selectbox(
        "Tema Global da Aplicação",
        theme_names,
        index=theme_names.index(st.session_state["app_theme"]),
    )
    new_color = st.color_picker(
        "Cor Principal / Destaque",
        value=st.session_state["color_accent"],
    )
    new_locale = st.radio(
        "Formato Numérico e Monetário",
        ["PT-BR", "EN-US"],
        index=0 if st.session_state["number_locale"] == "PT-BR" else 1,
        horizontal=True,
    )

    if st.button("Aplicar Tema e Preferências", type="primary"):
        st.session_state["app_theme"] = new_app_theme
        st.session_state["color_accent"] = new_color
        st.session_state["number_locale"] = new_locale
        st.rerun()



