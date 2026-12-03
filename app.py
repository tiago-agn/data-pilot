"""Camada 3 do Data Pilot: interface Streamlit (painel de vendas, chat com os dados e configurações).

Execução (a partir da raiz do projeto): streamlit run app.py
"""

import os
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.agent import (
    DEFAULT_SYSTEM_PROMPT,
    ask_agent,
    test_openrouter_connection,
)
from src.data_prep import load_clean_data
from src.themes import (
    apply_global_theme,
    init_theme_settings,
    render_theme_settings,
    style_plotly_figure,
)
from src.metrics import (
    calculate_average_revenue_per_customer,
    calculate_average_ticket,
    calculate_cancellation_rate,
    calculate_total_revenue,
    count_orders,
    count_unique_customers,
    filter_all_orders,
    get_cancellations_by_category,
    get_monthly_revenue_trend,
    get_revenue_by_payment_method,
    get_top_cities,
)

st.set_page_config(page_title="Data Pilot", layout="wide")

ENV_FILE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")


PAYMENT_METHOD_LABELS: dict[str, str] = {
    "boleto": "Boleto",
    "credit_card": "Cartão de Crédito",
    "debit_card": "Cartão de Débito",
    "pix": "PIX",
}


def payment_label(raw: str) -> str:
    """Converte o valor bruto de payment_method em rótulo para exibição."""
    return PAYMENT_METHOD_LABELS.get(raw, raw)


def _load_env_file(env_path: str = ENV_FILE_PATH) -> None:
    """Popula os.environ a partir do .env (formato KEY=valor), sem sobrescrever variáveis já definidas."""
    if not os.path.exists(env_path):
        return
    with open(env_path, "r", encoding="utf-8") as env_file:
        for raw_line in env_file:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


def save_api_settings_to_env(
    api_key: str,
    model: str,
    fallback_model: str,
    env_path: str = ENV_FILE_PATH,
) -> None:
    """Grava/atualiza as três variáveis OpenRouter no .env, preservando outras entradas existentes."""
    managed = {
        "OPENROUTER_API_KEY": api_key,
        "OPENROUTER_MODEL": model,
        "OPENROUTER_FALLBACK_MODEL": fallback_model,
    }

    existing_lines: list[str] = []
    if os.path.exists(env_path):
        with open(env_path, "r", encoding="utf-8") as env_file:
            existing_lines = env_file.read().splitlines()

    kept_lines: list[str] = []
    for line in existing_lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            kept_lines.append(line)
            continue
        key = stripped.split("=", 1)[0].strip()
        if key in managed:
            continue
        kept_lines.append(line)

    def _sanitize(value: str) -> str:
        return value.replace("\n", "").replace("\r", "").strip()

    new_lines = [f"{key}={_sanitize(value)}" for key, value in managed.items()]
    output = "\n".join(kept_lines + new_lines).rstrip("\n") + "\n"

    with open(env_path, "w", encoding="utf-8") as env_file:
        env_file.write(output)


def init_session_settings() -> None:
    """Inicializa as configurações, senha e navegação na sessão do Streamlit."""
    _load_env_file()

    defaults = {
        "api_key": os.getenv("OPENROUTER_API_KEY", ""),
        "model": os.getenv("OPENROUTER_MODEL", "openrouter/free"),
        "fallback_model": os.getenv(
            "OPENROUTER_FALLBACK_MODEL", "meta-llama/llama-3.3-70b-instruct:free"
        ),
        "temperature": 0.0,
        "max_tool_steps": 5,
        "system_prompt": DEFAULT_SYSTEM_PROMPT,
        "show_tool_audit": True,
        "active_page": "Painel de Vendas",
        "settings_password": "1234",  # senha inicial; vive só em st.session_state (não persiste entre sessões)
        "settings_unlocked": False,
        "chat_messages": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    init_theme_settings()


def format_currency(value: float) -> str:
    """Formata um valor em reais conforme o formato escolhido (PT-BR: R$ 1.234,56 | EN-US: R$ 1,234.56)."""
    if st.session_state.get("number_locale") == "EN-US":
        return f"R$ {value:,.2f}"
    return f"R$ {value:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def format_integer(value: int) -> str:
    """Formata um inteiro com separador de milhar conforme o formato numérico escolhido."""
    if st.session_state.get("number_locale") == "EN-US":
        return f"{value:,}"
    return f"{value:,}".replace(",", ".")


def format_percent(value: float) -> str:
    """Formata um percentual (valor já em %) com duas casas decimais conforme o formato escolhido."""
    if st.session_state.get("number_locale") == "EN-US":
        return f"{value:.2f}%"
    return f"{value:.2f}%".replace(".", ",")


@st.cache_data
def get_dataset():
    """Carrega a base limpa e o relatório de qualidade (resultado mantido em cache pelo Streamlit)."""
    return load_clean_data()


init_session_settings()
active_palette = apply_global_theme(
    st.session_state["app_theme"],
    st.session_state["color_accent"],
)
plotly_template = active_palette["plotly_template"]
df, quality_report = get_dataset()

# ---------- Navegação lateral ----------
st.sidebar.title("Data Pilot")
st.sidebar.caption("Navegação")

nav_items = [
    ("Painel de Vendas", "Painel de Vendas", ":material/insights:"),
    ("Conversar com os Dados", "Conversar com os Dados", ":material/forum:"),
    ("Configurações", "Configurações", ":material/settings:"),
]
for page_key, btn_label, icon_name in nav_items:
    is_selected = st.session_state["active_page"] == page_key
    if st.sidebar.button(
        btn_label,
        key=f"nav_btn_{page_key}",
        type="primary" if is_selected else "secondary",
        width="stretch",
        icon=icon_name,
    ):
        st.session_state["active_page"] = page_key
        st.rerun()

menu = st.session_state["active_page"]

# ---------- Página: Painel de Vendas ----------
if menu == "Painel de Vendas":
    st.sidebar.divider()
    st.sidebar.caption("Filtros do Painel")

    categories = ["Todas"] + sorted(df["category"].dropna().unique().tolist())
    selected_category = st.sidebar.selectbox("Categoria", categories)
    category_filter = None if selected_category == "Todas" else selected_category

    payment_filter = None
    selected_payment = "Todas"
    if "payment_method" in df.columns:
        raw_payment_values = sorted(df["payment_method"].dropna().unique().tolist())
        label_to_raw = {payment_label(raw): raw for raw in raw_payment_values}
        payment_options = ["Todas"] + list(label_to_raw.keys())

        selected_payment_label = st.sidebar.selectbox("Meio de Pagamento", payment_options)
        if selected_payment_label == "Todas":
            payment_filter = None
            selected_payment = "Todas"
        else:
            payment_filter = label_to_raw[selected_payment_label]
            selected_payment = payment_filter

    if category_filter is None:
        st.title("Painel de Vendas")
    else:
        st.title(f"Painel de Vendas - {category_filter}")

    # KPIs: receita, pedidos, ticket e clientes usam só pedidos concluídos;
    # a taxa de cancelamento considera todos os status.
    total_revenue = calculate_total_revenue(df, category=category_filter, payment_method=payment_filter)
    total_orders = count_orders(df, category=category_filter, payment_method=payment_filter)
    avg_ticket = calculate_average_ticket(df, category=category_filter, payment_method=payment_filter)
    unique_customers = count_unique_customers(df, category=category_filter, payment_method=payment_filter)
    cancellation_rate = calculate_cancellation_rate(df, category=category_filter, payment_method=payment_filter)
    avg_rev_customer = calculate_average_revenue_per_customer(
        df, category=category_filter, payment_method=payment_filter
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Receita Total (Concluídos)", format_currency(total_revenue))
    col2.metric("Pedidos Concluídos", format_integer(total_orders))
    col3.metric("Ticket Médio", format_currency(avg_ticket))

    col4, col5, col6 = st.columns(3)
    col4.metric("Clientes Únicos", format_integer(unique_customers))
    col5.metric("Taxa de Cancelamento", format_percent(cancellation_rate))
    col6.metric("Receita Média / Cliente", format_currency(avg_rev_customer))

    st.divider()

    accent_color = st.session_state["color_accent"]

    chart_col1, chart_col2 = st.columns([3, 2])

    with chart_col1:
        st.subheader("Receita Mensal e Tendência (Média Móvel 3M)")
        monthly_df = get_monthly_revenue_trend(
            df, category=category_filter, payment_method=payment_filter
        )
        fig_monthly = go.Figure()
        fig_monthly.add_trace(
            go.Bar(
                x=monthly_df["month"],
                y=monthly_df["revenue"],
                name="Receita Mensal",
                marker_color=accent_color,
            )
        )
        fig_monthly.add_trace(
            go.Scatter(
                x=monthly_df["month"],
                y=monthly_df["moving_avg_3m"],
                name="Média Móvel (3M)",
                mode="lines+markers",
                line=dict(color="#ff7f0e", width=2.5),
            )
        )
        fig_monthly.update_layout(
            template=plotly_template,
            xaxis_type="category",
            xaxis_title="Mês",
            yaxis_title="Receita (R$)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(t=30, b=20),
        )
        style_plotly_figure(fig_monthly, active_palette)
        st.plotly_chart(fig_monthly, width="stretch")

    with chart_col2:
        st.subheader("Top 5 Cidades por Receita")
        cities_df = get_top_cities(
            df, limit=5, category=category_filter, payment_method=payment_filter
        )
        fig_cities = px.bar(
            cities_df,
            x="revenue",
            y="city",
            orientation="h",
            labels={"revenue": "Receita (R$)", "city": "Cidade"},
            template=plotly_template,
            color_discrete_sequence=[accent_color],
        )
        fig_cities.update_layout(
            yaxis={"categoryorder": "total ascending"},
            margin=dict(t=30, b=20),
        )
        style_plotly_figure(fig_cities, active_palette)
        st.plotly_chart(fig_cities, width="stretch")

    mid_col1, mid_col2 = st.columns([3, 2])

    # Atenção: este gráfico respeita apenas o filtro de categoria (o de pagamento não se aplica).
    with mid_col1:
        st.subheader("Receita por Meio de Pagamento")
        payment_df = get_revenue_by_payment_method(df, category=category_filter)
        payment_df = payment_df.copy()
        payment_df["payment_method_label"] = payment_df["payment_method"].map(payment_label)
        fig_payment = px.bar(
            payment_df,
            x="payment_method_label",
            y="revenue",
            text="orders",
            labels={
                "payment_method_label": "Meio de Pagamento",
                "revenue": "Receita (R$)",
                "orders": "Pedidos",
            },
            template=plotly_template,
            color_discrete_sequence=[accent_color],
        )
        fig_payment.update_traces(
            texttemplate="%{text} pedidos",
            textposition="outside",
            textfont=dict(color=active_palette["text_primary"]),
        )
        fig_payment.update_layout(margin=dict(t=30, b=20))
        style_plotly_figure(fig_payment, active_palette)
        st.plotly_chart(fig_payment, width="stretch")

    # Atenção: este gráfico compara todas as categorias e ignora os filtros laterais.
    with mid_col2:
        st.subheader("Taxa de Cancelamento por Categoria")
        cancel_df = get_cancellations_by_category(df)
        fig_cancel = px.bar(
            cancel_df,
            x="category",
            y="cancellation_rate_pct",
            text="cancellation_rate_pct",
            labels={
                "category": "Categoria",
                "cancellation_rate_pct": "Cancelamento (%)",
            },
            template=plotly_template,
            color_discrete_sequence=["#d62728"],
        )
        fig_cancel.update_traces(
            texttemplate="%{text:.2f}%",
            textposition="outside",
            textfont=dict(color=active_palette["text_primary"]),
        )
        fig_cancel.update_layout(margin=dict(t=30, b=20))
        style_plotly_figure(fig_cancel, active_palette)
        st.plotly_chart(fig_cancel, width="stretch")

    st.subheader("Qualidade e Exportação")
    exp_col1, exp_col2 = st.columns([3, 2])

    with exp_col1:
        with st.expander("Relatório de Limpeza da Base", expanded=True):
            st.write(f"- **Registros brutos:** {quality_report['raw_rows']}")
            st.write(f"- **Registros válidos:** {quality_report['clean_rows']}")
            st.write(f"- **Duplicados removidos:** {quality_report['duplicates_removed']}")
            st.write(f"- **Datas inválidas removidas:** {quality_report['invalid_dates_removed']}")
            st.write(
                f"- **Receita não concluída descartada:** {format_currency(quality_report['non_completed_revenue_diff'])}"
            )

    with exp_col2:
        filtered_export_df = filter_all_orders(
            df, category=category_filter, payment_method=payment_filter
        )
        csv_bytes = filtered_export_df.to_csv(sep=";", decimal=",", index=False).encode("utf-8")
        safe_cat = selected_category.lower().replace(" ", "_")
        safe_pay = selected_payment.lower().replace(" ", "_")
        st.download_button(
            label="Baixar Recorte Atual (CSV)",
            data=csv_bytes,
            file_name=f"sales_clean_{safe_cat}_{safe_pay}.csv",
            mime="text/csv",
        )

# ---------- Página: Conversar com os Dados (agente com Function Calling) ----------
elif menu == "Conversar com os Dados":
    st.title("Conversar com os Dados")
    st.caption(
        f"Modelo configurado: `{st.session_state['model']}` | Temperatura: `{st.session_state['temperature']}`"
    )

    col_clear, _ = st.columns([1, 5])
    if col_clear.button("Limpar conversa"):
        st.session_state["chat_messages"] = []
        st.rerun()

    for msg in st.session_state["chat_messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("audit") and st.session_state["show_tool_audit"]:
                with st.expander(f"Auditoria de execução ({len(msg['audit'])} chamada(s) | modelo: {msg.get('model_used', '')})"):
                    for step in msg["audit"]:
                        st.markdown(f"**Função:** `{step['tool']}`")
                        st.json({"argumentos": step["arguments"], "retorno": step["result"]})

    if prompt := st.chat_input("Ex: Compare a receita por meio de pagamento ou o ticket médio por categoria"):
        st.session_state["chat_messages"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        api_history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state["chat_messages"][:-1]
        ]

        runtime_config = {
            "api_key": st.session_state["api_key"],
            "model": st.session_state["model"],
            "fallback_model": st.session_state["fallback_model"],
            "temperature": st.session_state["temperature"],
            "max_tool_steps": st.session_state["max_tool_steps"],
            "system_prompt": st.session_state["system_prompt"],
        }

        with st.chat_message("assistant"):
            with st.spinner("Consultando meus instrumentos internos..."):
                reply, audit_trail, used_model = ask_agent(
                    question=prompt,
                    df=df,
                    history=api_history,
                    config=runtime_config,
                )
                st.markdown(reply)
                if audit_trail and st.session_state["show_tool_audit"]:
                    with st.expander(f"Auditoria de execução ({len(audit_trail)} chamada(s) | modelo: {used_model})"):
                        for step in audit_trail:
                            st.markdown(f"**Função:** `{step['tool']}`")
                            st.json({"argumentos": step["arguments"], "retorno": step["result"]})

        st.session_state["chat_messages"].append(
            {
                "role": "assistant",
                "content": reply,
                "audit": audit_trail,
                "model_used": used_model,
            }
        )

# ---------- Página: Configurações (protegida por senha de sessão) ----------
elif menu == "Configurações":
    st.title("Configurações da Aplicação")

    if not st.session_state["settings_unlocked"]:
        st.warning("Área restrita. Digite a senha de acesso às configurações (senha inicial: `1234`).")
        with st.form("unlock_settings_form"):
            entered_password = st.text_input("Senha de Acesso", type="password")
            submitted = st.form_submit_button("Desbloquear Configurações", type="primary")
            if submitted:
                if entered_password == st.session_state["settings_password"]:
                    st.session_state["settings_unlocked"] = True
                    st.rerun()
                else:
                    st.error("Senha incorreta. Tente novamente.")
        st.stop()

    top_lock_col, _ = st.columns([2, 6])
    if top_lock_col.button("Bloquear Configurações", icon=":material/lock:"):
        st.session_state["settings_unlocked"] = False
        st.rerun()

    st.caption("Ajuste credenciais da sessão, comportamento do agente, tema global e senha de acesso.")

    tab_api, tab_agent, tab_theme, tab_security = st.tabs(
        ["Conexão e API", "Comportamento do Agente", "Tema Global", "Segurança e Senha"]
    )

    with tab_api:
        st.subheader("Credenciais OpenRouter")
        st.info(
            "Ao clicar em **Aplicar Configurações de API**, as três chaves são gravadas no arquivo `.env` "
            "na raiz do projeto - assim persistem entre reinicializações do app."
        )

        new_api_key = st.text_input(
            "OPENROUTER_API_KEY",
            value=st.session_state["api_key"],
            type="password",
            placeholder="sk-or-v1-...",
        )
        preset_models = [
            "openrouter/free",
            "meta-llama/llama-3.3-70b-instruct:free",
            "qwen/qwen-2.5-72b-instruct:free",
            "google/gemma-3-27b-it:free",
            "Outro (digitar manualmente)",
        ]
        current_model = st.session_state["model"]
        default_idx = preset_models.index(current_model) if current_model in preset_models else len(preset_models) - 1

        selected_preset = st.selectbox("Modelo Principal", preset_models, index=default_idx)
        if selected_preset == "Outro (digitar manualmente)":
            new_model = st.text_input("Identificador do Modelo no OpenRouter", value=current_model)
        else:
            new_model = selected_preset

        new_fallback = st.text_input(
            "Modelo de Fallback (usado se o principal falhar ou atingir rate limit)",
            value=st.session_state["fallback_model"],
        )

        col_save_api, col_test_api = st.columns(2)
        if col_save_api.button("Aplicar Configurações de API", type="primary"):
            st.session_state["api_key"] = new_api_key.strip()
            st.session_state["model"] = new_model.strip()
            st.session_state["fallback_model"] = new_fallback.strip()

            try:
                save_api_settings_to_env(
                    api_key=st.session_state["api_key"],
                    model=st.session_state["model"],
                    fallback_model=st.session_state["fallback_model"],
                )
                st.success("Configurações de API atualizadas e gravadas em `.env`!")
            except OSError as exc:
                st.warning(
                    "Configurações aplicadas **apenas nesta sessão**, mas houve erro ao gravar `.env`: "
                    f"`{exc}`"
                )

        if col_test_api.button("Testar Conexão"):
            with st.spinner("Testando chamada no OpenRouter..."):
                ok, status_msg = test_openrouter_connection(new_api_key.strip(), new_model.strip())
                if ok:
                    st.success(status_msg)
                else:
                    st.error(status_msg)

    with tab_agent:
        st.subheader("Parâmetros de Inferência e Ferramentas")
        new_temp = st.slider(
            "Temperatura (0.0 = máximo determinismo)",
            min_value=0.0,
            max_value=1.0,
            value=float(st.session_state["temperature"]),
            step=0.05,
        )
        new_steps = st.number_input(
            "Limite de passos encadeados de ferramentas por pergunta",
            min_value=1,
            max_value=8,
            value=int(st.session_state["max_tool_steps"]),
        )
        new_prompt = st.text_area(
            "System Prompt do Agente",
            value=st.session_state["system_prompt"],
            height=280,
        )
        new_audit = st.checkbox(
            "Exibir painel de auditoria (JSON das ferramentas executadas) no chat",
            value=bool(st.session_state["show_tool_audit"]),
        )

        col_save_agent, col_reset_agent = st.columns(2)
        if col_save_agent.button("Salvar Parâmetros do Agente", type="primary"):
            st.session_state["temperature"] = new_temp
            st.session_state["max_tool_steps"] = int(new_steps)
            st.session_state["system_prompt"] = new_prompt
            st.session_state["show_tool_audit"] = new_audit
            st.success("Parâmetros do agente atualizados!")

        if col_reset_agent.button("Restaurar Prompt Padrão"):
            st.session_state["system_prompt"] = DEFAULT_SYSTEM_PROMPT
            st.session_state["temperature"] = 0.0
            st.session_state["max_tool_steps"] = 5
            st.session_state["show_tool_audit"] = True
            st.rerun()

    with tab_theme:
        render_theme_settings()

    with tab_security:
        st.subheader("Alterar Senha das Configurações")
        with st.form("change_password_form"):
            current_pwd = st.text_input("Senha Atual", type="password")
            new_pwd = st.text_input("Nova Senha", type="password")
            confirm_pwd = st.text_input("Confirmar Nova Senha", type="password")
            save_pwd = st.form_submit_button("Alterar Senha", type="primary")

            if save_pwd:
                if current_pwd != st.session_state["settings_password"]:
                    st.error("A senha atual está incorreta.")
                elif not new_pwd:
                    st.error("A nova senha não pode estar vazia.")
                elif new_pwd != confirm_pwd:
                    st.error("A nova senha e a confirmação não coincidem.")
                else:
                    st.session_state["settings_password"] = new_pwd
                    st.success("Senha atualizada com sucesso para a sessão atual!")
                    
                    

