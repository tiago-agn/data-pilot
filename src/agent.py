"""Camada 4 do Data Pilot: agente conversacional com Function Calling via OpenRouter.

O Python calcula as métricas (`src.metrics`); o LLM apenas escolhe as ferramentas e explica o
resultado. Este módulo reúne o system prompt padrão, os schemas das 13 ferramentas (10
analíticas + 3 de introspecção), o parser de tool calls emitidos como texto por alguns modelos
gratuitos, a execução das ferramentas e o laço `ask_agent`, com retry/backoff e fallback de
modelo.
"""

import difflib
import json
import os
import re
import time
import unicodedata
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from src.metrics import (
    calculate_average_revenue_per_customer,
    calculate_average_ticket,
    calculate_cancellation_rate,
    calculate_total_revenue,
    count_orders,
    count_unique_customers,
    get_cancellations_by_category,
    get_monthly_revenue_trend,
    get_revenue_by_payment_method,
    get_top_cities,
)

load_dotenv()

DEFAULT_SYSTEM_PROMPT = """Você é o Data Pilot, um analista de dados de vendas objetivo, didático e preciso.

## Ferramentas de introspecção

Você tem três ferramentas para descobrir o que existe no dataset - use-as ANTES de inventar qualquer hipótese:

- `describe_dataset()` - visão geral: total de linhas, colunas com tipos, contagem de nulos, número de distintos por coluna categórica e período coberto (mín/máx de datas).
- `list_distinct_values(column)` - valores únicos de uma coluna categórica (category, payment_method, city, regiao, faixa_etaria, status). NÃO use em colunas de ID (customer_id, order_id).
- `resolve_value(column, term)` - resolve um termo do usuário (qualquer idioma, com acentos/caixa/espaçamento inconsistentes) ao valor canônico da coluna. Retorna `matched` (ou null) e candidatos ranqueados com scores.

## Estratégia antes de filtrar

As ferramentas analíticas só retornam dados quando `category` e `payment_method` são **exatamente** um valor existente no dataset. Antes de chamar qualquer ferramenta com esses filtros:

1. Se você ainda não conhece os valores válidos na conversa atual, chame `list_distinct_values(column)` primeiro.
2. Traduza mentalmente o termo do usuário para o vocabulário técnico que você viu na lista. Ex.: se o usuário disse "electronics" e a lista contém "Compras", o valor canônico é "Compras". Se disse "cartão de crédito" e a lista contém "credit_card", o valor canônico é "credit_card".
3. Se tiver um candidato concreto, use `resolve_value(column, candidato)` para confirmar antes de filtrar.
4. Se `resolve_value` devolver `matched: null`, NÃO invente nem chame ferramenta analítica com valor inventado. Responda listando os valores válidos e perguntando qual o usuário deseja consultar.
5. Se já conhece os valores válidos por uma chamada anterior na mesma conversa, pode reutilizá-los diretamente sem repetir a consulta.
6. Se uma ferramenta analítica retornar resultado vazio, suspeite do filtro antes de concluir que não há dados: chame `list_distinct_values` para conferir e tente `resolve_value` com o termo original.

## Regras gerais

1. NUNCA invente, estime ou calcule números por conta própria. Use exclusivamente as ferramentas fornecidas.
2. Responda em português claro, formatando valores monetários no padrão brasileiro (R$ 1.234,56) e percentuais com duas casas decimais.
3. Se precisar comparar categorias, meios de pagamento ou períodos, chame as ferramentas necessárias antes de responder.
4. Se a pergunta estiver fora do escopo das ferramentas disponíveis, informe claramente quais métricas você consegue consultar.
"""

# ---------------------------------------------------------------------------
# Ferramentas de introspecção
# ---------------------------------------------------------------------------


def _normalize_term(text) -> str:
    """Remove acentos, normaliza caixa e espaços - para comparação de termos."""
    if text is None:
        return ""
    decomposed = unicodedata.normalize("NFD", str(text))
    without_accents = "".join(c for c in decomposed if unicodedata.category(c) != "Mn")
    return without_accents.strip().lower()


def _tokenize(text: str) -> list[str]:
    """Quebra em tokens alfanuméricos - 'credit_card' e 'credit card' viram ['credit','card']."""
    norm = _normalize_term(text)
    for sep in ["_", "-", "/", ".", ","]:
        norm = norm.replace(sep, " ")
    return [tok for tok in norm.split() if tok]


def _score_term(query: str, candidate: str) -> float:
    """Score 0..1 entre o termo do usuário e um valor canônico."""
    q_norm = _normalize_term(query)
    c_norm = _normalize_term(candidate)
    if not q_norm or not c_norm:
        return 0.0
    if q_norm == c_norm:
        return 1.0
    if q_norm in c_norm or c_norm in q_norm:
        return 0.9
    q_tokens = set(_tokenize(query))
    c_tokens = set(_tokenize(candidate))
    if q_tokens and c_tokens:
        jaccard = len(q_tokens & c_tokens) / len(q_tokens | c_tokens)
        if jaccard >= 0.9:
            return 0.85 + 0.1 * jaccard
    return difflib.SequenceMatcher(None, q_norm, c_norm).ratio()


def _tool_describe_dataset(df: pd.DataFrame) -> dict:
    """Visão geral do dataset: colunas, tipos, nulos, distintos e período."""
    columns_info: dict[str, dict] = {}
    for col in df.columns:
        series = df[col]
        info: dict = {
            "dtype": str(series.dtype),
            "non_null": int(series.notna().sum()),
            "null": int(series.isna().sum()),
        }
        is_categorical = series.dtype.kind in "OUSb" or str(series.dtype) == "category"
        if is_categorical:
            info["distinct_count"] = int(series.dropna().nunique())
            sample = sorted({str(v) for v in series.dropna().unique()})[:5]
            info["sample_values"] = sample
        if col == "date" or series.dtype.kind == "M":
            try:
                dates = pd.to_datetime(series, errors="coerce").dropna()
                if not dates.empty:
                    info["min_date"] = str(dates.min().date())
                    info["max_date"] = str(dates.max().date())
            except Exception:
                pass
        columns_info[col] = info
    return {"rows": int(len(df)), "columns": columns_info}


def _tool_list_distinct_values(df: pd.DataFrame, column: str, limit: int = 200) -> dict:
    """Valores únicos de uma coluna categórica - para descobrir o que é válido."""
    if column not in df.columns:
        return {
            "error": f"Coluna '{column}' não existe.",
            "available_columns": list(df.columns),
        }
    values = sorted({str(v) for v in df[column].dropna().unique()})
    return {
        "column": column,
        "count": len(values),
        "values": values[:limit],
        "truncated": len(values) > limit,
    }


def _tool_resolve_value(df: pd.DataFrame, column: str, term: str) -> dict:
    """Resolve um termo livre ao valor canônico mais próximo da coluna."""
    if column not in df.columns:
        return {
            "error": f"Coluna '{column}' não existe.",
            "available_columns": list(df.columns),
        }
    values = sorted({str(v) for v in df[column].dropna().unique()})
    if not values:
        return {"column": column, "term": term, "matched": None, "confidence": 0.0, "candidates": []}
    scored = [(_score_term(term, v), v) for v in values]
    scored.sort(key=lambda x: (-x[0], x[1]))
    top_score, top_value = scored[0]
    THRESHOLD = 0.6
    matched = top_value if top_score >= THRESHOLD else None
    return {
        "column": column,
        "term": term,
        "matched": matched,
        "confidence": round(top_score, 3),
        "candidates": [{"value": v, "score": round(s, 3)} for s, v in scored[:5]],
    }


# ---------------------------------------------------------------------------
# Parser de tool calls emitidos como TEXTO
#
# Modelos gratuitos às vezes emitem tool calls como texto em vez de usar o
# protocolo estruturado do OpenAI/OpenRouter. Formatos conhecidos:
#
#   Formato A (estilo Llama 3.1/3.2):
#       <tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>
#
#   Formato B (estilo Hermes/Qwen):
#       <tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value></tool_call>
#
# O parser é tolerante a variações: aceita múltiplos <function> por bloco,
# múltiplos pares arg_key/arg_value por bloco e espaços extras.
# ---------------------------------------------------------------------------

_TOOL_CALL_BLOCK = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_FUNCTION_DECL = re.compile(r"<function\s*=\s*([A-Za-z_]\w*)\s*>", re.DOTALL)
_PARAM_BLOCK = re.compile(r"<parameter\s*=\s*([A-Za-z_]\w*)\s*>(.*?)</parameter>", re.DOTALL)
_ARG_KEY_VALUE = re.compile(
    r"<arg_key>\s*(.*?)\s*</arg_key>\s*<arg_value>\s*(.*?)\s*</arg_value>",
    re.DOTALL,
)
_LEADING_NAME = re.compile(r"^\s*([A-Za-z_]\w*)\b", re.DOTALL)

# Marcadores que NUNCA devem chegar ao usuário. Se restar algum após o
# strip, tratamos como "resposta malformada" e não devolvemos.
_LEAK_MARKERS = (
    "<tool_call>",
    "</tool_call>",
    "<function=",
    "<parameter=",
    "<arg_key>",
    "<arg_value>",
)


def _contains_tool_markup(text: str) -> bool:
    """Detecta se ainda há marcação de ferramenta no texto (vazamento)."""
    if not text:
        return False
    return any(marker in text for marker in _LEAK_MARKERS)


def _parse_single_block(block: str) -> list[dict]:
    """Extrai uma ou mais chamadas de um único bloco <tool_call>...</tool_call>."""
    calls: list[dict] = []

    # ---- Formato A: <function=NAME> <parameter=K>V</parameter> ... ----
    fn_matches = list(_FUNCTION_DECL.finditer(block))
    if fn_matches:
        for idx, fn in enumerate(fn_matches):
            fn_name = fn.group(1)
            start = fn.end()
            end = fn_matches[idx + 1].start() if idx + 1 < len(fn_matches) else len(block)
            inner = block[start:end]
            if "</function>" in inner:
                inner = inner.split("</function>", 1)[0]
            args = {m.group(1): m.group(2).strip() for m in _PARAM_BLOCK.finditer(inner)}
            calls.append({"name": fn_name, "arguments": args})
        return calls

    # ---- Formato B: NAME <arg_key>K</arg_key><arg_value>V</arg_value> ... ----
    name_match = _LEADING_NAME.match(block)
    if name_match:
        fn_name = name_match.group(1)
        rest = block[name_match.end():]
        args = {
            m.group(1).strip(): m.group(2).strip() for m in _ARG_KEY_VALUE.finditer(rest)
        }
        calls.append({"name": fn_name, "arguments": args})

    return calls


def _parse_text_tool_calls(content: str) -> list[dict]:
    """Extrai todas as tool calls textuais de uma resposta do modelo."""
    if not content or "<tool_call>" not in content:
        return []
    all_calls: list[dict] = []
    for block_match in _TOOL_CALL_BLOCK.finditer(content):
        all_calls.extend(_parse_single_block(block_match.group(1)))
    return all_calls


def _strip_text_tool_calls(content: str) -> str:
    """Remove blocos <tool_call>...</tool_call> remanescentes."""
    if not content:
        return ""
    return _TOOL_CALL_BLOCK.sub("", content).strip()


# ---------------------------------------------------------------------------
# Schemas das ferramentas
# ---------------------------------------------------------------------------

INTROSPECTION_TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "describe_dataset",
            "description": (
                "Visão geral do dataset: linhas, colunas, tipos, nulos, distintos por "
                "coluna categórica, amostra de valores e período coberto (mín/máx de datas). "
                "Use quando precisar entender a estrutura antes de formular filtros ou "
                "quando o usuário fizer perguntas sobre o escopo (quantas categorias, "
                "qual o período, quais colunas existem)."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_distinct_values",
            "description": (
                "Lista os valores únicos de uma coluna categórica (category, payment_method, "
                "city, regiao, faixa_etaria, status). Use para descobrir quais valores são "
                "válidos em filtros, ou quando precisar apresentar as opções ao usuário. "
                "NÃO use em colunas de ID (customer_id, order_id)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "column": {"type": "string", "description": "Nome da coluna no dataset"},
                    "limit": {
                        "type": "integer",
                        "description": "Máximo de valores retornados (padrão: 200)",
                    },
                },
                "required": ["column"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "resolve_value",
            "description": (
                "Resolve um termo do usuário (qualquer idioma, com/sem acento, snake_case, "
                "espaços) ao valor canônico mais próximo de uma coluna, usando match exato "
                "normalizado + token-based + fuzzy. Retorna 'matched' quando confidence >= 0.6, "
                "senão 'matched: null' com candidatos ranqueados. Use antes de filtrar por "
                "category ou payment_method com termos incertos."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "column": {
                        "type": "string",
                        "description": "Coluna onde buscar (ex.: category, payment_method)",
                    },
                    "term": {
                        "type": "string",
                        "description": "Termo do usuário, no idioma em que ele falou",
                    },
                },
                "required": ["column", "term"],
            },
        },
    },
]


TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "calculate_total_revenue",
            "description": "Calcula a receita total (em R$) de pedidos concluídos. Aceita filtro por categoria, meio de pagamento e período.",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {"type": "string", "description": "Categoria do produto (opcional)."},
                    "payment_method": {"type": "string", "description": "Meio de pagamento: pix, credit_card, debit_card ou boleto (opcional)."},
                    "start_date": {"type": "string", "description": "Data inicial YYYY-MM-DD (opcional)."},
                    "end_date": {"type": "string", "description": "Data final YYYY-MM-DD (opcional)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "count_orders",
            "description": "Conta a quantidade de pedidos concluídos. Aceita filtro por categoria, meio de pagamento e período.",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {"type": "string"},
                    "payment_method": {"type": "string"},
                    "start_date": {"type": "string", "description": "YYYY-MM-DD"},
                    "end_date": {"type": "string", "description": "YYYY-MM-DD"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_average_ticket",
            "description": "Calcula o ticket médio (valor médio por pedido concluído) em R$.",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {"type": "string"},
                    "payment_method": {"type": "string"},
                    "start_date": {"type": "string", "description": "YYYY-MM-DD"},
                    "end_date": {"type": "string", "description": "YYYY-MM-DD"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "count_unique_customers",
            "description": "Conta clientes únicos que possuem pedidos concluídos.",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {"type": "string"},
                    "payment_method": {"type": "string"},
                    "start_date": {"type": "string", "description": "YYYY-MM-DD"},
                    "end_date": {"type": "string", "description": "YYYY-MM-DD"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_cancellation_rate",
            "description": "Calcula a taxa de cancelamento (%) sobre o total de pedidos.",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {"type": "string"},
                    "payment_method": {"type": "string"},
                    "start_date": {"type": "string", "description": "YYYY-MM-DD"},
                    "end_date": {"type": "string", "description": "YYYY-MM-DD"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_average_revenue_per_customer",
            "description": "Calcula a receita média gerada por cliente único com pedidos concluídos.",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {"type": "string"},
                    "payment_method": {"type": "string"},
                    "start_date": {"type": "string", "description": "YYYY-MM-DD"},
                    "end_date": {"type": "string", "description": "YYYY-MM-DD"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_top_cities",
            "description": "Retorna o ranking das cidades com maior receita em pedidos concluídos.",
            "parameters": {
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "description": "Quantidade de cidades no ranking (padrão: 5)."},
                    "category": {"type": "string"},
                    "payment_method": {"type": "string"},
                    "start_date": {"type": "string", "description": "YYYY-MM-DD"},
                    "end_date": {"type": "string", "description": "YYYY-MM-DD"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_cancellations_by_category",
            "description": "Retorna o resumo de cancelamentos e taxa (%) por categoria de produto.",
            "parameters": {
                "type": "object",
                "properties": {
                    "start_date": {"type": "string", "description": "YYYY-MM-DD"},
                    "end_date": {"type": "string", "description": "YYYY-MM-DD"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_monthly_revenue_trend",
            "description": "Retorna a série mensal de receita concluída, a variação percentual mês a mês (MoM) e a média móvel de 3 meses.",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {"type": "string"},
                    "payment_method": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_revenue_by_payment_method",
            "description": "Retorna receita, quantidade de pedidos e ticket médio agrupados por meio de pagamento.",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {"type": "string"},
                    "start_date": {"type": "string", "description": "YYYY-MM-DD"},
                    "end_date": {"type": "string", "description": "YYYY-MM-DD"},
                },
            },
        },
    },
] + INTROSPECTION_TOOLS_SCHEMA


# ---------------------------------------------------------------------------
# Execução das ferramentas
# ---------------------------------------------------------------------------


def execute_tool(tool_name: str, arguments: dict, df: pd.DataFrame) -> dict:
    """Executa a função Python correspondente à chamada solicitada pelo modelo."""
    tool_registry = {
        "calculate_total_revenue": lambda args: {
            "total_revenue_brl": calculate_total_revenue(df, **args)
        },
        "count_orders": lambda args: {
            "completed_orders": count_orders(df, **args)
        },
        "calculate_average_ticket": lambda args: {
            "average_ticket_brl": calculate_average_ticket(df, **args)
        },
        "count_unique_customers": lambda args: {
            "unique_customers": count_unique_customers(df, **args)
        },
        "calculate_cancellation_rate": lambda args: {
            "cancellation_rate_pct": calculate_cancellation_rate(df, **args)
        },
        "calculate_average_revenue_per_customer": lambda args: {
            "average_revenue_per_customer_brl": calculate_average_revenue_per_customer(df, **args)
        },
        "get_top_cities": lambda args: {
            "top_cities": get_top_cities(df, **args).to_dict(orient="records")
        },
        "get_cancellations_by_category": lambda args: {
            "cancellations_by_category": get_cancellations_by_category(df, **args).to_dict(orient="records")
        },
        "get_monthly_revenue_trend": lambda args: {
            "monthly_trend": get_monthly_revenue_trend(df, **args).fillna(0).to_dict(orient="records")
        },
        "get_revenue_by_payment_method": lambda args: {
            "revenue_by_payment_method": get_revenue_by_payment_method(df, **args).to_dict(orient="records")
        },
        "describe_dataset": lambda args: _tool_describe_dataset(df),
        "list_distinct_values": lambda args: _tool_list_distinct_values(df, **args),
        "resolve_value": lambda args: _tool_resolve_value(df, **args),
    }

    if tool_name not in tool_registry:
        suggestions = difflib.get_close_matches(
            tool_name, list(tool_registry.keys()), n=3, cutoff=0.4
        )
        return {
            "error": f"Ferramenta '{tool_name}' não registrada.",
            "available_tools": list(tool_registry.keys()),
            "did_you_mean": suggestions,
            "hint": (
                "Use EXATAMENTE um dos nomes de 'available_tools' (ou um de 'did_you_mean'). "
                "Os argumentos também precisam ser compatíveis com o schema da ferramenta escolhida."
            ),
        }

    try:
        return tool_registry[tool_name](arguments or {})
    except TypeError as exc:
        return {
            "error": f"Argumentos inválidos para '{tool_name}': {exc}",
            "hint": "Confira os nomes e tipos dos parâmetros aceitos pela ferramenta.",
        }
    except Exception as exc:
        return {"error": f"Falha ao executar '{tool_name}': {exc}"}


# ---------------------------------------------------------------------------
# Infra de chamadas ao OpenRouter
# ---------------------------------------------------------------------------


def test_openrouter_connection(api_key: str, model: str) -> tuple[bool, str]:
    """Valida a chave de API e o suporte básico de resposta do modelo selecionado."""
    if not api_key or api_key == "sua_chave_aqui":
        return False, "Chave de API não informada."

    try:
        client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Responda apenas: OK"}],
            max_tokens=10,
            temperature=0.0,
        )
        reply = (response.choices[0].message.content or "").strip()
        used_model = getattr(response, "model", model)
        return True, f"Conexão validada com sucesso! Modelo ativo: `{used_model}` (Resposta: `{reply}`)"
    except Exception as exc:
        return False, f"Falha na conexão com OpenRouter: `{exc}`"


def _create_completion_with_retry(
    client: OpenAI,
    models_to_try: list[str],
    messages: list[dict],
    temperature: float,
    tools: list[dict] | None = None,
):
    """Executa chamada ao OpenRouter com retry/backoff e fallback de modelo."""
    last_error = None
    for model_name in models_to_try:
        if not model_name:
            continue
        for attempt in range(2):
            try:
                kwargs = {
                    "model": model_name,
                    "messages": messages,
                    "temperature": temperature,
                }
                if tools:
                    kwargs["tools"] = tools
                    kwargs["tool_choice"] = "auto"
                return client.chat.completions.create(**kwargs), model_name
            except Exception as exc:
                last_error = exc
                time.sleep(1.2 * (attempt + 1))
    raise last_error


def ask_agent(
    question: str,
    df: pd.DataFrame,
    history: list[dict],
    config: dict | None = None,
) -> tuple[str, list[dict], str]:
    """Envia a pergunta ao OpenRouter, executa tool calls encadeadas e retorna resposta + auditoria.

    Caminhos de tool calling suportados:
    1. Estruturado (protocolo OpenAI/OpenRouter, msg.tool_calls preenchido).
    2. Textual (fallback), cobrindo os formatos <function=...> e <arg_key>/<arg_value>.
    3. Texto puro: retorna como resposta.
    Respostas que contenham marcação <tool_call> residual NUNCA vazam para o usuário.
    """
    cfg = config or {}
    api_key = cfg.get("api_key") or os.getenv("OPENROUTER_API_KEY", "")
    primary_model = cfg.get("model") or os.getenv("OPENROUTER_MODEL", "openrouter/free")
    fallback_model = cfg.get("fallback_model") or os.getenv(
        "OPENROUTER_FALLBACK_MODEL", "meta-llama/llama-3.3-70b-instruct:free"
    )
    temperature = float(cfg.get("temperature", 0.0))
    max_tool_steps = int(cfg.get("max_tool_steps", 5))
    system_prompt = cfg.get("system_prompt") or DEFAULT_SYSTEM_PROMPT

    if not api_key or api_key == "sua_chave_aqui":
        return (
            "Configure `OPENROUTER_API_KEY` no arquivo `.env` ou na aba **Configurações** antes de conversar.",
            [],
            primary_model,
        )

    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)
    models_to_try = [primary_model]
    if fallback_model and fallback_model != primary_model:
        models_to_try.append(fallback_model)

    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(history)
    messages.append({"role": "user", "content": question})

    audit_trail: list[dict] = []
    active_model = primary_model
    format_hint_sent = False

    try:
        for _ in range(max_tool_steps):
            response, active_model = _create_completion_with_retry(
                client=client,
                models_to_try=models_to_try,
                messages=messages,
                temperature=temperature,
                tools=TOOLS_SCHEMA,
            )
            msg = response.choices[0].message
            raw_content = (msg.content or "").strip()
            structured_calls = list(msg.tool_calls) if msg.tool_calls else []

            # ---- Caminho 1: tool_calls estruturado ----
            if structured_calls:
                messages.append(msg.model_dump(exclude_none=True))
                for tool_call in structured_calls:
                    fn_name = tool_call.function.name
                    try:
                        fn_args = json.loads(tool_call.function.arguments or "{}")
                    except json.JSONDecodeError:
                        fn_args = {}
                    fn_output = execute_tool(fn_name, fn_args, df)
                    audit_trail.append(
                        {"tool": fn_name, "arguments": fn_args, "result": fn_output}
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": json.dumps(fn_output, ensure_ascii=False, default=str),
                        }
                    )
                continue

            # ---- Caminho 2: tool calls embutidos como TEXTO ----
            text_calls = _parse_text_tool_calls(raw_content)
            if text_calls:
                messages.append({"role": "assistant", "content": raw_content})

                results_chunks: list[str] = []
                for call in text_calls:
                    fn_name = call["name"]
                    fn_args = call["arguments"]
                    fn_output = execute_tool(fn_name, fn_args, df)
                    audit_trail.append(
                        {"tool": fn_name, "arguments": fn_args, "result": fn_output}
                    )
                    results_chunks.append(
                        f"[{fn_name}] {json.dumps(fn_output, ensure_ascii=False, default=str)}"
                    )

                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "<tool_results>\n"
                            + "\n".join(results_chunks)
                            + "\n</tool_results>\n\n"
                            "Use estes resultados para responder ao usuário em português "
                            "natural. Se algum retorno veio com 'error', corrija a chamada "
                            "usando as ferramentas disponíveis antes de concluir."
                        ),
                    }
                )
                continue

            # ---- Caminho 3: tentativa de resposta em texto puro ----
            clean_content = _strip_text_tool_calls(raw_content)

            # Guarda-corpo: se sobraram marcadores de ferramenta, NÃO devolve ao usuário
            if _contains_tool_markup(clean_content):
                if not format_hint_sent:
                    format_hint_sent = True
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Sua última mensagem continha marcação XML de ferramenta "
                                "(<tool_call>, <arg_key>, <arg_value>, <function=...>, etc.) "
                                "que NÃO é uma resposta aceitável. Responda agora em português "
                                "natural, sem tags nem XML, sintetizando os resultados das "
                                "ferramentas já executadas. Se precisar chamar uma ferramenta, "
                                "use o protocolo tool_calls estruturado em vez de escrever tags "
                                "no texto."
                            ),
                        }
                    )
                    continue
                # Já tentamos uma vez - desiste do loop e vai para a síntese forçada
                break

            if clean_content:
                return clean_content, audit_trail, active_model

            # Conteúdo vazio, sem markup e sem tool_calls: força síntese
            break

        # ---- Síntese final forçada, sem ferramentas ----
        final_response, active_model = _create_completion_with_retry(
            client=client,
            models_to_try=models_to_try,
            messages=messages,
            temperature=temperature,
            tools=None,
        )
        final_raw = (final_response.choices[0].message.content or "").strip()
        final_content = _strip_text_tool_calls(final_raw)

        # Guarda-corpo final: nunca devolver XML ao usuário
        if _contains_tool_markup(final_content) or not final_content:
            return (
                "Não consegui consolidar uma resposta a partir dos dados disponíveis. "
                "Isso pode ter acontecido porque o modelo emitiu chamadas de ferramenta em "
                "um formato que não pude interpretar. Tente reformular a pergunta ou trocar "
                "o modelo em **Configurações → Conexão e API** "
                "(recomendado: `qwen/qwen-2.5-72b-instruct:free`).",
                audit_trail,
                active_model,
            )

        return final_content, audit_trail, active_model

    except Exception as exc:
        return (
            f"Erro ao consultar o OpenRouter (`{active_model}`). "
            f"Modelos gratuitos podem sofrer limitação temporária de requisições.\n\n"
            f"Detalhe técnico: `{exc}`",
            audit_trail,
            active_model,
        )
        
        
        
        
        
