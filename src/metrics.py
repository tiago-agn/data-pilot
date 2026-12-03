"""Camada 2 do Data Pilot: métricas e séries analíticas em Pandas.

Todas as funções recebem o DataFrame limpo (ver `src.data_prep.load_clean_data`) e filtros
opcionais de categoria, meio de pagamento e período. Receita, pedidos e clientes consideram
apenas pedidos `completed`; a taxa de cancelamento considera todos os status.

Os filtros de texto ignoram maiúsculas/minúsculas, mas exigem o valor exato (sem aproximação
de termos) e tratam "todas"/"todos"/"all" como "sem filtro".
"""

import pandas as pd


def filter_completed_orders(
    df: pd.DataFrame,
    category: str | None = None,
    payment_method: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Filtra pedidos concluídos aplicando recortes opcionais de categoria, pagamento e período."""
    filtered = df[df["status"] == "completed"].copy()

    if category and category.lower() not in ("todas", "all"):
        filtered = filtered[
            filtered["category"].astype(str).str.lower() == category.strip().lower()
        ]
    if payment_method and payment_method.lower() not in ("todas", "todos", "all"):
        if "payment_method" in filtered.columns:
            filtered = filtered[
                filtered["payment_method"].astype(str).str.lower() == payment_method.strip().lower()
            ]
    if start_date:
        filtered = filtered[filtered["date"] >= pd.to_datetime(start_date)]
    if end_date:
        filtered = filtered[filtered["date"] <= pd.to_datetime(end_date)]

    return filtered


def filter_all_orders(
    df: pd.DataFrame,
    category: str | None = None,
    payment_method: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Aplica recortes de categoria, pagamento e período sem restringir status."""
    filtered = df.copy()

    if category and category.lower() not in ("todas", "all"):
        filtered = filtered[
            filtered["category"].astype(str).str.lower() == category.strip().lower()
        ]
    if payment_method and payment_method.lower() not in ("todas", "todos", "all"):
        if "payment_method" in filtered.columns:
            filtered = filtered[
                filtered["payment_method"].astype(str).str.lower() == payment_method.strip().lower()
            ]
    if start_date:
        filtered = filtered[filtered["date"] >= pd.to_datetime(start_date)]
    if end_date:
        filtered = filtered[filtered["date"] <= pd.to_datetime(end_date)]

    return filtered


def calculate_total_revenue(
    df: pd.DataFrame,
    category: str | None = None,
    payment_method: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> float:
    """Calcula a receita total apenas de pedidos concluídos."""
    completed = filter_completed_orders(df, category, payment_method, start_date, end_date)
    return round(float(completed["revenue"].sum()), 2)


def count_orders(
    df: pd.DataFrame,
    category: str | None = None,
    payment_method: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> int:
    """Conta o total de pedidos concluídos."""
    completed = filter_completed_orders(df, category, payment_method, start_date, end_date)
    if "order_id" in completed.columns:
        return int(completed["order_id"].nunique())
    return int(len(completed))


def calculate_average_ticket(
    df: pd.DataFrame,
    category: str | None = None,
    payment_method: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> float:
    """Calcula o ticket médio (receita total / pedidos concluídos)."""
    revenue = calculate_total_revenue(df, category, payment_method, start_date, end_date)
    orders = count_orders(df, category, payment_method, start_date, end_date)
    return round(revenue / orders, 2) if orders > 0 else 0.0


def count_unique_customers(
    df: pd.DataFrame,
    category: str | None = None,
    payment_method: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> int:
    """Conta clientes únicos que possuem pedidos concluídos."""
    completed = filter_completed_orders(df, category, payment_method, start_date, end_date)
    if "customer_id" not in completed.columns:
        return 0
    return int(completed["customer_id"].nunique())


def calculate_cancellation_rate(
    df: pd.DataFrame,
    category: str | None = None,
    payment_method: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> float:
    """Calcula a taxa percentual de pedidos cancelados sobre o total de pedidos."""
    filtered = filter_all_orders(df, category, payment_method, start_date, end_date)
    total = len(filtered)
    if total == 0:
        return 0.0
    canceled = len(filtered[filtered["status"] == "canceled"])
    return round((canceled / total) * 100, 2)


def calculate_average_revenue_per_customer(
    df: pd.DataFrame,
    category: str | None = None,
    payment_method: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> float:
    """Calcula a receita média por cliente único com pedidos concluídos no recorte filtrado."""
    revenue = calculate_total_revenue(df, category, payment_method, start_date, end_date)
    customers = count_unique_customers(df, category, payment_method, start_date, end_date)
    return round(revenue / customers, 2) if customers > 0 else 0.0


def get_top_cities(
    df: pd.DataFrame,
    limit: int = 5,
    category: str | None = None,
    payment_method: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Retorna o ranking das cidades com maior receita em pedidos concluídos."""
    completed = filter_completed_orders(df, category, payment_method, start_date, end_date)
    if completed.empty or "city" not in completed.columns:
        return pd.DataFrame(columns=["city", "revenue"])

    ranking = (
        completed.groupby("city", as_index=False)["revenue"]
        .sum()
        .sort_values(by="revenue", ascending=False)
        .head(limit)
    )
    ranking["revenue"] = ranking["revenue"].round(2)
    return ranking


def get_monthly_revenue_trend(
    df: pd.DataFrame,
    category: str | None = None,
    payment_method: str | None = None,
) -> pd.DataFrame:
    """Calcula receita mensal, variação percentual mês a mês (MoM) e média móvel de 3 meses."""
    completed = filter_completed_orders(df, category=category, payment_method=payment_method)
    if completed.empty:
        return pd.DataFrame(columns=["month", "revenue", "mom_growth_pct", "moving_avg_3m"])

    completed["month"] = completed["date"].dt.to_period("M").astype(str)
    monthly = (
        completed.groupby("month", as_index=False)["revenue"]
        .sum()
        .sort_values("month")
        .reset_index(drop=True)
    )
    monthly["revenue"] = monthly["revenue"].round(2)
    monthly["mom_growth_pct"] = (monthly["revenue"].pct_change() * 100).round(2)
    monthly["moving_avg_3m"] = monthly["revenue"].rolling(window=3, min_periods=1).mean().round(2)
    return monthly


def get_cancellations_by_category(
    df: pd.DataFrame,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Analisa volume e taxa de cancelamento agrupados por categoria."""
    filtered = filter_all_orders(df, start_date=start_date, end_date=end_date)
    if filtered.empty or "category" not in filtered.columns:
        return pd.DataFrame(columns=["category", "total_orders", "canceled_orders", "cancellation_rate_pct"])

    summary = (
        filtered.groupby("category", as_index=False)
        .agg(
            total_orders=("status", "count"),
            canceled_orders=("status", lambda s: int((s == "canceled").sum())),
        )
    )
    summary["cancellation_rate_pct"] = (
        (summary["canceled_orders"] / summary["total_orders"]) * 100
    ).round(2)
    return summary.sort_values(by="cancellation_rate_pct", ascending=False).reset_index(drop=True)


def get_revenue_by_payment_method(
    df: pd.DataFrame,
    category: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Agrega receita, quantidade de pedidos e ticket médio por meio de pagamento."""
    completed = filter_completed_orders(df, category, None, start_date, end_date)
    if completed.empty or "payment_method" not in completed.columns:
        return pd.DataFrame(columns=["payment_method", "revenue", "orders", "avg_ticket"])

    summary = (
        completed.groupby("payment_method", as_index=False)
        .agg(
            revenue=("revenue", "sum"),
            orders=("order_id", "nunique") if "order_id" in completed.columns else ("revenue", "count"),
        )
    )
    summary["revenue"] = summary["revenue"].round(2)
    summary["avg_ticket"] = (summary["revenue"] / summary["orders"]).round(2)
    return summary.sort_values(by="revenue", ascending=False).reset_index(drop=True)
    
    
    

    
