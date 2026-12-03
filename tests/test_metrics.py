"""Testes unitários das métricas de `src.metrics`, com um DataFrame de resultados conhecidos."""

import pandas as pd
import pytest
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


@pytest.fixture
def sample_sales_df() -> pd.DataFrame:
    """Cria um DataFrame controlado para validar todas as regras de negócio."""
    return pd.DataFrame(
        {
            "order_id": [1, 2, 3, 4, 5],
            "date": pd.to_datetime(
                ["2026-01-10", "2026-01-20", "2026-02-05", "2026-02-15", "2026-02-20"]
            ),
            "customer_id": ["C1", "C1", "C2", "C3", "C4"],
            "category": ["Electronics", "Electronics", "Books", "Electronics", "Books"],
            "payment_method": ["pix", "credit_card", "pix", "boleto", "debit_card"],
            "city": ["São Paulo", "São Paulo", "Curitiba", "Rio de Janeiro", "Curitiba"],
            "status": ["completed", "completed", "completed", "canceled", "pending"],
            "revenue": [1000.0, 500.0, 200.0, 800.0, 150.0],
        }
    )


def test_completed_only_metrics(sample_sales_df: pd.DataFrame) -> None:
    assert calculate_total_revenue(sample_sales_df) == 1700.0
    assert count_orders(sample_sales_df) == 3
    assert calculate_average_ticket(sample_sales_df) == 566.67
    assert count_unique_customers(sample_sales_df) == 2
    assert calculate_average_revenue_per_customer(sample_sales_df) == 850.0


def test_cancellation_rate(sample_sales_df: pd.DataFrame) -> None:
    assert calculate_cancellation_rate(sample_sales_df) == 20.0
    assert calculate_cancellation_rate(sample_sales_df, category="Electronics") == 33.33


def test_payment_method_and_date_filters(sample_sales_df: pd.DataFrame) -> None:
    pix_revenue = calculate_total_revenue(sample_sales_df, payment_method="pix")
    assert pix_revenue == 1200.0

    jan_revenue = calculate_total_revenue(
        sample_sales_df, start_date="2026-01-01", end_date="2026-01-31"
    )
    assert jan_revenue == 1500.0

    assert calculate_total_revenue(sample_sales_df, category="NonExistent") == 0.0
    assert calculate_average_ticket(sample_sales_df, category="NonExistent") == 0.0
    assert calculate_average_revenue_per_customer(sample_sales_df, category="NonExistent") == 0.0
    assert calculate_cancellation_rate(sample_sales_df, category="NonExistent") == 0.0


def test_rankings_and_trends(sample_sales_df: pd.DataFrame) -> None:
    top_cities = get_top_cities(sample_sales_df, limit=2)
    assert list(top_cities["city"]) == ["São Paulo", "Curitiba"]
    assert list(top_cities["revenue"]) == [1500.0, 200.0]

    monthly = get_monthly_revenue_trend(sample_sales_df)
    assert list(monthly["month"]) == ["2026-01", "2026-02"]
    assert list(monthly["revenue"]) == [1500.0, 200.0]

    cancel_cat = get_cancellations_by_category(sample_sales_df)
    assert cancel_cat.iloc[0]["category"] == "Electronics"
    assert cancel_cat.iloc[0]["cancellation_rate_pct"] == 33.33

    payment_df = get_revenue_by_payment_method(sample_sales_df)
    assert payment_df.iloc[0]["payment_method"] == "pix"
    assert payment_df.iloc[0]["revenue"] == 1200.0
    

