"""Camada 1 do Data Pilot: limpeza e padronização da base de vendas.

Lê `data/raw/sales.csv`, remove duplicatas e datas inválidas, padroniza status, categoria,
meio de pagamento e cidade, calcula `revenue` e grava `data/processed/sales_clean.csv`
(separador ";" e decimal ",") junto do relatório `quality_report.json`.

Uso: python3 -m src.data_prep
"""

import json
import os
import pandas as pd


# ---------- Mapas de canonicalização ----------
CATEGORY_CANONICAL: dict[str, str] = {
    "alimentação": "Alimentação",
    "alimentacao": "Alimentação",
    "compras": "Compras",
    "transporte": "Transporte",
    "lazer": "Lazer",
    "saúde": "Saúde",
    "saude": "Saúde",
    "educação": "Educação",
    "educacao": "Educação",
}

PAYMENT_METHOD_CANONICAL: dict[str, str] = {
    "pix": "pix",
    "credit_card": "credit_card",
    "credit card": "credit_card",
    "creditcard": "credit_card",
    "cartão de crédito": "credit_card",
    "cartao de credito": "credit_card",
    "crédito": "credit_card",
    "credito": "credit_card",
    "debit_card": "debit_card",
    "debit card": "debit_card",
    "debitcard": "debit_card",
    "cartão de débito": "debit_card",
    "cartao de debito": "debit_card",
    "débito": "debit_card",
    "debito": "debit_card",
    "boleto": "boleto",
    "bank_slip": "boleto",
    "bank slip": "boleto",
}

CITY_CANONICAL: dict[str, str] = {
    "são paulo": "São Paulo",
    "sao paulo": "São Paulo",
    "rio de janeiro": "Rio de Janeiro",
    "belo horizonte": "Belo Horizonte",
    "curitiba": "Curitiba",
    "porto alegre": "Porto Alegre",
    "florianópolis": "Florianópolis",
    "florianopolis": "Florianópolis",
    "recife": "Recife",
    "salvador": "Salvador",
    "fortaleza": "Fortaleza",
    "manaus": "Manaus",
    "belém": "Belém",
    "belem": "Belém",
    "porto velho": "Porto Velho",
    "brasília": "Brasília",
    "brasilia": "Brasília",
    "goiânia": "Goiânia",
    "goiania": "Goiânia",
    "cuiabá": "Cuiabá",
    "cuiaba": "Cuiabá",
}

STATUS_MAP: dict[str, str] = {
    "completed": "completed",
    "concluido": "completed",
    "concluído": "completed",
    "canceled": "canceled",
    "cancelled": "canceled",
    "cancelado": "canceled",
    "pending": "pending",
    "pendente": "pending",
}


def _canonicalize_series(series: pd.Series, mapping: dict[str, str]) -> pd.Series:
    """Aplica mapping após strip+lower, preservando NaN e devolvendo o valor stripado como fallback."""
    mask = series.notna()
    result = series.copy()
    cleaned = series[mask].astype(str).str.strip()
    mapped = cleaned.str.lower().map(mapping)
    result[mask] = mapped.where(mapped.notna(), cleaned)
    return result


def prepare_data(
    raw_path: str = "data/raw/sales.csv",
    processed_path: str = "data/processed/sales_clean.csv",
    report_path: str = "data/processed/quality_report.json",
) -> tuple[pd.DataFrame, dict]:
    """Lê o dataset bruto, limpa, padroniza, salva em ';' e ',' e gera relatório de qualidade."""
    raw_df = pd.read_csv(raw_path, sep=None, engine="python")
    raw_rows = len(raw_df)

    raw_df.columns = [col.strip().lower() for col in raw_df.columns]
    column_aliases = {
        "data": "date",
        "categoria": "category",
        "produto": "product",
        "quantidade": "quantity",
        "preco_unitario": "unit_price",
        "preço_unitario": "unit_price",
        "id_pedido": "order_id",
        "id_cliente": "customer_id",
        "cliente": "customer_id",
        "cidade": "city",
        "forma_pagamento": "payment_method",
        "meio_pagamento": "payment_method",
        "desconto_pct": "discount_pct",
    }
    df = raw_df.rename(columns={k: v for k, v in column_aliases.items() if k in raw_df.columns}).copy()

    # ---------- Deduplicação ----------
    before_dedup = len(df)
    df = df.drop_duplicates().copy()
    duplicates_removed = before_dedup - len(df)

    # ---------- Datas ----------
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    invalid_dates_removed = int(df["date"].isna().sum())
    df = df.dropna(subset=["date"]).copy()

    # ---------- Status ----------
    raw_status_values = sorted(df["status"].astype(str).str.strip().unique().tolist())
    df["status"] = (
        df["status"]
        .astype(str)
        .str.strip()
        .str.lower()
        .replace(STATUS_MAP)
    )

    # ---------- Texto: canonicalização (categoria, pagamento, cidade) ----------
    if "category" in df.columns:
        df["category"] = _canonicalize_series(df["category"], CATEGORY_CANONICAL)

    if "payment_method" in df.columns:
        df["payment_method"] = _canonicalize_series(df["payment_method"], PAYMENT_METHOD_CANONICAL)

    if "city" in df.columns:
        df["city"] = _canonicalize_series(df["city"], CITY_CANONICAL)

    # ---------- Texto: strip simples (sem mapa) ----------
    for col in ["product", "customer_id", "order_id"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    # ---------- Numéricos ----------
    for col in ["quantity", "unit_price", "discount_pct"]:
        if col in df.columns:
            if df[col].dtype == "object":
                df[col] = df[col].str.replace(",", ".", regex=False)
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    # ---------- Receita ----------
    # Se 'valor' veio no CSV bruto (pré-calculado com desconto), usa-o.
    # Caso contrário, calcula aplicando o desconto sobre 'unit_price'.
    if "valor" in df.columns:
        df["revenue"] = pd.to_numeric(df["valor"], errors="coerce").fillna(0.0).round(2)
    else:
        discount_factor = 1.0 - df["discount_pct"].fillna(0.0) / 100.0
        df["revenue"] = (df["quantity"] * df["unit_price"] * discount_factor).round(2)

    # ---------- Persistência ----------
    os.makedirs(os.path.dirname(processed_path), exist_ok=True)
    df.to_csv(processed_path, sep=";", decimal=",", index=False)

    gross_revenue = round(float(df["revenue"].sum()), 2)
    completed_revenue = round(float(df[df["status"] == "completed"]["revenue"].sum()), 2)
    quality_report = {
        "raw_rows": raw_rows,
        "clean_rows": len(df),
        "duplicates_removed": duplicates_removed,
        "invalid_dates_removed": invalid_dates_removed,
        "raw_status_found": raw_status_values,
        "status_distribution": df["status"].value_counts().to_dict(),
        "gross_revenue_all_status": gross_revenue,
        "completed_revenue": completed_revenue,
        "non_completed_revenue_diff": round(gross_revenue - completed_revenue, 2),
    }

    with open(report_path, "w", encoding="utf-8") as report_file:
        json.dump(quality_report, report_file, ensure_ascii=False, indent=2)

    return df, quality_report


def load_clean_data(
    processed_path: str = "data/processed/sales_clean.csv",
    report_path: str = "data/processed/quality_report.json",
) -> tuple[pd.DataFrame, dict]:
    """Carrega o CSV limpo (';' e ',') e o relatório de qualidade associado."""
    if not os.path.exists(processed_path) or not os.path.exists(report_path):
        return prepare_data(processed_path=processed_path, report_path=report_path)

    df = pd.read_csv(processed_path, sep=";", decimal=",")
    df["date"] = pd.to_datetime(df["date"])

    with open(report_path, "r", encoding="utf-8") as report_file:
        quality_report = json.load(report_file)

    return df, quality_report


if __name__ == "__main__":
    clean_df, report = prepare_data()
    print(f"Base limpa gerada com sucesso: {len(clean_df)} registros válidos.")
    print(f"Duplicados removidos: {report['duplicates_removed']} | Datas inválidas: {report['invalid_dates_removed']}")
    
    

