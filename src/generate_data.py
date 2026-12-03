"""Gerador de dados sintéticos de vendas do Data Pilot.

Produz `data/raw/sales.csv` (por padrão 10.075 linhas: 10.000 pedidos + 50 duplicatas +
25 linhas com data inválida) com ruído controlado para exercitar a limpeza feita em
`src.data_prep`. A geração é determinística (seed fixa).

Uso: python3 -m src.generate_data
"""

import os
import random
import pandas as pd


PRODUCTS_BY_CATEGORY: dict[str, list[tuple[str, float]]] = {
    "Alimentação": [
        ("Cesta de Café Especial", 95.00),
        ("Kit de Chocolates Belgas", 145.00),
        ("Seleção de Chás Finos", 78.00),
        ("Azeite Extra Virgem 500ml", 62.00),
    ],
    "Compras": [
        ("Fone Bluetooth", 320.00),
        ("Mochila para Notebook", 220.00),
        ("Hub USB-C Multifuncional", 190.00),
        ("Caderno Inteligente", 85.00),
    ],
    "Transporte": [
        ("Suporte Veicular para Celular", 65.00),
        ("Organizador de Porta-Malas", 88.00),
        ("Cabo USB-C 2m", 45.00),
        ("Carregador Veicular Rápido", 72.00),
    ],
    "Lazer": [
        ("Luminária de Mesa Ajustável", 165.00),
        ("Jogo de Tabuleiro Estratégia", 125.00),
        ("Fone com Cancelamento de Ruído", 420.00),
        ("Caixa de Som Portátil", 310.00),
    ],
    "Saúde": [
        ("Monitor de Pressão Digital", 240.00),
        ("Frequencímetro Cardíaco", 185.00),
        ("Kit de Primeiros Socorros", 92.00),
        ("Termômetro Digital Infravermelho", 78.00),
    ],
    "Educação": [
        ("Manual de Engenharia de Dados", 115.00),
        ("Notas de Sistemas Distribuídos", 140.00),
        ("Python para Análise de Dados", 95.00),
        ("Assinatura de Curso Online", 210.00),
    ],
}

CITY_REGION_MAP: dict[str, str] = {
    "São Paulo": "Sudeste",
    "Rio de Janeiro": "Sudeste",
    "Belo Horizonte": "Sudeste",
    "Curitiba": "Sul",
    "Porto Alegre": "Sul",
    "Florianópolis": "Sul",
    "Recife": "Nordeste",
    "Salvador": "Nordeste",
    "Fortaleza": "Nordeste",
    "Manaus": "Norte",
    "Belém": "Norte",
    "Porto Velho": "Norte",
    "Brasília": "Centro-Oeste",
    "Goiânia": "Centro-Oeste",
    "Cuiabá": "Centro-Oeste",
}

PAYMENT_METHODS: list[str] = [
    "pix",
    "credit_card",
    "debit_card",
    "boleto",
]

RAW_STATUS_CHOICES: list[str] = [
    "completed",
    "Completed",
    "concluído",
    "canceled",
    "Canceled",
    "cancelado",
    "pending",
]

AGE_RANGES: list[str] = ["18-25", "26-35", "36-50", "51+"]


def _build_customer_pool(n_customers: int, rng: random.Random) -> dict[str, dict]:
    """Gera um pool de clientes com atributos consistentes entre pedidos."""
    cities = list(CITY_REGION_MAP.keys())
    pool: dict[str, dict] = {}
    for i in range(1, n_customers + 1):
        cid = f"CUST-{i:03d}"
        city = rng.choice(cities)
        pool[cid] = {
            "city": city,
            "region": CITY_REGION_MAP[city],
            "age_range": rng.choice(AGE_RANGES),
        }
    return pool


def generate_sales_dataset(
    output_path: str = "data/raw/sales.csv",
    num_rows: int = 10_000,
    seed: int = 42,
    n_customers: int = 800,
    inject_dirty_rows: bool = True,
) -> pd.DataFrame:
    """Gera um dataset bruto sintético de vendas em português com ruído controlado."""
    rng = random.Random(seed)
    dates = pd.date_range(start="2026-01-01", end="2026-06-30", freq="D")
    customer_pool = _build_customer_pool(n_customers, rng)
    customer_ids = list(customer_pool.keys())
    categories = list(PRODUCTS_BY_CATEGORY.keys())

    records: list[dict] = []
    for order_num in range(1, num_rows + 1):
        category = rng.choice(categories)
        product, base_price = rng.choice(PRODUCTS_BY_CATEGORY[category])
        quantity = rng.randint(1, 4)
        discount_pct = rng.choice([0.0, 0.0, 0.0, 5.0, 10.0, 15.0])

        price_jitter = rng.uniform(0.95, 1.05)
        unit_price = round(base_price * price_jitter, 2)
        valor = round(quantity * unit_price * (1.0 - discount_pct / 100.0), 2)

        order_date = rng.choice(dates).strftime("%Y-%m-%d")
        status = rng.choices(
            RAW_STATUS_CHOICES,
            weights=[0.30, 0.25, 0.15, 0.08, 0.05, 0.04, 0.13],
            k=1,
        )[0]

        customer_id = rng.choice(customer_ids)
        customer = customer_pool[customer_id]

        records.append(
            {
                "order_id": f"ORD-{order_num:05d}",
                "date": order_date,
                "customer_id": customer_id,
                "faixa_etaria": customer["age_range"],
                "regiao": customer["region"],
                "city": customer["city"],
                "category": category,
                "product": product,
                "payment_method": rng.choice(PAYMENT_METHODS),
                "discount_pct": discount_pct,
                "status": status,
                "quantity": quantity,
                "unit_price": unit_price,
                "valor": valor,
            }
        )

    df = pd.DataFrame(records)

    if inject_dirty_rows and len(df) >= 100:
        # 1) Duplicatas: 50 linhas idênticas às primeiras do dataset (data_prep as remove com
        #    drop_duplicates sobre a linha inteira)
        duplicates = df.iloc[:50].copy()
        df = pd.concat([df, duplicates], ignore_index=True)

        # 2) Datas inválidas: 25 cópias de linhas existentes com a data corrompida (data_prep as
        #    descarta ao converter a coluna "date")
        dirty_dates = df.iloc[50:75].copy()
        bad_dates = ["invalid-date", "2026-99-99", "not_a_date", "", "13/13/2026"]
        dirty_dates["date"] = [
            bad_dates[i % len(bad_dates)] for i in range(len(dirty_dates))
        ]
        df = pd.concat([df, dirty_dates], ignore_index=True)

        # 3) Categorias com ruído: 25 linhas passam a ter a categoria " compras " (minúscula e com
        #    espaços), normalizada por data_prep para "Compras"
        df.loc[75:99, "category"] = " compras "

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    generated_df = generate_sales_dataset()
    print(f"Dataset bruto gerado em 'data/raw/sales.csv' com {len(generated_df)} linhas.")
    print(f"Colunas: {list(generated_df.columns)}")
    
    

