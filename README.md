# Data Pilot

Aplicação de análise de vendas construída em Python que combina um painel interativo (Streamlit + Plotly) a um agente conversacional baseado em *Function Calling* via OpenRouter, sem frameworks externos de agentes.

O princípio central da arquitetura é determinístico: **o Python calcula todas as métricas e o LLM apenas interpreta a pergunta, escolhe as ferramentas adequadas e explica o resultado em português**.

## Demonstração

Veja a aplicação em funcionamento no vídeo [`demo.webm`](demo.webm), na raiz do repositório (no GitHub, o link abre o arquivo no visualizador; se o navegador não reproduzir, baixe o arquivo).

![Demonstração](./demo.gif)

## Estrutura do Projeto

```text
data-pilot/
├── data/
│   ├── raw/sales.csv                 # Base de vendas original (gerada via src.generate_data)
│   └── processed/
│       ├── sales_clean.csv           # Base limpa (; como separador e , como decimal)
│       └── quality_report.json       # Auditoria automática da limpeza dos dados
├── src/
│   ├── __init__.py
│   ├── generate_data.py              # Gerador sintético de vendas com colunas extras e ruído
│   ├── data_prep.py                  # Camada 1: Limpeza, padronização e relatório de qualidade
│   ├── metrics.py                    # Camada 2: Métricas e séries analíticas em Pandas
│   ├── themes.py                     # Temas (Light, Dark, Slate), CSS global e estilo dos gráficos Plotly
│   └── agent.py                      # Camada 4: Function Calling, retry/fallback e execução de tools
├── tests/
│   ├── __init__.py
│   ├── test_metrics.py               # Testes unitários das métricas
│   └── test_themes.py                # Testes de contraste das paletas e do CSS dos temas
├── app.py                            # Camada 3: Painel, Chat e Tela de Configurações
├── demo.webm                         # Vídeo de demonstração da aplicação
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Requisitos

* Python 3.10 ou superior.
* Uma chave de API do [OpenRouter](https://openrouter.ai/) para usar o chat (o painel de vendas funciona sem ela).

## Como Instalar e Executar

> Execute todos os comandos a partir da **raiz do projeto**: os caminhos de dados (`data/...`) são relativos ao diretório atual.

1. **Clone o repositório e crie o ambiente virtual:**
   ```bash
   git clone https://github.com/tiago-agn/data-pilot.git
   cd data-pilot
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Configure as variáveis de ambiente (ou ajuste depois na aba Configurações):**
   ```bash
   cp .env.example .env
   ```
   Preencha `OPENROUTER_API_KEY` com sua chave do [OpenRouter](https://openrouter.ai/).

3. **Gere a base bruta, execute a limpeza, rode os testes e inicie a aplicação:**
   ```bash
   python3 -m src.generate_data
   python3 -m src.data_prep
   pytest
   streamlit run app.py
   ```
   A geração usa semente fixa, então os dois primeiros comandos reproduzem os mesmos arquivos de `data/`. Se `data/processed/` não existir, o app refaz a limpeza automaticamente a partir de `data/raw/sales.csv`.

## Configuração (`.env`)

| Variável | Descrição | Padrão |
| --- | --- | --- |
| `OPENROUTER_API_KEY` | Chave de API do OpenRouter (obrigatória para o chat). | -- |
| `OPENROUTER_MODEL` | Modelo principal. | `openrouter/free` |
| `OPENROUTER_FALLBACK_MODEL` | Modelo usado se o principal falhar ou atingir o limite de requisições. | `meta-llama/llama-3.3-70b-instruct:free` |

Em **Configurações → Conexão e API**, o botão *Aplicar Configurações de API* grava essas três variáveis no `.env`. Temperatura, limite de passos de ferramentas, *system prompt* e tema valem apenas para a sessão atual.

## Regras de Limpeza e Métricas

* Registros duplicados e com data inválida são removidos; ambos os totais aparecem no `quality_report.json`.
* O status é normalizado para `completed`, `canceled` ou `pending`; categoria, meio de pagamento e cidade também são padronizados.
* Receita, pedidos, ticket médio e clientes únicos consideram **apenas pedidos concluídos** (`completed`). A taxa de cancelamento considera todos os status.

## Ferramentas Disponíveis para o Agente

**Analíticas** (cálculo em Pandas, via `src/metrics.py`):

* `calculate_total_revenue`: Receita total de pedidos concluídos (filtros: categoria, meio de pagamento e período).
* `count_orders`: Quantidade de pedidos concluídos.
* `calculate_average_ticket`: Ticket médio por pedido concluído.
* `count_unique_customers`: Clientes únicos com pedidos concluídos.
* `calculate_cancellation_rate`: Taxa percentual de cancelamentos.
* `calculate_average_revenue_per_customer`: Receita média gerada por cliente único.
* `get_top_cities`: Ranking das cidades com maior receita concluída.
* `get_cancellations_by_category`: Volume e taxa de cancelamento por categoria.
* `get_monthly_revenue_trend`: Série mensal de receita, crescimento MoM (%) e média móvel de 3 meses.
* `get_revenue_by_payment_method`: Receita, contagem de pedidos e ticket médio por meio de pagamento.

**De introspecção** (permitem ao agente descobrir valores válidos antes de filtrar):

* `describe_dataset`: Visão geral da base: total de linhas, colunas, tipos, nulos, valores distintos e período coberto.
* `list_distinct_values`: Valores únicos de uma coluna categórica (ex.: `category`, `payment_method`, `city`).
* `resolve_value`: Resolve um termo livre (qualquer idioma, com ou sem acento) ao valor canônico mais próximo da coluna, com pontuação de confiança.

## Testes

```bash
pytest
```

* `tests/test_metrics.py` valida as métricas de `src/metrics.py` com um conjunto de dados controlado.

Nenhum teste depende de rede nem da chave de API.

## Segurança e Limitações

* **Senha das Configurações:** a senha inicial `1234` é uma trava de conveniência da interface, não um mecanismo de autenticação. Ela fica em memória na sessão (volta a `1234` ao reiniciar o app ou abrir uma nova sessão) e está visível no código e na tela de bloqueio. 
* **Chave de API:** é gravada em texto puro no `.env`, que já está no `.gitignore`. Nunca versione esse arquivo.
* **Modelos gratuitos:** os modelos `:free` do OpenRouter podem sofrer limitação temporária de requisições. O agente tenta novamente, aciona o modelo de *fallback* e interpreta chamadas de ferramenta emitidas como texto por alguns modelos.
* **Dados sintéticos:** a base de vendas é gerada artificialmente, apenas para demonstração.

## Melhorias Implementadas

1. **Gerador Próprio com Colunas Extras:** Criação de `src/generate_data.py` gerando `product`, `payment_method` e `discount_pct` junto às colunas principais e injetando duplicados, datas inválidas e categorias com grafia inconsistente para validação da limpeza.
2. **Menu Vertical em Botões, Tema Global e Senha nas Configurações:** Menu lateral com botões reais, temas `Light`, `Dark` e `Slate` aplicados à aplicação inteira, e tela de Configurações protegida por senha inicial `"1234"`, com alteração na própria tela (válida apenas na sessão atual).
3. **Resiliência e Auditoria do Agente:** *Retry* com *backoff*, fallback automático de modelo gratuito, suporte a múltiplas chamadas encadeadas de ferramentas e painel expansível com o JSON exato retornado por cada função.
4. **Qualidade de Dados, Testes e Novos Gráficos:** Geração automática de `quality_report.json`, suíte de testes unitários em `tests/test_metrics.py`, gráfico de receita por meio de pagamento, filtro lateral de pagamento e exportação de CSV.
