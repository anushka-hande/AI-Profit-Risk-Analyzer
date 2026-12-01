# data/

| Folder | In git? | What it is |
|---|---|---|
| `synthetic_data/` | Yes | Our three synthetic shops (A UrbanCart, B StyleKart, C HomeNest), INR. Made by `generate_synthetic_data.py`; see `SYNTHETIC_DATA.md` |
| `synthetic_data/*/_truth/` | Yes | Answer keys. **Evaluation only**: never load into the database or use as model features |
| `olist/` | **No** | Real Brazilian e-commerce data (BRL). Download it yourself, see below |

## Getting the Olist dataset

1. Download it from Kaggle: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce (free account needed).
2. Unzip it into `data/olist/` so the files sit directly in that folder:

```
data/olist/
├── olist_customers_dataset.csv
├── olist_geolocation_dataset.csv
├── olist_order_items_dataset.csv
├── olist_order_payments_dataset.csv
├── olist_order_reviews_dataset.csv
├── olist_orders_dataset.csv
├── olist_products_dataset.csv
├── olist_sellers_dataset.csv
└── product_category_name_translation.csv
```

The loaders currently read the customers, order_items, order_reviews, orders and products files. The rest are kept for planned features (for example, geolocation for delivery distance).

Licence: CC BY-NC-SA 4.0 (non-commercial, attribution to Olist). That's why it isn't redistributed in this repo.

## Regenerating the synthetic data

```bash
python generate_synthetic_data.py --out ./data/synthetic_data
python validate_synthetic_data.py --data ./data/synthetic_data   # expect 104/104
```

The output is deterministic (fixed seeds), so regenerating gives identical files.
