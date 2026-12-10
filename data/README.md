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

The app loads Olist through its own connector rather than the upload screen, because its files need joining and its quantities are stored as repeated rows. Keep all nine files: the connector uses orders, items, customers, products, sellers and reviews, and geolocation is there for delivery distance.

Licence: CC BY-NC-SA 4.0 (non-commercial, attribution to Olist). That's why it isn't redistributed in this repo.

## Regenerating the synthetic data

```bash
python data/generate_synthetic_data.py   # writes data/synthetic_data
python data/validate_synthetic_data.py   # expect 104/104
```

The output is deterministic (fixed seeds), so regenerating gives identical files.
