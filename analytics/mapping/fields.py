"""Every field a store's file can be mapped into (MAPPING.md §3).

Plain data. Names are table-qualified because the same short name lives in several
tables (D-33). The list only grows with a new Flyway migration (D-19), and a test
checks it against the database.

Synonyms are header names seen in real exports (Shopify, Amazon, Flipkart, Meesho,
WooCommerce) and in our test stores' files. Never add a name from
analytics/tests/mapping/heldout_headers.json: the evaluation scores the mapper on those.
"""
from typing import NamedTuple

KINDS = ("id", "date", "money", "percent", "integer", "decimal", "flag", "status", "text", "category")


class Field(NamedTuple):
    kind: str
    meaning: str  # shown on the confirm screen and sent to Gemini
    synonyms: tuple = ()
    needed_for: tuple = ()  # capabilities (V5) that can't run without it
    same_as: str = None  # a key it can also fill in a linked table, e.g. stub product rows


DEMAND = ("demand_forecast", "revenue", "profit")
LATE = ("late_delivery_risk", "vendor_risk")

FIELDS = {
    "orders.order_id": Field(
        "id", "The order's number, shared by all its lines",
        ("order id", "amazon-order-id", "merchant-order-id", "name")),
    "orders.customer_id": Field(
        "id", "Who placed the order", ("customer id", "customer", "buyer"), same_as="customers.customer_id"),
    "orders.order_date": Field(
        "date", "The day the order was placed",
        ("order date", "orderdate", "ordered on", "date"), DEMAND),
    "orders.payment_method": Field(
        "category", "How the customer paid: COD, UPI, card ...",
        ("payment method", "payment method title", "payment gateway")),
    "orders.shipping_mode": Field(
        "category", "Standard or express shipping",
        ("shipping method", "ship-service-level", "shipping method title")),
    "orders.order_status": Field(
        "status", "Where the whole order stands: delivered, cancelled, returned to origin ...",
        ("financial status", "fulfillment status", "order-status")),
    "orders.ship_state": Field(
        "category", "The state the order was shipped to",
        ("shipstate", "ship-state", "shipping province", "state code (shipping)")),

    "order_items.order_line_id": Field(
        "id", "The store's own id for one line of an order",
        ("order item id", "lineitem id", "sub order no", "order-item-id")),
    "order_items.order_id": Field(
        "id", "The order this line belongs to", ("order id", "amazon-order-id"), same_as="orders.order_id"),
    "order_items.sku_id": Field(
        "id", "The product code (SKU) of the item on this line",
        ("productcode", "product code", "item_id", "lineitem sku", "item #"),
        DEMAND, same_as="products.sku_id"),
    "order_items.vendor_id": Field(
        "id", "The supplier who shipped this line", ("vendor id", "lineitem vendor"),
        ("vendor_risk",), same_as="vendors.vendor_id"),
    "order_items.quantity": Field(
        "integer", "Units on this line. Negative units are returns",
        ("qty", "units", "lineitem quantity", "quantity-purchased", "quantity (- refund)"), DEMAND),
    "order_items.list_price": Field(
        "money", "Price per unit before any discount (MRP)",
        ("unitprice", "unit price", "lineitem compare at price", "supplier listed price"), ("revenue", "profit")),
    "order_items.discount_rate": Field(
        "percent", "Discount on the list price, as a share or a percent",
        ("disc_percent", "discount percent", "discount rate"), ("revenue", "profit")),
    "order_items.selling_price": Field(
        "money", "Price per unit actually charged, after discount",
        ("price", "lineitem price", "item-price", "item cost", "supplier discounted price"), ("revenue", "profit")),
    "order_items.unit_cost": Field(
        "money", "What one unit cost the store to buy or make", ("unit cost", "cost per item", "cost"), ("profit",)),
    "order_items.shipping_cost": Field(
        "money", "What the store paid to ship this line", ("shipping", "shipping-price", "shipping charges")),
    "order_items.payment_fee": Field(
        "money", "Payment gateway or COD fee charged to the store", ("payment fee", "transaction fee", "cod charges")),
    "order_items.shipped_date": Field(
        "date", "The day the line left the warehouse", ("shipped date", "fulfilled at", "ship date")),
    "order_items.estimated_delivery_date": Field(
        "date", "The delivery date promised to the customer",
        ("eta", "estimated delivery", "promised delivery date", "dispatch by date"), LATE),
    "order_items.actual_delivery_date": Field(
        "date", "The day the line was really delivered",
        ("deliveredon", "delivered on", "delivered at", "delivery completed date"), LATE),
    "order_items.is_returned": Field(
        "flag", "Whether this line came back", ("is returned", "return status"), ("return_risk",)),
    "order_items.returned_quantity": Field(
        "integer", "How many units of this line came back", ("returned quantity", "return quantity"), ("return_risk",)),
    "order_items.return_date": Field(
        "date", "The day the return was picked up", ("return date", "return requested on")),
    "order_items.return_reason": Field(
        "category", "Why it came back: size, damaged, changed mind ...",
        ("return reason", "reason for credit entry", "return type")),
    "order_items.refund_amount": Field(
        "money", "Money given back to the customer for this line",
        ("refunded amount", "refund amount", "order refund amount")),
    "order_items.reverse_shipping_cost": Field(
        "money", "What the return pickup cost the store", ("reverse shipping", "return shipping fee")),
    "order_items.recovered_cost": Field(
        "money", "Cost won back when a returned item can be sold again", ("recovered cost", "restock value")),
    "order_items.late_penalty": Field(
        "money", "Penalty or credit paid because the line arrived late", ("late penalty", "delay penalty")),
    "order_items.line_status": Field(
        "status", "Where this line stands: delivered, in transit, cancelled ...",
        ("status", "lineitem fulfillment status")),

    "products.sku_id": Field(
        "id", "The product code (SKU)", ("productcode", "product code", "item_id", "asin")),
    "products.product_name": Field(
        "text", "The product's name", ("productname", "product name", "lineitem name", "product-name")),
    "products.category": Field(
        "category", "The product's category: apparel, beauty ...", ("product category", "type", "product type name")),
    "products.list_price": Field(
        "money", "Current price per unit before discount (MRP)", ("price", "compare at price", "regular price")),
    "products.unit_cost": Field(
        "money", "Current cost of one unit", ("cost per item", "unit cost", "cost")),
    "products.weight_kg": Field(
        "decimal", "Weight of one unit in kilograms", ("weight kg", "weight (kg)")),
    "products.launch_date": Field(
        "date", "The day the product went on sale", ("launch date", "published at")),
    "products.discontinued_date": Field(
        "date", "The day the product stopped being sold", ("discontinued on", "archived at")),
    "products.primary_vendor_id": Field(
        "id", "The product's usual supplier", ("vendor id", "brand"), same_as="vendors.vendor_id"),

    "product_price_history.sku_id": Field(
        "id", "The product whose price changed", ("product code",), same_as="products.sku_id"),
    "product_price_history.effective_from": Field(
        "date", "The first day this price applied", ("effective from", "from date", "price effective date")),
    "product_price_history.list_price": Field(
        "money", "Price per unit before discount from that day", ("list price",)),
    "product_price_history.unit_cost": Field(
        "money", "Cost of one unit from that day", ("unit cost", "cost")),

    "vendors.vendor_id": Field("id", "The supplier's code", ("vendor id", "supplier code", "seller id")),
    "vendors.vendor_name": Field("text", "The supplier's name", ("vendor name",)),
    "vendors.warehouse_zone": Field("category", "The region the supplier ships from", ("warehouse zone", "region")),
    "vendors.warehouse_city": Field("category", "The city the supplier ships from", ("warehouse city", "city")),
    "vendors.onboarded_date": Field("date", "The day the store started using the supplier", ("onboarded on", "since")),

    "customers.customer_id": Field("id", "The customer's id", ("customer id", "email", "buyer-email")),
    "customers.signup_date": Field("date", "The day the customer signed up", ("signup date",)),
    "customers.region": Field("category", "The customer's part of the country", ("customer region",)),
    "customers.state": Field("category", "The customer's state", ("billing province", "customer state code")),
    "customers.city_tier": Field("integer", "City size: 1 metro, 2, 3 small town", ("city tier", "tier city")),
    "customers.acquisition_channel": Field(
        "category", "How the customer found the store", ("acquisition channel", "referring site", "utm source")),

    "returns.sku_id": Field(
        "id", "The product that came back", ("item_id", "product code"), same_as="products.sku_id"),
    "returns.return_date": Field("date", "The day it came back", ("return date", "date"), ("returns_by_sku",)),
    "returns.returned_quantity": Field(
        "integer", "How many units came back", ("returned units", "return qty"), ("returns_by_sku",)),
    "returns.refund_amount": Field("money", "Money given back for the return", ("refund amount", "refunded")),
}
