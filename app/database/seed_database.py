"""
Reproducible synthetic Indian-market sales data generator.

Generates:
- 5 Indian regions (North, South, East, West, Central) with Indian managers
- 1,000 Indian customers across 4 segments and 30 Indian cities
- 100 Indian-market products across 5 categories priced in INR (₹)
- 50,000 orders spanning 14 months (Oct 2025 - Nov 2026) with seasonal patterns
- ~95,000+ order items with exact financial math
- Associated return records linked to genuine non-cancelled order items
"""

from datetime import date, timedelta
import random
from typing import Dict, List, Tuple

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.logging_config import get_logger
from app.database.connection import SessionLocal, init_db
from app.database.models import (
    Customer,
    Order,
    OrderItem,
    Product,
    Region,
    ReturnRecord,
)


logger = get_logger("seed_database")

SEED = 42
TARGET_CUSTOMERS = 1000
TARGET_PRODUCTS = 100
TARGET_ORDERS = 50000

REGIONS_DATA: List[Tuple[str, str, List[str]]] = [
    (
        "North",
        "Arjun Mehta",
        ["New Delhi", "Gurugram", "Noida", "Jaipur", "Chandigarh", "Lucknow"],
    ),
    (
        "South",
        "Lakshmi Subramanian",
        ["Bengaluru", "Chennai", "Hyderabad", "Kochi", "Coimbatore", "Mysuru"],
    ),
    (
        "East",
        "Subhash Chatterjee",
        ["Kolkata", "Bhubaneswar", "Patna", "Guwahati", "Ranchi", "Siliguri"],
    ),
    (
        "West",
        "Neha Joshi",
        ["Mumbai", "Pune", "Ahmedabad", "Surat", "Vadodara", "Nagpur"],
    ),
    (
        "Central",
        "Rajendra Verma",
        ["Bhopal", "Indore", "Raipur", "Jabalpur", "Gwalior", "Ujjain"],
    ),
]

INDIAN_FIRST_NAMES = [
    "Aarav", "Vivaan", "Aditya", "Vihaan", "Arjun", "Reyansh", "Sai", "Ishaan",
    "Rohan", "Karthik", "Pranav", "Siddharth", "Rahul", "Vikram", "Nikhil", "Manish",
    "Ananya", "Diya", "Kavya", "Isha", "Sneha", "Priya", "Meera", "Nandini",
    "Pooja", "Riya", "Shreya", "Aditi", "Tanvi", "Aishwarya", "Lakshmi", "Sonal",
]

INDIAN_LAST_NAMES = [
    "Sharma", "Verma", "Patel", "Mehta", "Iyer", "Nair", "Reddy", "Kulkarni",
    "Deshmukh", "Joshi", "Chatterjee", "Banerjee", "Mukherjee", "Singh", "Gupta",
    "Agarwal", "Bhattacharya", "Rao", "Menon", "Pillai", "Kaur", "Malhotra",
    "Kapoor", "Chauhan", "Tiwari", "Mishra", "Pandey", "Das", "Bose", "Sengupta",
]

INDIAN_COMPANY_PREFIXES = [
    "Bharat", "Deccan", "Kaveri", "Narmada", "Indus", "Surya", "Vindhya", "Ganga",
    "Shree Ganesh", "Mahalaxmi", "Swadeshi", "Navratna", "Pragati", "Uday", "Aakash",
    "Trishul", "Sahyadri", "Chola", "Maratha", "Rajputana", "Kalinga", "Cauvery",
]

INDIAN_COMPANY_SUFFIXES = [
    "Tech Solutions Pvt Ltd",
    "Enterprises",
    "Traders & Co",
    "Systems India Pvt Ltd",
    "Industries Ltd",
    "Logistics Pvt Ltd",
    "Retail Mart",
    "Consultancy Services",
    "Infotech Pvt Ltd",
    "Distributors",
]

CUSTOMER_SEGMENTS = ["Consumer", "Small Business", "Corporate", "Enterprise"]
SEGMENT_WEIGHTS = [0.46, 0.24, 0.18, 0.12]

PAYMENT_METHODS = [
    "UPI",
    "Net Banking",
    "Credit Card",
    "Debit Card",
    "NEFT/RTGS",
    "Cash on Delivery",
]

# Category -> list of (base product name, min_price_inr, max_price_inr, margin_range)
PRODUCT_TEMPLATES: Dict[str, List[Tuple[str, float, float, Tuple[float, float]]]] = {
    "Electronics": [
        ("DesiBook Pro Laptop", 42000.0, 78000.0, (0.18, 0.28)),
        ("BharatTab Smart Tablet", 14500.0, 32000.0, (0.20, 0.30)),
        ("Drishti 27-inch IPS Monitor", 13500.0, 26000.0, (0.22, 0.32)),
        ("BharatPrint LaserJet Printer", 11000.0, 24000.0, (0.20, 0.30)),
        ("Aakash Conference Webcam HD", 3200.0, 7500.0, (0.28, 0.38)),
        ("Vani Noise-Cancelling Headset", 2800.0, 8900.0, (0.26, 0.38)),
        ("Tejas Wi-Fi 6 Office Router", 3500.0, 9500.0, (0.25, 0.36)),
        ("Kiran Smart Projector 4K", 24000.0, 52000.0, (0.20, 0.30)),
    ],
    "Furniture": [
        ("Nilgiri Ergonomic Mesh Chair", 7500.0, 18500.0, (0.28, 0.40)),
        ("Kaveri Teak Executive Desk", 16000.0, 38000.0, (0.30, 0.42)),
        ("Sahyadri Standing Desk Converter", 9500.0, 21000.0, (0.26, 0.38)),
        ("Vindhya Steel Filing Cabinet", 8200.0, 16500.0, (0.25, 0.36)),
        ("Deccan Conference Table 8-Seater", 28000.0, 58000.0, (0.28, 0.38)),
        ("Narmada Visitor Reception Sofa", 14000.0, 32000.0, (0.26, 0.36)),
        ("Jaipur Modular Bookshelf", 6800.0, 15000.0, (0.30, 0.42)),
    ],
    "Office Supplies": [
        ("Swadeshi A4 Copier Paper Carton", 1450.0, 2600.0, (0.30, 0.42)),
        ("Vidya Magnetic Whiteboard 6x4", 2800.0, 5400.0, (0.32, 0.44)),
        ("Kalam Executive Gel Pen Box", 350.0, 950.0, (0.38, 0.48)),
        ("Lekh Spiral Notebook Pack of 10", 650.0, 1450.0, (0.35, 0.46)),
        ("Suraksha Heavy-Duty Paper Shredder", 5400.0, 12500.0, (0.24, 0.35)),
        ("Bandhan Archival File Folders Set", 480.0, 1200.0, (0.36, 0.48)),
        ("Mudra Ink Cartridge Combo", 1800.0, 4200.0, (0.28, 0.40)),
    ],
    "Accessories": [
        ("Kavach Surge Protector 8-Socket", 850.0, 2100.0, (0.34, 0.45)),
        ("Vajra USB-C Multiport Hub", 1600.0, 4200.0, (0.32, 0.44)),
        ("Sparsh Wireless Mechanical Keyboard", 2400.0, 6200.0, (0.28, 0.40)),
        ("Gati Ergonomic Wireless Mouse", 950.0, 2900.0, (0.32, 0.44)),
        ("Yatra Anti-Theft Laptop Backpack", 1750.0, 4500.0, (0.34, 0.45)),
        ("Surya LED Rechargeable Desk Lamp", 1100.0, 2800.0, (0.35, 0.46)),
        ("Shakti 20000mAh Fast Powerbank", 1650.0, 3600.0, (0.30, 0.42)),
    ],
    "Appliances": [
        ("Vayu HEPA Air Purifier Pro", 9800.0, 22500.0, (0.22, 0.34)),
        ("Monsoon Inverter Split AC 1.5T", 34000.0, 56000.0, (0.18, 0.27)),
        ("Shital Instant Water Dispenser", 6500.0, 14500.0, (0.24, 0.34)),
        ("ChaiMaster Commercial Coffee Brewer", 12500.0, 29000.0, (0.24, 0.35)),
        ("Pawan BLDC Ceiling Fan Smart", 3400.0, 6800.0, (0.26, 0.38)),
        ("Urja 1.5kVA Pure Sine UPS", 7800.0, 16500.0, (0.22, 0.32)),
    ],
}

RETURN_REASONS = [
    "Defective Product",
    "Damaged in Transit",
    "Wrong Item Delivered",
    "Quality Not as Expected",
    "Specification Mismatch",
]


def _generate_month_calendar(rng: random.Random) -> Tuple[List[date], List[float]]:
    """
    Build all dates from 2025-10-01 to 2026-11-30 (14 months) with Indian
    seasonal demand weights (Diwali Oct/Nov peaks & March FY-end surge).
    """
    start = date(2025, 10, 1)
    end = date(2026, 11, 30)
    dates: List[date] = []
    weights: List[float] = []

    monthly_multipliers = {
        (2025, 10): 1.35,  # Diwali festive season 2025
        (2025, 11): 1.25,
        (2025, 12): 1.10,
        (2026, 1): 0.90,
        (2026, 2): 0.88,
        (2026, 3): 1.22,   # Indian Financial Year End closing
        (2026, 4): 0.85,
        (2026, 5): 0.92,
        (2026, 6): 0.96,
        (2026, 7): 0.98,
        (2026, 8): 1.02,
        (2026, 9): 1.10,
        (2026, 10): 1.42,  # Peak Diwali / Q3 festive surge 2026
        (2026, 11): 1.28,
    }

    current = start
    while current <= end:
        dates.append(current)
        base_w = monthly_multipliers.get((current.year, current.month), 1.0)
        # Mild day-to-day jitter
        weights.append(base_w * rng.uniform(0.92, 1.08))
        current += timedelta(days=1)

    return dates, weights


def seed_database(force: bool = False) -> Dict[str, int]:
    """
    Populate SQLite with synthetic Indian-themed sales data if empty.

    Returns row counts inserted or existing counts when skipped.
    """
    init_db()
    rng = random.Random(SEED)

    session: Session = SessionLocal()
    try:
        existing_orders = int(session.scalar(select(func.count(Order.order_id))) or 0)
        if existing_orders >= TARGET_ORDERS and not force:
            logger.info(
                "Database already seeded with %d orders. Skipping regeneration.",
                existing_orders,
            )
            return {
                "regions": int(session.scalar(select(func.count(Region.region_id))) or 0),
                "customers": int(session.scalar(select(func.count(Customer.customer_id))) or 0),
                "products": int(session.scalar(select(func.count(Product.product_id))) or 0),
                "orders": existing_orders,
                "order_items": int(session.scalar(select(func.count(OrderItem.order_item_id))) or 0),
                "returns": int(session.scalar(select(func.count(ReturnRecord.return_id))) or 0),
            }

        if force:
            logger.info("Force re-seeding requested. Clearing existing sales tables.")
            session.query(ReturnRecord).delete()
            session.query(OrderItem).delete()
            session.query(Order).delete()
            session.query(Product).delete()
            session.query(Customer).delete()
            session.query(Region).delete()
            session.commit()

        logger.info("Seeding synthetic Indian sales dataset (seed=%d)...", SEED)

        # 1. Regions
        regions: List[Region] = []
        region_cities: Dict[int, List[str]] = {}
        for idx, (r_name, manager, cities) in enumerate(REGIONS_DATA, start=1):
            region = Region(region_id=idx, region_name=r_name, regional_manager=manager)
            regions.append(region)
            region_cities[idx] = cities
        session.add_all(regions)
        session.commit()

        # Regional demand weights (West & South commercial hubs slightly larger)
        region_ids = [1, 2, 3, 4, 5]
        region_weights = [0.22, 0.24, 0.14, 0.26, 0.14]  # N, S, E, W, C

        # 2. Customers (1,000)
        customers: List[Customer] = []
        customer_segments_by_id: Dict[int, str] = {}
        customer_region_by_id: Dict[int, int] = {}
        reg_start = date(2024, 1, 1)

        for cid in range(1, TARGET_CUSTOMERS + 1):
            segment = rng.choices(CUSTOMER_SEGMENTS, weights=SEGMENT_WEIGHTS, k=1)[0]
            r_id = rng.choices(region_ids, weights=region_weights, k=1)[0]
            city = rng.choice(region_cities[r_id])

            if segment == "Consumer":
                name = f"{rng.choice(INDIAN_FIRST_NAMES)} {rng.choice(INDIAN_LAST_NAMES)}"
            else:
                name = f"{rng.choice(INDIAN_COMPANY_PREFIXES)} {rng.choice(INDIAN_COMPANY_SUFFIXES)}"

            reg_date = reg_start + timedelta(days=rng.randint(0, 620))
            customers.append(
                Customer(
                    customer_id=cid,
                    customer_name=name,
                    customer_segment=segment,
                    region_id=r_id,
                    city=city,
                    registration_date=reg_date,
                )
            )
            customer_segments_by_id[cid] = segment
            customer_region_by_id[cid] = r_id

        session.bulk_save_objects(customers)
        session.commit()

        # 3. Products (100)
        products: List[Product] = []
        product_info: Dict[int, Tuple[str, float, float]] = {}  # pid -> (category, unit_cost, price)
        pid = 1
        variants = ["Standard", "Pro", "Plus", "Lite", "Enterprise"]
        categories = list(PRODUCT_TEMPLATES.keys())

        while pid <= TARGET_PRODUCTS:
            cat = categories[(pid - 1) % len(categories)]
            tmpl_name, min_p, max_p, (min_m, max_m) = rng.choice(PRODUCT_TEMPLATES[cat])
            variant = variants[(pid // len(categories)) % len(variants)]
            edition_num = (pid // (len(categories) * len(variants))) + 1
            product_name = (
                f"{tmpl_name} {variant}"
                if edition_num == 1
                else f"{tmpl_name} {variant} MK-{edition_num}"
            )

            selling_price = round(rng.uniform(min_p, max_p) / 10.0) * 10.0
            margin = rng.uniform(min_m, max_m)
            unit_cost = round(selling_price * (1.0 - margin), 2)

            products.append(
                Product(
                    product_id=pid,
                    product_name=product_name,
                    category=cat,
                    unit_cost=unit_cost,
                    selling_price=selling_price,
                )
            )
            product_info[pid] = (cat, unit_cost, selling_price)
            pid += 1

        session.bulk_save_objects(products)
        session.commit()

        # Higher-demand skew across products so top-5 rankings are realistic
        product_ids = list(range(1, TARGET_PRODUCTS + 1))
        product_weights = [1.0 + (2.5 / ((i % 20) + 1)) for i in range(TARGET_PRODUCTS)]

        # 4. Orders (50,000) & Order Items (~95,000)
        cal_dates, cal_weights = _generate_month_calendar(rng)
        order_batch: List[Dict] = []
        item_batch: List[Dict] = []
        return_candidates: List[Tuple[int, date, float, str]] = []

        next_item_id = 1
        statuses = ["Completed", "Shipped", "Processing", "Cancelled"]
        status_weights = [0.84, 0.08, 0.04, 0.04]

        # Segment discount ceilings + slight real-world policy exception tail
        segment_discount_opts: Dict[str, List[float]] = {
            "Consumer": [0.0, 0.0, 5.0, 8.0, 10.0, 12.0],
            "Small Business": [0.0, 5.0, 10.0, 12.0, 15.0],
            "Corporate": [5.0, 10.0, 12.0, 15.0, 18.0, 20.0],
            "Enterprise": [5.0, 10.0, 15.0, 20.0, 22.0, 25.0],
        }

        for oid in range(1, TARGET_ORDERS + 1):
            cid = rng.randint(1, TARGET_CUSTOMERS)
            segment = customer_segments_by_id[cid]
            o_date = rng.choices(cal_dates, weights=cal_weights, k=1)[0]
            status = rng.choices(statuses, weights=status_weights, k=1)[0]
            if segment in ("Corporate", "Enterprise"):
                pay_method = rng.choice(["NEFT/RTGS", "Credit Card", "Net Banking", "UPI"])
            else:
                pay_method = rng.choices(
                    PAYMENT_METHODS,
                    weights=[0.42, 0.16, 0.16, 0.12, 0.04, 0.10],
                    k=1,
                )[0]

            order_batch.append(
                {
                    "order_id": oid,
                    "customer_id": cid,
                    "order_date": o_date,
                    "order_status": status,
                    "payment_method": pay_method,
                }
            )

            num_items = rng.choices([1, 2, 3], weights=[0.42, 0.38, 0.20], k=1)[0]
            chosen_pids = rng.choices(product_ids, weights=product_weights, k=num_items)

            for chosen_pid in chosen_pids:
                cat, unit_cost, selling_price = product_info[chosen_pid]
                if segment in ("Corporate", "Enterprise"):
                    qty = rng.choices([1, 2, 3, 5, 8], weights=[0.30, 0.28, 0.20, 0.14, 0.08], k=1)[0]
                else:
                    qty = rng.choices([1, 2, 3], weights=[0.65, 0.25, 0.10], k=1)[0]

                disc = rng.choice(segment_discount_opts[segment])
                # Slight festive extra discount in Oct/Nov
                if o_date.month in (10, 11) and disc < 15.0 and rng.random() < 0.25:
                    disc += 2.0

                gross = qty * selling_price
                total_amt = round(gross * (1.0 - disc / 100.0), 2)
                cost_amt = round(qty * unit_cost, 2)

                item_batch.append(
                    {
                        "order_item_id": next_item_id,
                        "order_id": oid,
                        "product_id": chosen_pid,
                        "quantity": qty,
                        "unit_price": selling_price,
                        "discount_percentage": disc,
                        "total_amount": total_amt,
                        "cost_amount": cost_amt,
                    }
                )

                # Only completed orders can have returns; Electronics/Appliances have slightly higher return rates
                if status == "Completed":
                    base_ret_prob = 0.065 if cat in ("Electronics", "Appliances") else 0.032
                    # Make first few products slightly more distinctive for return rate questions
                    if chosen_pid in (1, 6, 11, 16):
                        base_ret_prob += 0.045
                    if rng.random() < base_ret_prob:
                        return_candidates.append((next_item_id, o_date, total_amt, cat))

                next_item_id += 1

            if len(order_batch) >= 5000:
                session.bulk_insert_mappings(Order, order_batch)
                session.bulk_insert_mappings(OrderItem, item_batch)
                session.commit()
                order_batch.clear()
                item_batch.clear()

        if order_batch:
            session.bulk_insert_mappings(Order, order_batch)
            session.bulk_insert_mappings(OrderItem, item_batch)
            session.commit()

        # 5. Return records
        return_batch: List[Dict] = []
        ret_statuses = ["Approved", "Processed", "Pending", "Rejected"]
        ret_weights = [0.45, 0.35, 0.12, 0.08]

        for rid, (oi_id, o_date, total_amt, _cat) in enumerate(return_candidates, start=1):
            days_later = rng.randint(2, 24)
            r_date = o_date + timedelta(days=days_later)
            r_status = rng.choices(ret_statuses, weights=ret_weights, k=1)[0]
            refund = 0.0 if r_status == "Rejected" else total_amt
            return_batch.append(
                {
                    "return_id": rid,
                    "order_item_id": oi_id,
                    "return_date": r_date,
                    "return_reason": rng.choice(RETURN_REASONS),
                    "refund_amount": refund,
                    "return_status": r_status,
                }
            )
            if len(return_batch) >= 2000:
                session.bulk_insert_mappings(ReturnRecord, return_batch)
                session.commit()
                return_batch.clear()

        if return_batch:
            session.bulk_insert_mappings(ReturnRecord, return_batch)
            session.commit()

        summary = {
            "regions": len(regions),
            "customers": TARGET_CUSTOMERS,
            "products": TARGET_PRODUCTS,
            "orders": TARGET_ORDERS,
            "order_items": next_item_id - 1,
            "returns": len(return_candidates),
        }
        logger.info("Synthetic database seeding complete: %s", summary)
        return summary
    finally:
        session.close()


if __name__ == "__main__":
    result = seed_database()
    print("Seeded database:", result)
