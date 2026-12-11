"""Fake (synthetic) entity values. No real personal data is ever used."""
from __future__ import annotations

import random

FIRST = ["Aarav", "Maria", "John", "Sofia", "Liam", "Ananya", "Chen", "Fatima", "Noah", "Elena",
         "Ravi", "Olivia", "Kenji", "Amara", "Lucas", "Meera", "Omar", "Grace", "Diego", "Isha"]
LAST = ["Sharma", "Garcia", "Smith", "Rossi", "Nguyen", "Patel", "Kim", "Hassan", "Brown", "Petrov",
        "Reddy", "Johnson", "Tanaka", "Okafor", "Silva", "Iyer", "Khan", "Miller", "Lopez", "Das"]
PRODUCTS = ["NovaHub", "NovaCam", "NovaThermo"]
PLANS = ["Basic", "Plus", "Premium"]
CITIES = ["Austin", "Pune", "Toronto", "Leeds", "Denver", "Chennai", "Dublin", "Seattle", "Sydney", "Lyon"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]


def sample_entities(rng: random.Random) -> dict:
    first, last = rng.choice(FIRST), rng.choice(LAST)
    return {
        "name": f"{first} {last}",
        "order_id": f"ORD-{rng.randint(100000, 999999)}",
        "amount": f"${rng.randint(5, 299)}.{rng.choice(['00', '49', '99'])}",
        "date": f"{rng.choice(MONTHS)} {rng.randint(1, 28)}",
        "product": rng.choice(PRODUCTS),
        "plan": rng.choice(PLANS),
        "email": f"{first.lower()}.{last.lower()}{rng.randint(1, 99)}@example.com",
        "city": rng.choice(CITIES),
    }
