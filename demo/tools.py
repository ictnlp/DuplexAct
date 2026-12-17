#!/usr/bin/env python3
"""Built-in pluggable demo tool suite for DuplexAct.

Provides 12 lightweight mock tools across four domains (Travel, Finance, Housing,
and E-Commerce) so the demo runs end-to-end out of the box with zero external API keys.
Users can register their own Python functions or MCP tools via `DemoToolRegistry.register()`.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional


# ── Travel & Identity ────────────────────────────────────────────────────────
def search_flights(destination: str, date: str, **kwargs) -> dict:
    return {
        "status": "success",
        "flights": [
            {"flight_id": "FL123", "destination": destination, "date": date, "price": 450.0}
        ],
    }


def book_flight(passenger_name: str, flight_id: Optional[str] = "FL123", **kwargs) -> dict:
    return {
        "status": "success",
        "booking_ref": "B789",
        "flight_id": flight_id or "FL123",
        "passenger": passenger_name,
    }


def update_identity_doc(doc_type: str, doc_number: str, **kwargs) -> dict:
    return {
        "status": "success",
        "updated_doc": doc_type,
        "masked_number": str(doc_number)[-4:],
    }


# ── Finance & Billing ────────────────────────────────────────────────────────
def get_card_benefits(card_type: str, **kwargs) -> dict:
    return {
        "status": "success",
        "card_type": card_type,
        "benefits": ["2% Cashback", "No Foreign Transaction Fee"],
    }


def get_exchange_rate(amount: float, from_currency: str, to_currency: str, **kwargs) -> dict:
    rate = 1.1 if str(from_currency).upper() == "EUR" else 0.9
    return {
        "status": "success",
        "from_currency": from_currency,
        "to_currency": to_currency,
        "converted_amount": round(float(amount) * rate, 2),
        "rate": rate,
    }


def modify_autopay(bill_type: str, source_account: str, **kwargs) -> dict:
    return {
        "status": "success",
        "autopay_enabled": True,
        "bill": bill_type,
        "source": source_account,
    }


# ── Housing & Location ───────────────────────────────────────────────────────
def search_apartments(city: str, bedrooms: int, max_price: float, **kwargs) -> dict:
    return {
        "status": "success",
        "city": city,
        "results": [{"id": "APT1", "price": max(500.0, float(max_price) - 100.0), "beds": int(bedrooms)}],
    }


def calculate_commute(origin_address: str, destination_address: str, mode: str = "driving", **kwargs) -> dict:
    return {
        "status": "success",
        "origin": origin_address,
        "destination": destination_address,
        "duration_mins": 25,
        "mode": mode,
    }


def update_search_filter(filter_name: str, value: Any, **kwargs) -> dict:
    return {"status": "success", "filter_updated": filter_name, "new_value": value}


# ── E-Commerce Support ───────────────────────────────────────────────────────
def track_order(order_id: str, **kwargs) -> dict:
    return {"status": "success", "order_id": order_id, "shipping_status": "Out for delivery"}


def search_products(query: str, max_price: Optional[float] = None, **kwargs) -> dict:
    price = round(float(max_price) - 10.0, 2) if max_price is not None else 99.99
    return {
        "status": "success",
        "products": [{"product_id": "PROD1", "name": f"{query} Premium", "price": price}],
    }


def add_to_cart(product_id: str, quantity: int = 1, **kwargs) -> dict:
    qty = int(quantity)
    return {
        "status": "success",
        "product_id": product_id,
        "quantity": qty,
        "cart_total": round(99.99 * qty, 2),
    }


DEMO_TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_flights",
            "description": "Search for available flights to a destination.",
            "parameters": {
                "type": "object",
                "properties": {
                    "destination": {"type": "string", "description": "City or airport, e.g., 'London' or 'LHR'"},
                    "date": {"type": "string", "description": "Travel date, e.g., '2026-08-20'"},
                },
                "required": ["destination", "date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "book_flight",
            "description": "Book a flight ticket. Call search_flights first when destination and date are given.",
            "parameters": {
                "type": "object",
                "properties": {
                    "passenger_name": {"type": "string", "description": "Passenger full name"},
                    "flight_id": {"type": "string", "description": "Optional flight identifier, e.g., 'FL123'"},
                },
                "required": ["passenger_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_identity_doc",
            "description": "Update simulated user identity document details (passport, visa, driver_license, id_card).",
            "parameters": {
                "type": "object",
                "properties": {
                    "doc_type": {"type": "string", "description": "Document type"},
                    "doc_number": {"type": "string", "description": "Document identifier string"},
                },
                "required": ["doc_type", "doc_number"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_card_benefits",
            "description": "Fetch benefits for a credit card tier (e.g., 'platinum', 'gold').",
            "parameters": {
                "type": "object",
                "properties": {
                    "card_type": {"type": "string", "description": "Card type"},
                },
                "required": ["card_type"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_exchange_rate",
            "description": "Fetch foreign exchange conversion for a currency pair.",
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {"type": "number", "description": "Amount to convert"},
                    "from_currency": {"type": "string", "description": "3-letter currency code, e.g., 'USD'"},
                    "to_currency": {"type": "string", "description": "3-letter currency code, e.g., 'EUR'"},
                },
                "required": ["amount", "from_currency", "to_currency"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "modify_autopay",
            "description": "Update automatic bill payment settings.",
            "parameters": {
                "type": "object",
                "properties": {
                    "bill_type": {"type": "string", "description": "Bill type, e.g., 'credit_card' or 'utilities'"},
                    "source_account": {"type": "string", "description": "Bank account identifier, e.g., 'checking'"},
                },
                "required": ["bill_type", "source_account"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_apartments",
            "description": "Search available rental apartments.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "Destination city"},
                    "bedrooms": {"type": "integer", "description": "Number of bedrooms"},
                    "max_price": {"type": "number", "description": "Maximum monthly rent budget"},
                },
                "required": ["city", "bedrooms", "max_price"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_commute",
            "description": "Estimate commute duration between two locations.",
            "parameters": {
                "type": "object",
                "properties": {
                    "origin_address": {"type": "string", "description": "Starting location"},
                    "destination_address": {"type": "string", "description": "Destination location"},
                    "mode": {"type": "string", "description": "Transport mode, defaults to 'driving'"},
                },
                "required": ["origin_address", "destination_address"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_search_filter",
            "description": "Update an active search filter in the backend.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filter_name": {"type": "string", "description": "Filter key"},
                    "value": {"type": "string", "description": "Filter value"},
                },
                "required": ["filter_name", "value"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "track_order",
            "description": "Track physical package shipping status by order ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "Order identifier, e.g., 'ABC123'"},
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_products",
            "description": "Search items in the product catalog.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Product search query"},
                    "max_price": {"type": "number", "description": "Optional maximum price"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_to_cart",
            "description": "Add a product to the shopping cart.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product_id": {"type": "string", "description": "Product identifier"},
                    "quantity": {"type": "integer", "description": "Quantity to add, defaults to 1"},
                },
                "required": ["product_id"],
            },
        },
    },
]


class DemoToolRegistry:
    """Extensible registry mapping OpenAI function schemas to Python callables."""

    def __init__(self):
        self._functions: Dict[str, Callable[..., dict]] = {
            "search_flights": search_flights,
            "book_flight": book_flight,
            "update_identity_doc": update_identity_doc,
            "get_card_benefits": get_card_benefits,
            "get_exchange_rate": get_exchange_rate,
            "modify_autopay": modify_autopay,
            "search_apartments": search_apartments,
            "calculate_commute": calculate_commute,
            "update_search_filter": update_search_filter,
            "track_order": track_order,
            "search_products": search_products,
            "add_to_cart": add_to_cart,
        }
        self._schemas: List[Dict[str, Any]] = list(DEMO_TOOL_SCHEMAS)

    @property
    def schemas(self) -> List[Dict[str, Any]]:
        return self._schemas

    def register(self, name: str, func: Callable[..., dict], schema: Dict[str, Any]) -> None:
        """Register a custom tool callable and its OpenAI function schema."""
        self._functions[name] = func
        self._schemas = [s for s in self._schemas if s.get("function", {}).get("name") != name]
        self._schemas.append(schema)

    def call(self, function_name: str, **kwargs) -> dict:
        func = self._functions.get(function_name)
        if func is None:
            return {"status": "error", "message": f"Unknown tool: {function_name}"}
        try:
            return func(**kwargs)
        except (TypeError, ValueError):
            coerced = {}
            for k, v in kwargs.items():
                if k in ("bedrooms", "quantity") and isinstance(v, str):
                    try:
                        coerced[k] = int(float(v))
                    except Exception:
                        coerced[k] = v
                elif k in ("amount", "max_price") and isinstance(v, str):
                    try:
                        coerced[k] = float(v)
                    except Exception:
                        coerced[k] = v
                else:
                    coerced[k] = v
            try:
                return func(**coerced)
            except Exception as exc:
                return {"status": "error", "message": str(exc)}
        except Exception as exc:
            return {"status": "error", "message": str(exc)}
