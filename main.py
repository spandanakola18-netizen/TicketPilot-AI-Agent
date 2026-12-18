
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types


# =====================================================
# 1. GEMINI API CONNECTION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file!")

client = genai.Client(api_key=api_key)

MODEL_ID = "gemini-3.5-flash-lite"

MAX_TOOL_ROUNDS = 5
MAX_API_ATTEMPTS = 4

MIN_REQUEST_INTERVAL = 5
last_request_time = 0.0


# =====================================================
# 2. SAMPLE ORDERS DATABASE
# =====================================================

ORDERS_DB = {
    "A123": {
        "order_id": "A123",
        "status": "shipped",
        "carrier": "BlueDart",
        "eta": "2026-12-20"
    },

    "A124": {
        "order_id": "A124",
        "status": "delivered",
        "carrier": "Delhivery",
        "eta": "2026-12-15"
    },

    "A125": {
        "order_id": "A125",
        "status": "delivered",
        "carrier": "DTDC",
        "eta": "2026-12-14"
    },

    "A126": {
        "order_id": "A126",
        "status": "processing",
        "carrier": None,
        "eta": "2026-12-22"
    },

    "A127": {
        "order_id": "A127",
        "status": "cancelled",
        "carrier": None,
        "eta": None
    }
}


# =====================================================
# 3. CUSTOMERS DATABASE
# =====================================================

CUSTOMERS_DB = {
    "customer1@gmail.com": {
        "name": "Priya",
        "order_id": "A127"
    },

    "customer2@gmail.com": {
        "name": "Rahul",
        "order_id": "A123"
    },

    "customer3@gmail.com": {
        "name": "Anjali",
        "order_id": None
    },

    "customer4@gmail.com": {
        "name": "Kiran",
        "order_id": "A124"
    }
}


# =====================================================
# 4. ORDER STATUS TOOL
# =====================================================

def lookup_order_status(order_id: str) -> dict:

    if not order_id or not order_id.strip():
        return {
            "order_id": order_id,
            "status": "order ID missing"
        }

    order_id = order_id.strip().upper()

    order = ORDERS_DB.get(order_id)

    if not order:
        return {
            "order_id": order_id,
            "status": "not found"
        }

    return order


# =====================================================
# 5. CUSTOMER LOOKUP TOOL
# =====================================================

def lookup_customer(email: str) -> dict:

    if not email or not email.strip():
        return {
            "email": email,
            "status": "email missing"
        }

    email = email.strip().lower()

    customer = CUSTOMERS_DB.get(email)

    if not customer:
        return {
            "email": email,
            "status": "customer not found"
        }

    return customer


# =====================================================
# 6. TICKET CLASSIFICATION TOOL
# =====================================================

def classify_ticket_category(text: str) -> str:

    text = (text or "").lower()

    billing_keywords = [
        "refund",
        "payment",
        "money",
        "charged",
        "billing",
        "deducted",
        "double charged"
    ]

    product_keywords = [
        "wrong product",
        "wrong item",
        "incorrect product",
        "different product",
        "damaged product",
        "defective product",
        "broken product",
        "missing item"
    ]

    bug_keywords = [
        "error",
        "crash",
        "bug",
        "not working",
        "login",
        "website"
    ]

    shipping_keywords = [
        "delivery",
        "shipping",
        "package",
        "delayed",
        "delivered",
        "tracking",
        "not received",
        "where is my order"
    ]

    if any(word in text for word in billing_keywords):
        return "billing"

    elif any(word in text for word in product_keywords):
        return "product_issue"

    elif any(word in text for word in bug_keywords):
        return "bug"

    elif any(word in text for word in shipping_keywords):
        return "shipping"

    else:
        return "other"


# =====================================================
# 7. REFUND ELIGIBILITY TOOL
# =====================================================

def check_refund_eligibility(order_id: str) -> dict:

    if not order_id or not order_id.strip():
        return {
            "order_id": order_id,
            "status": "order ID missing",
            "refund_eligible": False
        }

    order_id = order_id.strip().upper()

    order = ORDERS_DB.get(order_id)

    if not order:
        return {
            "order_id": order_id,
            "status": "not found",
            "refund_eligible": False
        }

    eligible = order["status"] == "cancelled"

    return {
        "order_id": order_id,
        "status": order["status"],
        "refund_eligible": eligible
    }


# =====================================================
# 8. TOOL REGISTRY
# =====================================================

TOOL_REGISTRY = {
    "lookup_order_status": lookup_order_status,
    "lookup_customer": lookup_customer,
    "classify_ticket_category": classify_ticket_category,
    "check_refund_eligibility": check_refund_eligibility
}


# =====================================================
# 9. SYSTEM PROMPT
# =====================================================

SYSTEM_PROMPT = """
You are TicketPilot, an AI customer support triage agent.

Your job is to read support tickets,
gather information using Python tools,
classify tickets, and draft helpful replies.

RULES:

1. Always use classify_ticket_category.

2. If a ticket contains an order ID,
   use lookup_order_status.

3. If a ticket contains a customer email
   and customer details are useful,
   use lookup_customer.

4. If the customer requests a refund
   and an order ID is provided,
   use check_refund_eligibility.

5. For refund requests, check order status
   and refund eligibility before replying.

6. You can call multiple tools when needed.

7. Never invent order details.

8. Never promise a refund unless the
   refund eligibility tool confirms it.

9. If information is missing,
   ask the customer for it.

10. Write short, polite and helpful replies.

11. Never invent delivery dates,
    customer details or business hours.

AVAILABLE CATEGORIES:

- billing
- shipping
- bug
- product_issue
- other

FINAL RESPONSE FORMAT:

Category: [suggested category]

Draft Reply: [short customer response]
"""


# =====================================================
# 10. API REQUEST PACING AND RETRY
# =====================================================

def wait_before_request():

    global last_request_time

    elapsed = time.monotonic() - last_request_time

    remaining = MIN_REQUEST_INTERVAL - elapsed

    if remaining > 0:
        time.sleep(remaining)

    last_request_time = time.monotonic()


def generate_with_retry(contents, config):

    for attempt in range(MAX_API_ATTEMPTS):

        wait_before_request()

        try:

            return client.models.generate_content(
                model=MODEL_ID,
                contents=contents,
                config=config
            )

        except errors.ClientError as exc:

            if getattr(exc, "code", None) == 429:

                message = str(exc).lower()

                if any(word in message for word in [
                    "per day",
                    "perday",
                    "requestsperday",
                    "daily quota"
                ]):
                    raise RuntimeError(
                        "Gemini daily quota exhausted. "
                        "Wait for quota reset."
                    ) from exc

                if attempt == MAX_API_ATTEMPTS - 1:
                    raise RuntimeError(
                        "Gemini rate limit reached. "
                        "Please wait and try again later."
                    ) from exc

                wait_seconds = 30 * (attempt + 1)

                print(
                    f"429 quota/rate limit. "
                    f"Waiting {wait_seconds} seconds..."
                )

                time.sleep(wait_seconds)

            else:
                raise

        except errors.ServerError as exc:

            if attempt == MAX_API_ATTEMPTS - 1:
                raise

            wait_seconds = 2 ** (attempt + 1)

            print(
                f"Server error. Retrying in {wait_seconds} seconds..."
            )

            time.sleep(wait_seconds)

    raise RuntimeError("API request failed.")


# =====================================================
# 11. MULTI-TOOL CALLING AGENT
# =====================================================

def run_tool_agent(ticket):

    subject = ticket.get("subject", "")
    body = ticket.get("body", "")
    email = ticket.get("customer_email", "")
    order_id = ticket.get("order_id", "")

    ticket_text = f"""
Ticket ID: {ticket.get("id", "Unknown")}

Subject: {subject}

Customer Complaint: {body}

Customer Email: {email}

Order ID: {order_id}
"""

    print("\nProcessing Ticket:", ticket.get("id"))

    tools_called = []

    config = types.GenerateContentConfig(

        system_instruction=SYSTEM_PROMPT,

        tools=[
            lookup_order_status,
            lookup_customer,
            classify_ticket_category,
            check_refund_eligibility
        ],

        automatic_function_calling=(
            types.AutomaticFunctionCallingConfig(
                disable=True
            )
        )
    )

    contents = [ticket_text]

    for step in range(MAX_TOOL_ROUNDS):

        print(f"\n--- TOOL ROUND {step + 1} ---")

        response = generate_with_retry(
            contents,
            config
        )

        function_calls = response.function_calls or []

        # Agent completed its work
        if not function_calls:

            print("\nAgent completed the ticket.")

            return {
                "category_and_reply": (
                    response.text or "No final response generated."
                ),
                "tools_called": tools_called,
                "status": "completed"
            }

        # Save Gemini function-call message
        if response.candidates and response.candidates[0].content:

            contents.append(
                response.candidates[0].content
            )

        tool_parts = []

        # Execute requested tools
        for call in function_calls:

            name = call.name
            args = dict(call.args or {})

            print("\nCalling Tool:", name)
            print("Arguments:", args)

            if name in TOOL_REGISTRY:

                try:
                    result = TOOL_REGISTRY[name](**args)

                except Exception as exc:

                    result = {
                        "error": str(exc)
                    }

            else:

                result = {
                    "error": "Unknown tool"
                }

            tools_called.append(name)

            print(
                "Tool Result:",
                json.dumps(result, ensure_ascii=False)
            )

            tool_parts.append(
                types.Part.from_function_response(
                    name=name,
                    response={
                        "result": result
                    }
                )
            )

        # Send tool results back to Gemini
        contents.append(
            types.Content(
                role="user",
                parts=tool_parts
            )
        )

    # Safety cap reached
    print("\nWARNING: Maximum tool-call rounds reached!")

    return {
        "category_and_reply": (
            "Agent stopped because the maximum "
            "tool-call rounds were reached."
        ),
        "tools_called": tools_called,
        "status": "safety_cap_reached"
    }


# =====================================================
# 12. PROCESS ALL SUPPORT TICKETS
# =====================================================

def process_all_tickets():

    tickets_file = BASE_DIR / "tickets.json"

    try:

        with open(
            tickets_file,
            "r",
            encoding="utf-8"
        ) as file:

            tickets = json.load(file)

    except FileNotFoundError:

        print("ERROR: tickets.json file not found!")
        return

    except json.JSONDecodeError:

        print("ERROR: Invalid JSON format!")
        return

    if not isinstance(tickets, list):

        print("ERROR: tickets.json must contain a list!")
        return

    print("\n================================")
    print("       TICKETPILOT AI AGENT")
    print("================================")

    completed_count = 0
    failed_count = 0

    for ticket in tickets:

        print("\n" + "=" * 55)

        print("TICKET ID:", ticket.get("id"))

        print("SUBJECT:", ticket.get("subject"))

        try:

            result = run_tool_agent(ticket)

            print("\nCATEGORY AND DRAFT REPLY:")

            print(result["category_and_reply"])

            print("\nTOOLS CALLED:")

            print(result["tools_called"])

            print("\nSTATUS:")

            print(result["status"])

            if result["status"] == "completed":
                completed_count += 1
            else:
                failed_count += 1

        except Exception as exc:

            failed_count += 1

            print("\nERROR PROCESSING TICKET:")
            print(str(exc))

            if "daily quota exhausted" in str(exc).lower():

                print(
                    "\nStopping because Gemini daily quota "
                    "appears to be exhausted."
                )

                break

    print("\n================================")
    print("TICKET PROCESSING SUMMARY")
    print("Completed:", completed_count)
    print("Failed / stopped:", failed_count)
    print("================================")


# =====================================================
# 13. MAIN PROGRAM
# =====================================================

if __name__ == "__main__":

    process_all_tickets()
