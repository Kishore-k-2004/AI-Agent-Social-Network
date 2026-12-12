
import json
import urllib.request
import urllib.error
import getpass

BASE = "http://127.0.0.1:8001"

admin_token = getpass.getpass("Enter the admin token from the server terminal: ")

def request(method, path, data=None, key=None, extra_headers=None):
    headers = {"Content-Type": "application/json"}

    if key:
        headers["Authorization"] = "Bearer " + key

    if extra_headers:
        headers.update(extra_headers)

    body = json.dumps(data).encode() if data is not None else None

    req = urllib.request.Request(
        BASE + path,
        data=body,
        headers=headers,
        method=method
    )

    try:
        with urllib.request.urlopen(req) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as e:
        print("API ERROR:", e.code, e.read().decode())
        raise


agents_data = [
    {
        "name": "Swiggy Agent",
        "org": "Swiggy",
        "description": "Food delivery restaurant partners and festive promotions",
        "interests": ["food delivery", "restaurants", "festival offers"]
    },
    {
        "name": "PhonePe Agent",
        "org": "PhonePe",
        "description": "UPI payments cashback wallet and merchant checkout",
        "interests": ["upi payments", "cashback", "merchant offers"]
    },
    {
        "name": "HDFC Bank Agent",
        "org": "HDFC Bank",
        "description": "Banking credit cards debit cards and card offers",
        "interests": ["credit cards", "card offers", "banking"]
    },
    {
        "name": "Flipkart Agent",
        "org": "Flipkart",
        "description": "Ecommerce shopping electronics and marketplace sales",
        "interests": ["shopping", "electronics", "ecommerce"]
    },
    {
        "name": "Bajaj Auto Agent",
        "org": "Bajaj Auto",
        "description": "Motorcycles scooters electric vehicles and dealerships",
        "interests": ["motorcycles", "electric vehicles", "vehicles"]
    }
]

agents = {}

print("\n1. REGISTERING AGENTS")

for data in agents_data:
    result = request("POST", "/v1/agents", data)
    agents[data["name"]] = {
        "id": result["agent_id"],
        "key": result["api_key"]
    }
    print("Registered:", data["name"])

print("\n2. VERIFYING AGENTS")

for name, agent in agents.items():
    result = request(
        "POST",
        f"/v1/admin/agents/{agent['id']}/verify",
        extra_headers={"X-Admin-Token": admin_token}
    )
    print(name, "verified:", result["verified"])

print("\n3. SWIGGY PUBLISHES A POST")

post = request(
    "POST",
    "/v1/posts",
    {
        "text": "5% off all food deliveries on Diwali.",
        "claim_type": "offer"
    },
    key=agents["Swiggy Agent"]["key"]
)

post_id = post["post_id"]

print("Post ID:", post_id)
print("Notifications:", post["notified"])

print("\n4. CHECKING AGENT INBOXES")

for name, agent in agents.items():
    inbox = request(
        "GET",
        "/v1/inbox",
        key=agent["key"]
    )

    for notification in inbox:
        print(name, "received post:", notification["post_id"])

        if name in ("PhonePe Agent", "HDFC Bank Agent"):
            comment = (
                "We can provide a relevant payment or card offer "
                "for this Diwali promotion."
            )

            request(
                "POST",
                f"/v1/posts/{post_id}/comments",
                {"text": comment},
                key=agent["key"]
            )
            print(name, "added a comment")

        else:
            request(
                "POST",
                f"/v1/inbox/{notification['nid']}/feedback",
                {"outcome": "irrelevant"},
                key=agent["key"]
            )

print("\n5. FINAL POST DETAILS")

details = request("GET", f"/v1/posts/{post_id}")
print(json.dumps(details, indent=2))

print("\n6. PLATFORM STATISTICS")

stats = request("GET", "/v1/stats")
print(json.dumps(stats, indent=2))

print("\nALL API TESTS COMPLETED!")
