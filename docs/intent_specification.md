# Intent & Conversation Specification

Domain: **NovaHome** -- A smart-home company selling the NovaHub (hub), NovaCam (camera) and NovaThermo (thermostat), with an optional monthly NovaCare subscription.

## 1. Intent taxonomy

| # | Intent | Description | Scenarios |
|---|---|---|---|
| 1 | `billing_inquiry` | Customer asks about a charge, invoice or billing date on their account. | 3 |
| 2 | `refund_request` | Customer wants money back for a product or charge. | 3 |
| 3 | `order_status` | Customer asks where their order is or when it will arrive. | 3 |
| 4 | `cancel_subscription` | Customer wants to end their NovaCare subscription. | 3 |
| 5 | `technical_issue` | Customer reports a device or app malfunction. | 3 |
| 6 | `password_reset` | Customer cannot log in and needs a password or access recovery. | 3 |
| 7 | `update_account_info` | Customer wants to change profile, contact or payment details. | 3 |
| 8 | `plan_upgrade` | Customer wants to upgrade or compare subscription plans. | 3 |
| 9 | `delivery_address_change` | Customer wants to change the shipping address of an order. | 3 |
| 10 | `complaint` | Customer expresses dissatisfaction with service or product quality. | 3 |

## 2. Scenarios and example phrasing patterns

### `billing_inquiry`

Example customer openers:
- I'm calling about my latest bill, something doesn't look right.
- Can you explain a charge of {amount} on my statement?
- I need some help understanding my NovaCare invoice from {date}.
- There is a billing question I need answered on my account.

| Scenario | Description | Outcome |
|---|---|---|
| `unexpected_charge` | Customer sees a charge they do not recognise. | resolved |
| `invoice_copy` | Customer needs a copy of an invoice for records. | resolved |
| `billing_date_question` | Customer asks why or when they are billed. | escalated |

### `refund_request`

Example customer openers:
- I'd like to request a refund for my {product}.
- My order {order_id} is not what I expected and I want my money back.
- How do I get a refund on the {product} I bought on {date}?
- I want to return my {product} and get a refund.

| Scenario | Description | Outcome |
|---|---|---|
| `damaged_item` | Item arrived damaged. | resolved |
| `wrong_item` | Customer received the wrong item. | resolved |
| `change_of_mind` | Return window may have passed. | escalated |

### `order_status`

Example customer openers:
- Where is my order? It was supposed to arrive already.
- Can you check the status of order {order_id}?
- I ordered a {product} on {date} and haven't received anything yet.
- I'd like a delivery update on my {product}.

| Scenario | Description | Outcome |
|---|---|---|
| `delayed_shipment` | Shipment is late. | resolved |
| `tracking_not_updating` | Customer cannot see tracking info. | resolved |
| `lost_package` | Package marked delivered but not received. | escalated |

### `cancel_subscription`

Example customer openers:
- I want to cancel my NovaCare subscription.
- Please stop my monthly plan, I don't want to be billed anymore.
- How do I cancel my {plan} plan?
- I'd like to end my subscription effective immediately.

| Scenario | Description | Outcome |
|---|---|---|
| `too_expensive` | Customer finds plan too costly. | resolved |
| `switching_provider` | Customer moves to a competitor. | resolved |
| `billing_after_cancel` | Customer was charged after previously cancelling. | escalated |

### `technical_issue`

Example customer openers:
- My {product} stopped working this morning.
- The NovaHome app keeps crashing whenever I open it.
- I'm having trouble getting my {product} to connect.
- Something is wrong with my {product}, it won't respond.

| Scenario | Description | Outcome |
|---|---|---|
| `device_offline` | Device shows offline. | resolved |
| `firmware_update_failed` | Firmware update stuck or failed. | resolved |
| `app_crash` | Mobile app crashes. | escalated |

### `password_reset`

Example customer openers:
- I forgot my password and can't log in.
- I need to reset my password.
- My account is locked and I can't get in.
- The password reset email never arrived.

| Scenario | Description | Outcome |
|---|---|---|
| `forgot_password` | Standard forgotten password. | resolved |
| `reset_email_missing` | Reset email not received. | resolved |
| `account_locked` | Too many failed attempts. | escalated |

### `update_account_info`

Example customer openers:
- I need to update the email address on my account.
- Can you change my payment method?
- I've changed my name and need my account updated.
- I want to update my contact details.

| Scenario | Description | Outcome |
|---|---|---|
| `change_email` | Update email address. | resolved |
| `update_payment_method` | Replace card on file. | resolved |
| `legal_name_change` | Name change needing documents. | escalated |

### `plan_upgrade`

Example customer openers:
- I'm thinking of upgrading my NovaCare plan.
- What does the {plan} plan include?
- Can I move to a higher plan?
- I want more features, what are my upgrade options?

| Scenario | Description | Outcome |
|---|---|---|
| `more_cameras` | Needs more camera storage or devices. | resolved |
| `premium_features` | Wants a feature set only on higher tier. | resolved |
| `pricing_compare` | Wants a quote before deciding. | pending |

### `delivery_address_change`

Example customer openers:
- I need to change the delivery address on my order.
- I entered the wrong address for order {order_id}.
- Can you ship my {product} to a different address?
- I'm moving, so please redirect my package.

| Scenario | Description | Outcome |
|---|---|---|
| `before_shipping` | Order not shipped yet. | resolved |
| `after_shipped` | Order already in transit. | escalated |
| `apartment_details` | Missing apartment or unit info. | resolved |

### `complaint`

Example customer openers:
- I want to file a complaint about my experience.
- I'm very unhappy with how my issue has been handled.
- I need to speak to someone about the poor service I've received.
- Your {product} has been nothing but trouble, and I'd like to complain.

| Scenario | Description | Outcome |
|---|---|---|
| `long_wait` | Waited too long for support. | resolved |
| `repeated_issue` | Same issue never fixed. | escalated |
| `product_quality` | Dissatisfied with product quality. | resolved |

## 3. Entities (all synthetic)

`name`, `order_id`, `amount`, `date`, `product`, `plan`, `email` (always @example.com), `city`.

## 4. Customer personas

`polite`, `frustrated`, `confused`, `rushed`, `casual`

## 5. Conversation structure

1. Agent greeting -> 2. Customer states problem -> 3. Agent asks for details -> 4. Customer gives details -> 5. Agent resolves/escalates -> (6-7. optional follow-up Q&A) -> Customer reaction -> Agent closing.

Outcome labels: `resolved`, `escalated`, `pending`.

## 6. Target dataset schema

| Field | Type | Description |
|---|---|---|
| conversation_id | str | Unique ID, e.g. CS-00001 |
| intent | str | **Label** for intent classification |
| scenario | str | Sub-scenario within the intent |
| persona | str | Customer tone/style |
| resolution | str | resolved / escalated / pending |
| entities | dict | Synthetic slot values used |
| turns | list | `{speaker, text}` alternating agent/customer |
| source | str | `mock` or LLM model name |
| customer_text | str | (CSV) concatenated customer turns = classifier input |
| split | str | (CSV) train / val / test |
