# Transcript Quality & Diversity Report

Total conversations evaluated: **300**

## 1. Intent coverage

| Intent | Count |
|---|---|
| billing_inquiry | 30 |
| cancel_subscription | 30 |
| complaint | 30 |
| delivery_address_change | 30 |
| order_status | 30 |
| password_reset | 30 |
| plan_upgrade | 30 |
| refund_request | 30 |
| technical_issue | 30 |
| update_account_info | 30 |

- Missing intents: none
- Scenario coverage: 30/30
- Personas: {'confused': 62, 'casual': 58, 'rushed': 72, 'polite': 60, 'frustrated': 48}
- Resolutions: {'escalated': 90, 'resolved': 200, 'pending': 10}

## 2. Structural validation

- Conversations with issues: **0**
- Issue breakdown: none

## 3. Linguistic diversity (customer turns)

- distinct-1 / distinct-2 / distinct-3: 0.036 / 0.1441 / 0.2345
- Average turns per call: 8.51
- Average customer words per call: 39.8

Mean pairwise similarity within each intent (lower = more varied):

| Intent | Similarity |
|---|---|
| billing_inquiry | 0.2167 |
| cancel_subscription | 0.1936 |
| complaint | 0.2678 |
| delivery_address_change | 0.2136 |
| order_status | 0.2074 |
| password_reset | 0.2122 |
| plan_upgrade | 0.2276 |
| refund_request | 0.2251 |
| technical_issue | 0.2628 |
| update_account_info | 0.229 |

## 4. Duplicate / repetition analysis

- Exact duplicates: **0**
- Near duplicates (cosine >= 0.95): **0**

## 5. Intent-label consistency (cross-validated TF-IDF + Logistic Regression)

- Accuracy: **1.0**, macro-F1: **1.0**

| Intent | F1 |
|---|---|
| billing_inquiry | 1.0 |
| cancel_subscription | 1.0 |
| complaint | 1.0 |
| delivery_address_change | 1.0 |
| order_status | 1.0 |
| password_reset | 1.0 |
| plan_upgrade | 1.0 |
| refund_request | 1.0 |
| technical_issue | 1.0 |
| update_account_info | 1.0 |

- Suspected mislabeled / ambiguous samples: **0**

## 6. Notes

- Very high consistency can also mean low diversity (templated text). Read this table together with Section 3.
- Review flagged samples manually before using the data for real model training.
