---
policy_id: access-control-policy
title: Access Control Policy
version: 6.3
owner: Information Security
effective: 2026-09-01
---

# Access Control Policy

## 1. Principle

Access is granted on least privilege and for the shortest period that allows
the work to be done. Any grant that cannot be justified against a named piece
of work is refused.

## 2. Remote access (VPN)

Permanent employees are granted remote access on request, with no further
approval, once device compliance has been confirmed. Contractors and interns
require line manager approval for remote access, recorded against the
engagement, because their access is scoped to the duration of the engagement.

## 3. Local administrator rights

Local administrator rights on a company device are never granted by the service
desk. Every request is referred to the security team, which may grant
time-boxed rights where a developer toolchain genuinely requires them. This
applies to all grades, including managers.

## 4. Production system access

Access to production systems, including production databases, production
clusters and production secrets, is referred to the security team in every
case. Contractors and interns are not eligible for production access under any
circumstances and such requests are declined at the service desk without
referral.

## 5. Source control organisation access

Permanent employees are added to the engineering source control organisation on
request. Contractors are added only after their manager confirms the
repositories in scope, so these requests are referred for manager approval.

## 6. When an entitlement system is unavailable

Where the service desk cannot confirm employment type or device compliance
because an upstream system is unavailable, the request must be escalated to a
human reviewer. It must never be declined on the basis of missing information,
and it must never be approved on the assumption that the missing check would
have passed.
