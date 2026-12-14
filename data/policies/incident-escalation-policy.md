---
policy_id: incident-escalation-policy
title: Incident and Escalation Policy
version: 3.4
owner: Service Management
effective: 2026-05-20
---

# Incident and Escalation Policy

## 1. What is an incident

An unplanned interruption to a service, or a reduction in its quality. A device
that will not start, a login that fails, a network outage and a lost or stolen
device are all incidents. A request for something new is not an incident, even
when it is urgent.

## 2. Severity

| Severity | Definition                                              | Target response |
| -------- | ------------------------------------------------------- | --------------- |
| Sev 1    | Multiple users cannot work, or data loss is in progress  | 15 minutes      |
| Sev 2    | One user cannot work at all                              | 1 hour          |
| Sev 3    | One user is degraded but working                         | 1 business day  |
| Sev 4    | Cosmetic or informational                                | 5 business days |

## 3. Escalation path

Incidents are not resolved by the automated service desk. Every incident is
routed to a human queue: Sev 1 and Sev 2 to the on-call service desk engineer,
Sev 3 and Sev 4 to the standard queue. Lost and stolen devices are additionally
routed to the security team so that the device can be wiped remotely.

## 4. Automation boundary

The automated service desk assesses entitlement questions only. It does not
diagnose faults, does not instruct employees to perform recovery steps, and
does not close incidents. Where a request mixes an incident with an entitlement
question, the incident takes precedence and the whole ticket is escalated.
