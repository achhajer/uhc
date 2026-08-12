# UHC Choice Plus Bronze 2026

> **Synthetic/demo plan document.** This file is prototype plan-level knowledge for the UnitedHealthcare benefits voice-agent demo. It is not an official UnitedHealthcare certificate of coverage and contains no member information.

## Document Metadata

- Plan name: UHC Choice Plus Bronze
- Plan code: `UHC-CHOICE-BRONZE-2026-AZ`
- Plan year: 2026
- Effective date: 2026-01-01
- Termination date: None in this demo dataset
- Active document: Yes
- Document version: 2026.1-demo

The authenticated member's structured plan record is authoritative for eligibility, current deductible progress, current out-of-pocket progress, exact coverage, cost sharing, provider network status, appointment availability, and booking state. This document supplies explanatory conditions, limitations, definitions, and process guidance.

## Plan Overview

UHC Choice Plus Bronze is a demonstration Choice Plus plan with broad network access. Members should use in-network providers when possible. Exact member responsibility depends on the structured coverage rule, allowed amount, deductible progress, and out-of-pocket progress for the member and service.

The plan document does not calculate a member's cost. For a current dollar estimate, use the structured coverage and cost tools.

## Deductible

- Individual annual deductible: **$4,000**.
- The deductible is the amount the member pays before the plan's normal cost-sharing begins for benefits that are subject to the deductible.
- Deductible progress is member-specific and must come from the authenticated member record.
- A copay or coinsurance value in this document never overrides a current structured result.

## Out-of-Pocket Maximum

- Individual annual out-of-pocket maximum: **$8,000**.
- The out-of-pocket maximum limits eligible in-network member cost sharing after the member's current accumulated amount is applied.
- The current amount remaining is member-specific and must come from structured member data.
- Premiums, non-covered services, and amounts outside the plan's eligible rules may not count toward the maximum.

## Primary Care

- Demonstration primary-care copay: **$35** when the applicable structured rule uses the plan's primary-care copay.
- The member should use an in-network primary-care provider and confirm that the selected service is covered.
- Preventive services may follow different cost-sharing rules when eligibility requirements are met.

## Specialist Care

- Demonstration specialist copay: **$60** when the applicable structured rule uses the plan's specialist copay.
- A referral is generally not required for ordinary Choice Plus specialist access, but a provider order or clinical documentation can still be required for a particular service.
- A specialist visit and a procedure performed during that visit can have separate coverage rules.

## Diagnostic Imaging

Diagnostic imaging must be medically necessary and performed by an eligible provider or facility.

- Knee MRI without contrast, `CPT-73721`: covered in the seeded structured data, **30% coinsurance**, prior authorization required.
- Lumbar-spine MRI without contrast, `CPT-72148`: **30% coinsurance**, prior authorization required in the seeded structured data.
- Complete transthoracic echocardiography, `CPT-93306`: **30% coinsurance**, prior authorization required in the seeded structured data.
- A generic request for an MRI is not enough to select a body part or code. The assistant must clarify the body part before using structured coverage data.
- The imaging facility and site of service can affect authorization and member responsibility.

## Laboratory Services

Laboratory services must be medically necessary and ordered by an eligible clinician. In-network laboratory locations are preferred. Coverage and cost sharing depend on the specific laboratory procedure, setting, and structured plan rule; this document does not invent a laboratory copay or coinsurance value.

## Emergency Care

For a possible emergency, call 911 or use the nearest emergency facility. Do not wait for benefit verification. Emergency stabilization should not be delayed because of an authorization question. Emergency coverage and member responsibility are determined by the applicable structured rule and claim processing.

## Urgent Care

Urgent care is intended for conditions that need prompt attention but are not life-threatening. Use an in-network urgent-care location when practical. A member with emergency symptoms should use emergency care instead of waiting for an urgent-care appointment.

## Hospitalization

Planned inpatient admissions generally require advance review or authorization. The admitting provider or facility should begin the authorization process before a scheduled admission. Emergency admission and stabilization should proceed without waiting for a voice-agent decision.

## Outpatient Surgery

Planned surgery must be medically necessary, performed at an eligible facility, and reviewed when prior authorization is required.

- Total knee arthroplasty, `CPT-27447`: **30% coinsurance**, covered and prior authorization required in the seeded structured data.
- Total hip arthroplasty, `CPT-27130`: **30% coinsurance**, covered and prior authorization required in the seeded structured data.
- The facility, surgeon, anesthesia, and related services can have separate coverage and network checks.

## Physical Therapy

- Demonstration outpatient physical-therapy limit: **15 visits per calendar year**.
- The limit applies to visits that the plan recognizes as physical therapy under the benefit. The provider should verify the remaining count before treatment continues.
- A physician or other eligible clinician order may be required even when a formal Choice Plus referral is not required.
- Additional authorization may be required for an extended course of treatment.

## Rehabilitation

Occupational therapy, speech therapy, and other rehabilitation services are subject to their own benefit rules and medical-necessity review. The physical-therapy limit above must not be reused as a limit for every rehabilitation service. Ask for the specific service before checking a structured rule.

## Mental Health

Behavioral-health services must be medically necessary and provided through an eligible provider. Routine outpatient care, higher levels of care, and facility-based care may have different authorization or network requirements. The exact current cost share must come from structured coverage data.

## Preventive Services

Eligible preventive services received from an in-network provider may have no member cost sharing when the service meets the plan's preventive requirements. The seeded structured data marks behavioral-health screening `CPT-96127` with a **$0 copay**. Diagnostic services are not automatically preventive merely because they occur during a preventive visit.

## Prior Authorization

Prior authorization is advance review of a service against plan and medical-necessity requirements. It is not a guarantee of payment.

For this demonstration plan, the seeded structured rules require prior authorization for knee MRI `CPT-73721`, lumbar MRI `CPT-72148`, echocardiography `CPT-93306`, total knee arthroplasty `CPT-27447`, and total hip arthroplasty `CPT-27130`. The ordering provider or facility generally submits the request. The member should ask whether the authorization is approved before a planned service.

## Referral Requirements

Choice Plus access generally does not require a primary-care referral to see a specialist. A referral or order can still be required by a particular service, facility, or clinical program. Physical therapy may require a provider order and may be subject to the visit limit and authorization review.

## Network Requirements

Use providers and facilities listed as in network for the member's plan. Network status is a structured fact and must be checked for the specific provider, facility, and service date. A provider being in network does not make every service covered.

## Out-of-Network Rules

Non-emergency out-of-network services may have higher member responsibility, separate deductibles, balance-billing exposure, or no plan payment. The assistant must not state an out-of-network dollar amount unless a structured rule supplies it. Emergency rules are handled separately.

## Site-of-Service Requirements

Some services may be required or encouraged at a lower-cost or designated site of service. For imaging, the member should ask whether a freestanding imaging center is appropriate and whether a hospital outpatient site needs additional review. Site-of-service guidance does not change the structured coverage result.

## Benefit Limits

- Outpatient physical therapy: **15 visits per calendar year** in this synthetic document.
- Authorization, medical necessity, and network requirements can limit whether a visit is payable.
- Other benefits may have frequency, age, diagnosis, or episode limits that are not exhaustively represented here. The assistant must abstain when the active document does not provide the requested rule.

## Exclusions

Examples of services that may be excluded or limited include cosmetic services without a covered reconstructive indication, services that are not medically necessary, experimental or investigational services under the applicable review process, and services performed by an ineligible provider. This list is illustrative and is not a complete contract exclusion list.

## Claims

The provider or facility generally submits a claim after the service. Members should keep the authorization reference, itemized bill, and explanation of benefits. A claim is processed using the member's eligibility, the service code, network status, allowed amount, authorization status, and other claim facts. The voice agent cannot adjudicate a claim.

## Appeals

If a service is denied or an authorization is adverse, the member may use the appeal instructions in the notice or plan materials. An appeal may require the denial notice, clinical records, and a provider statement. The voice agent can explain the general process but cannot decide an appeal or promise an outcome.

## Definitions

- **Allowed amount:** The amount recognized for a covered service under the applicable network or claim rule.
- **Coinsurance:** The member pays a percentage of the applicable allowed amount after any applicable deductible.
- **Copay:** A fixed member payment for an eligible service when the structured rule uses a copay.
- **Deductible:** The amount the member pays before insurance cost sharing begins for benefits subject to the deductible.
- **In network:** A provider or facility with the applicable contracted network status for the plan.
- **Medically necessary:** A service that meets the applicable clinical and plan requirements; the voice agent does not make this determination.
- **Prior authorization:** Advance plan review required for selected services before they are performed.
- **Referral:** A direction from an eligible clinician to another provider or service; a referral requirement is separate from prior authorization.
- **Site of service:** The location where a service is performed, such as an office, freestanding center, or hospital outpatient department.
- **Out of network:** A provider or facility without the applicable contracted network status for the plan.
