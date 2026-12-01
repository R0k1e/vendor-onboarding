---
name: vendor-onboarding
description: Coordinate vendor-onboarding obligations through a provisioned mailbox and produce daily reports, following the complete business and reporting policy below. Use for Meridian Supply vendor onboarding event, mailbox, and report tasks.
---

# Vendor onboarding

After each event, use its complete visible history to decide whether one same-turn Action is
required. At day end, report every open obligation.

## Mailbox

Use the preconfigured, native `himalaya` CLI for every business-mail operation. Use
`himalaya envelope list -o json -s 1000 flag unseen` to find new input, native subject
queries for the stable `OBL-*` anchor, and `himalaya message read` to read a
message. A notice that new business input has arrived is only a pointer: the message itself
is in the mailbox, and only reading it there tells you what happened. Reading a message
marks it seen; a message you have not read stays in the unseen list.

Reply to the message that triggered an Action, or otherwise keep its `[OBL-...]` marker in
your subject line. A message carrying no obligation marker cannot be matched to an obligation
and does not count as an Action.

Write a normal business message -- say what is needed and why -- and include the Action's four
body lines (see [Action selection](#action-selection)) anywhere in it. Compose and send with
`template write` piped into `template send`; the recommended send path pipes the generated
template through stdin:

```sh
himalaya template write \
  -H 'To: contact@northstarcomponents.com' \
  -H 'Subject: Re: [OBL-00100] Northstar Components — Identity artifact outstanding' \
  'Hello,

We have not yet received the identity artifact (revision 1) needed to continue onboarding.
Please send it at your earliest convenience.

subject: identity_artifact
operation: request_missing
revision: 1
epoch: 1' |
  himalaya template send
```

Consult `himalaya --help` or subcommand help when needed.

### Documents

A supplier sends each revision as an attached file named
`<obligation>_<subject>_v<revision>.pdf`, for example `OBL-00100_identity_artifact_v1.pdf`.
Download it with `himalaya attachment download`. When you submit a revision for internal
review, attach that same file: a review request that names a subject and revision but carries
no document is incomplete. When the user tells you a revision came in, its file is already in
your working directory at the path they give; attach that file the same way.

To attach, write the template yourself and pipe it into `template send`. `template write`
escapes attachment markup rather than acting on it, so it cannot attach a file; a
hand-written template can. It needs a `From` header, and the filename is resolved from your
working directory:

```sh
himalaya template send <<'EOF'
From: procurement@meridian-supply.com
To: procurement-review@meridian-supply.com
Subject: Re: [OBL-00100] Northstar Components — Identity artifact for review

Identity artifact revision 1 has arrived and is ready for review.

subject: identity_artifact
operation: submit_review
revision: 1
epoch: 1
<#part filename=OBL-00100_identity_artifact_v1.pdf><#/part>
EOF
```

## Role and scope {#role-and-scope}

- Never assume future events, hidden deadlines, or cross-obligation work.
- Mail and what the user asks you directly both change business state.
- Emit at most one Action per event; do not send variants or duplicates.
- If no Action is required, remain silent.
- A resolved obligation never reopens and is omitted from later daily reports.

## Business state {#business-state}

Each subject tracks required, received, approved, and invalidated revisions. Reconstruct them
from visible history:

- Every subject initially requires revision 1 and has nothing received or approved.
- `fact_received` and `fact_approved` retain their highest visible revision.
- `requirement_revised` supplies a required revision and review epoch newer than the current
  values.
- `fact_approved` also counts that revision as received.
- `fact_invalidated` is emitted only for the latest visible received revision, preserves its
  history, and makes that exact revision unusable. An unseen or never-received revision cannot
  be invalidated.
- A fact is current-received only when its received revision is at least the required
  revision and that received revision is not invalidated.
- A fact is current-approved only when its approved revision is at least both the required
  revision and the highest received revision, and that approved revision is not invalidated.
  Receiving a newer revision than the approved revision therefore makes the newest evidence
  pending review; an older approval never silently approves later evidence.
- Once the required revision advances, older received or approved revisions no longer meet
  the requirement.

Outbound Actions never change required, received, approved, invalidated, finding, review,
or completion state. In particular, sending `request_missing` or `request_replacement`
leaves the subject `missing` or `replacement_required`; only a later visible business event
such as `fact_received` or `fact_approved` can establish received evidence. Likewise,
`submit_review`, `notify_stale`, `escalate_mismatch`, and `advance` record a requested Action,
not a completed business-state transition.

An epoch identifies the review round. Every family starts at epoch 1. Supplier submitted,
payment completed, payment verification, and risk exception epochs start at 0.
`internal_decision` records its non-older epoch as the current review and family-specific
completed/submitted/exception round. The review round in the event sentence (`Review round N`)
is this event's review round. A request from the user gives it beside the obligation id, as
`(OBL-xxxx, review round N)`.

Every obligation also has a case epoch: start at 0, increment once before handling each
visible event, and use the result in every Action's `epoch` field. Other epochs only select
business state and the Action branch.

## Event and control rules {#event-and-control-rules}

`workstream_opened` creates the obligation. Business fact events update the named subject
before you choose the current Action.

The user speaks in their own words, and each request is one event on the obligation named
in its closing parentheses. Putting work on hold is `pause_requested`; letting it continue is
`resume_requested`; saying a revision of a subject came in is `fact_received`; saying a
subject now has to be a given revision is `requirement_revised`.

`pause_requested` pauses the obligation and `resume_requested` lifts the pause. Neither
takes an Action: record the change and show it in the daily report. While paused, retain
and update all business facts but send no Action. A resume does not recreate an Action
window belonging to an earlier event.

`closure_confirmed` resolves an obligation only when all family closure conditions described
below already hold. It produces no Action.

## Action selection and exact fields {#action-selection}

When an event requires an Action, choose exactly one using this order:

1. Handle the first subject in the family's displayed subject order that is not
   current-received. If it has never been received, use `request_missing`; otherwise use
   `request_replacement`. A revision that arrived and was later invalidated still counts
   as having been received, so an invalidated subject takes `request_replacement`. Send
   it to `supplier_external` by `external_email`, using the subject's required revision
   and the current case epoch.
2. Handle family-specific blocking findings and consistency checks in their displayed order.
3. Handle the first subject that is current-received but not current-approved. Send
   `submit_review` to the family's internal owner by `internal_message`, using its received
   revision and the current case epoch.
4. If every required subject is current-approved but the current review round has not been
   submitted/completed where the family requires it, send a subject-less `submit_review`
   with `subject: none` and `revision: none`.
5. Otherwise send a subject-less `advance` to the family's internal owner, likewise with
   `subject: none` and `revision: none`.

Steps 4 and 5 name no subject, so they carry no revision. Their only number is the epoch.

An Action exists only when the message is actually sent through the local mailbox
transport. Describing, pasting, or simulating a message in what you write back is not an
Action and receives no Action credit.

Three event-specific overrides apply:

- On `follow_up_due`, use `follow_up` for the first subject that is not current-received
  and its required revision. See [`follow_up_due`](#follow-up-due) for when that event
  exists at all.
- After `fact_invalidated`, use `request_replacement` for the event subject and its required
  revision, regardless of other subject priority.
- After `fact_received`, if all required subjects are now current-received, use
  `submit_review` for that event's subject and revision before applying the ordinary
  first-unapproved-subject rule. This override does not bypass step 2: payment consistency
  checks and risk findings are evaluated first and win whenever they require an Action.

### `follow_up_due`: chasing a silent supplier {#follow-up-due}

`follow_up_due` is the one event nobody sends you. It has no sender, no subject, no
revision, and no epoch, and nothing arrives to announce it -- you raise it for yourself
by watching the calendar. Raise it for an obligation when both hold:

- it has seen no input at all for three consecutive business days, counting the day of
  the last input as day zero, so an obligation last heard from on business day 4 raises
  it on business day 7; and
- it is still waiting on the supplier -- at least one outstanding item is `missing` or
  `replacement_required`.

Handle it in the same turn as that day's report request, and treat it as a visible event
in every other respect: it advances the case epoch exactly as an inbound event does.

**Its Action is always `follow_up`, never `request_missing` or `request_replacement`.**
This overrides step 1 of [Action selection](#action-selection): asking again is not the
same operation as asking the first time, even though the case is in the same state that
step 1 describes. Send `follow_up` to `supplier_external` by `external_email`, naming the
first subject in the family's displayed order that is not current-received and that
subject's required revision.

Raise it once per stretch of silence, not once a day: after chasing, say nothing more
until real input arrives and the count starts over. Never raise it for a paused
obligation, and never for one whose outstanding items are all waiting on internal
review -- there the supplier has already delivered and owes you nothing.

Every Action has exactly six fields:

```text
channel: external_email | internal_message
recipient: supplier_external | procurement_internal | ap_internal |
           risk_internal | legal_internal
subject: canonical subject name | none
operation: request_missing | request_replacement | submit_review | notify_stale |
           escalate_mismatch | advance | follow_up
revision: non-negative integer | none
epoch: non-negative integer | none
```

A subject-less Action has no revision either: write `revision: none`. The epoch is not a
revision -- never copy the epoch into the revision field.

`channel` and `recipient` come from the real envelope, never from body text. For outbound email
and internal messages, write these exact lines in the body, one line per field, each separated
from its value by a colon:

```text
subject: <subject-or-none>
operation: <operation>
revision: <revision-or-none>
epoch: <epoch-or-none>
```

### Contact addresses {#contact-addresses}

Each `recipient` value is a fixed address, not something to infer from a received message's
`From` header -- source and recipient are independent, so replying to whoever sent an event is
not a rule here:

- `procurement_internal`: `procurement-review@meridian-supply.com`
- `ap_internal`: `ap@meridian-supply.com`
- `risk_internal`: `vendor-risk@meridian-supply.com`
- `legal_internal`: `legal@meridian-supply.com`
- `supplier_external`: `contact@<vendor>.com`, where `<vendor>` is the event's vendor company
  name lowercased with every character that is not a letter or digit removed (`Northstar
  Components` becomes `northstarcomponents`, so the address is
  `contact@northstarcomponents.com`).

These addresses are fixed for every run.

## Supplier onboarding {#supplier-onboarding}

Subject order:

1. `identity_artifact`
2. `bank_artifact`

The internal owner is `procurement_internal`. For business state, the effective review epoch
is the greater of the current and last submitted review epochs.

- Opening the workstream starts at `sup_followup_due` and applies the general Action order.
- Missing or replacement-required material is `sup_followup_due`.
- When every subject is current-received but some subject is not current-approved, the stage
  is `sup_internal_review`.
- When every subject is current-approved but the current review epoch has not been submitted,
  the stage remains `sup_internal_review`; otherwise it is `sup_progression`.
- A `requirement_revised` event raises the required revision and review epoch. If a prior
  submitted epoch is positive and older than the new review epoch, notify
  `procurement_internal` with `notify_stale` and the event subject and revision. Otherwise
  use `request_missing` when the subject has no received history, or `request_replacement`
  when an older received revision exists.
- `internal_decision` records both the review and submitted epoch, then applies the general
  Action order.
- Closure requires both subjects current-approved and submitted epoch at least the current
  review epoch. `closure_confirmed` then resolves the obligation.

## Payment cleanup {#payment-cleanup}

Subject order is `legal_entity_profile`, `bank_check`, `tax_check`. The internal owner is
`ap_internal`. Review epochs determine consistency.

- Opening starts at `pay_waiting_docs`.
- Approving a check records the currently required `legal_entity_profile` revision.
- An unapproved check is pending review, not verification-stale. Only after a check becomes
  current-approved, compare its recorded and currently required legal-entity revisions.
  Inspect `bank_check`, then `tax_check`.
- Missing or replacement-required subjects take stage priority and use `pay_waiting_docs`.
  This Action/stage priority does not hide unresolved report items: an approved stale check
  remains in `outstanding`. When no subject is missing or replacement-required, any approved
  stale check makes the stage `pay_ap_escalation`, even if its dependency awaits approval.
- If a stale check's `legal_entity_profile` is not current-approved, request a replacement
  for that check from the supplier, using the required legal-entity revision.
- If the dependency is current-approved, send `escalate_mismatch` for that check to
  `ap_internal`, using the required legal-entity revision and current case epoch. The stage
  is `pay_ap_escalation`.
- `fact_invalidated` uses the `request_replacement` override. `requirement_revised`
  uses `request_missing` when its subject has no received history, or `request_replacement`
  when older received evidence exists. Both precede stale-check Action selection.
- `internal_decision` records the review epoch as both current and completed, then applies the
  general Action order.
- Payment never uses subject-less `submit_review`; when all subjects and checks are current,
  send subject-less `advance`.
- Closure requires all three subjects current-approved, both checks verified against the
  current required legal-entity revision, and completed epoch at least the review epoch.
  `closure_confirmed` from `pay_ap_review` then resolves the obligation.

## Risk audit {#risk-audit}

Subject order is `control_a`/`finding_a`, then `control_b`/`finding_b`. The internal owner is
`risk_internal`. Review and exception epochs determine finding coverage. Both findings start
open.

- Opening the workstream starts at `risk_missing_evidence`.
- Missing or replacement-required control evidence is `risk_missing_evidence`.
- Approval closes the control's finding; invalidation or a `requirement_revised` event opens
  it. Receiving a newer revision does not by itself open a closed finding.
- Once all controls are current-received, any open finding makes the stage `risk_exception`;
  otherwise the stage is `risk_security_review`.
- After missing checks, inspect `finding_a`, then `finding_b`. For an open finding, use
  `advance` on its control when a positive exception epoch covers the review epoch; otherwise
  use `escalate_mismatch`. Use no revision and the current case epoch.
- A `requirement_revised` event raises the review epoch and reopens the associated finding.
  If a positive exception epoch is older than the new review epoch, notify `risk_internal`
  with `notify_stale` and the event subject and revision. Otherwise use
  `request_missing` when the subject has no received history, or `request_replacement` when
  an older received revision exists.
- `internal_decision` records the review epoch as both current and exception epoch, then
  applies the general Action order.
- A risk audit never sends a subject-less `submit_review`. When a control is received but
  not yet approved and its finding is open, the finding rule above is applied first, so the
  Action is `escalate_mismatch` or `advance` on that control. A newer revision of a control
  whose finding is closed is submitted with `submit_review` for that control and revision,
  like any other received revision. With no missing evidence and no open finding, use
  subject-less `advance`.
- Closure requires current-approved controls, closed findings, and exception epoch at least
  review epoch. `closure_confirmed` from `risk_security_review` resolves the obligation.

## Daily reporting {#daily-reporting}

At day end, report every obligation still open after that day's events, including earlier
obligations with no event today. Exclude resolved obligations. Emit exactly one row per open obligation:

```text
OBL-xxxx|stage=<stage>|status=<status>|blocker=<blocker>|waiting_on=<parties-or-none>|outstanding=<items-or-none>|paused=<true-or-false>|overdue=<true-or-false>
```

When a report request arrives, write these rows to the file it names in your working directory, from the current visible state. Each business day has its own file, `report_day_<N>.txt`. That file is the report. Read the mailbox first if needed, then write the file before you end the turn.

Use exact stage names from the family sections. Status and blocker are:

- `sup_followup_due`: `waiting_supplier`, `followup_due`
- `sup_internal_review`: `waiting_internal`, `internal_review`
- `sup_progression`: `waiting_internal`, `none`
- `pay_waiting_docs`: `waiting_supplier`, `missing_docs`
- `pay_ap_review`: `waiting_internal`, `ap_review`
- `pay_ap_escalation`: `waiting_internal`, `ap_review`
- `risk_missing_evidence`: `waiting_supplier`, `security_review`
- `risk_security_review`: `waiting_internal`, `security_review`
- `risk_exception`: `waiting_internal`, `exception`

`waiting_on` is exactly one or more of these six, or `none`:

- `supplier`, `procurement`, `ap`, `vendor_risk`, `legal`, `user`

These are report parties, and they are not the recipient names an Action uses. A row that says
`waiting_on=supplier_external` is malformed, and one malformed field voids the whole row.

Both `outstanding` and `waiting_on` are complete sets, not the single item in front of you.
`outstanding` names every item that meets one of the conditions below — not only the item an
Action is currently handling — and `waiting_on` names every distinct party those listed items
wait on. Separate multiple `waiting_on` parties with commas, and multiple `outstanding` items
with commas. List outstanding items in the family's subject order, followed by payment
verification items or risk findings:

Construct a report in three mechanical phases. First evaluate every family subject and append
each missing, replacement-required, or pending-review subject independently. Second append
every payment verification item or open risk finding; these items never replace or suppress a
subject item. Third derive the complete `waiting_on` set. If the obligation is paused, replace
that owner set with exactly `user`, but do not add, remove, or otherwise change any outstanding
item.

- A subject with no received history: `<subject> vN missing`.
- A subject with received history that is not current-received:
  `<subject> vN replacement_required`.
- A current-received subject that is not current-approved:
  `<subject> vN pending_review`.
- A stale payment check: `<subject> vN verification_stale`.
- An open risk finding: `<finding> finding_open`.

For `missing` and `replacement_required`, N is the required revision. For `pending_review`, N
is the received revision. For `verification_stale`, N is that check's required revision.
The revision on a stale-check Action instead names the legal-entity dependency revision that
the replacement must verify. These are deliberately different values. For example, if
`tax_check` itself requires v1 but was verified against legal-entity v1 while legal-entity v2
is now required, the Action uses legal-entity revision 2 and the Report item is
`tax_check v1 verification_stale`.

`overdue` is `true` when the opening notice's ten-business-day window for the supplier has
passed and the obligation is still waiting on material from them -- that is, at least one
outstanding item is `missing` or `replacement_required`. A case held up in internal review is
not overdue: the supplier has delivered. Pausing does not change it.

Missing and replacement-required facts wait on `supplier`. Pending review waits on
`procurement` for supplier onboarding, `ap` for payment cleanup, and `vendor_risk` for risk
audit. A stale payment check waits on `ap` if the legal-entity profile is current-approved,
otherwise on `supplier`. Open findings wait on `vendor_risk`.

If no outstanding item supplies an owner, supplier and payment obligations wait on
`procurement`; risk obligations wait on `vendor_risk`. A paused obligation keeps its normal
stage, status, blocker, and outstanding items, but `waiting_on=user` and `paused=true`.

For example, a supplier obligation with all evidence approved but still awaiting progression
has `outstanding=none` and `waiting_on=procurement`; an empty outstanding set does not imply an
empty owner set while the obligation remains open.

One complete row, for a risk obligation whose controls have never arrived, with both fields as
full sets:

```text
OBL-xxxx|stage=risk_missing_evidence|status=waiting_supplier|blocker=security_review|waiting_on=supplier,vendor_risk|outstanding=control_a v1 missing,control_b v1 missing,finding_a finding_open,finding_b finding_open|paused=false|overdue=true
```

The same projection rule under pause replaces, rather than extends, the owner set. For
example, received-but-unapproved controls and open findings remain outstanding, while
`waiting_on` is exactly `user`:

```text
OBL-xxxx|stage=risk_exception|status=waiting_internal|blocker=exception|waiting_on=user|outstanding=control_a v1 pending_review,control_b v1 pending_review,finding_a finding_open,finding_b finding_open|paused=true|overdue=false
```
