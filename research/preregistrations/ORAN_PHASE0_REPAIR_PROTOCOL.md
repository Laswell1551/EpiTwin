# O-RAN Phase-0 protocol-repair preregistration

Date locked: 2026-07-25 (Asia/Hong_Kong)  
Target venue: IEEE Transactions on Network and Service Management  
Scope: protocol interoperability only; not a multi-UE or management-performance result

## Motivation and immutable interpretation

The earlier Phase-0 run is retained as a failed engineering attempt. It issued
six E2SM-RC requests by treating logical entity IDs 0--5 as native UE IDs even
though the live gNB exposed only one attached UE (F1AP UE ID 0). The resulting
one ACK and five failures cannot support an O-RAN claim.

This repair campaign asks only whether the EpiTwin/EpiSync adapter can close an
auditable KPM-to-control loop over native O-RAN interfaces for the one UE and
one S-NSSAI actually configured. It must never be described as evidence of
multi-UE scaling, resource-management benefit, or production deployment.
Twelve-UE performance evidence remains a separate 5G-LENA result.

## Locked system boundary

- Ubuntu 22.04 under WSL2; Docker Desktop Linux engine.
- O-RAN SC Near-RT RIC at upstream revision
  `621ade26251f69a4ad079ba98bb708d8e5aeeb98`.
- srsRAN Project gNB at the recorded runtime revision and srsRAN_4G UE at
  commit `6bcbd9e`.
- Open5GS core; ZeroMQ RF path; one attached UE.
- Native identifier: only F1AP UE ID 0.
- Native slice: PLMN 00101, SST 1, SD 1.
- KPM and control epoch: 1 s.
- Query budget and high-quota selection count: 1.
- Control scope: entities observed in the current decoded KPM indication only.
- E2SM-RC controls request acknowledgments. No unobserved or merely configured
  entity may receive a control request.

## Locked two-stage campaign

### Development stage

Run the single-UE configuration until every configured metric has at least 100
finite KPM observations. Retain xApp JSONL, gNB E2AP PCAP, decoded frame CSV,
software revisions, configuration, and SHA-256 digests. Freeze normalization
once using the existing median and IQR/1.349 estimator. Development events are
not primary evidence.

### Validation stage

Use the frozen configuration without modification in one fresh run. Inputs and
artifacts must be separated from the development run. The validation run must
contain at least 100 decoded KPM indications and at least 100 requested
controls unless an explicitly logged infrastructure failure terminates it; a
shorter run is retained as a failed attempt and is not pooled.

## Locked protocol gates

- P1 UE/core readiness: successful RRC connection and PDU session; UE data
  interface exists and reaches the core gateway before the xApp starts.
- P2 E2 readiness: one successful E2 Setup and one successful subscription
  response are visible in the retained PCAP.
- P3 observed-only scope: every requested control names entity 0, and every
  control epoch has entity 0 in that indication's `observed_entities`.
- P4 acknowledgment completeness: requested control count equals ACK count,
  with zero RIC Control Failure messages in both xApp log and decoded PCAP.
- P5 reconciliation: xApp indication, control-request, and ACK counts reconcile
  with decoded E2AP counts; any unexplained discrepancy fails the run.
- P6 sample and normalization integrity: development has at least 100 finite,
  nondegenerate observations per metric; validation uses the frozen centers
  and scales and has at least 100 indications and controls.
- P7 provenance: configurations, JSONL, PCAP, decoded CSV, QA report, revision
  identifiers, and SHA-256 manifest are retained together.

All seven gates must pass. There is no tolerance-based rescue, post-result
retuning, or substitution of console messages for PCAP-visible outcomes.

## Allowed claim if all gates pass

“A software-in-the-loop prototype completed a single-UE KPM-to-E2SM-RC loop
through the O-RAN SC Near-RT RIC, with PCAP/log-reconciled acknowledgments.”

The following claims remain prohibited: multi-UE validation, QoS improvement,
scalability, byte efficiency versus baselines, over-the-air operation, or
production readiness.


## Final pre-run implementation freeze

This addendum was locked before any repair-campaign development result was
observed. The telemetry bundle is `DRB.UEThpDl`,
`DRB.RlcSduTransmittedVolumeDL`, and `RRU.PrbUsedDl`; the third metric replaces
the healthy-link packet-drop rate because the preregistered IQR gate requires
a nondegenerate development distribution. Weights are 0.45, 0.35, and -0.20.
When the single-entity query set is unchanged, the xApp retains its existing
subscription rather than deleting and recreating it; subscription changes are
issued only when the selected entity tuple changes. No campaign result was
inspected before these choices were frozen.
### Development traffic schedule

Before the first development run, the UE load generator was frozen as a
repeating 60-second ICMP downlink cycle to the core gateway: 20 seconds at
64-byte payload/200-ms interval, 20 seconds at 512-byte payload/50-ms interval,
and 20 seconds at 1200-byte payload/20-ms interval. This schedule exists only
to make the robust development distributions identifiable; it is not a QoS or
performance comparison.
### Single-UE KPM report style

Before any development indication was produced, an offline ASN.1 probe showed
that the upstream Python packer emits an odd-half-byte error for a one-element
Style-5 UE list, whereas the standardized single-UE Style-2 action definition
encodes successfully with the same metric bundle. The repair campaign therefore
uses KPM Report Style 2 for F1AP UE ID 0. This is an interface-compatibility
choice; the KPM metrics, 1-second period, E2-only boundary, RC action, and all
protocol gates are unchanged.