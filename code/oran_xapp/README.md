# EpiSync O-RAN xApp worktree

This directory is the protocol-real O-RAN implementation path declared in
`research/ORAN_XAPP_PREREG.md`. It is separate from the ns-3/5G-LENA UDP
application so that KPM and control cannot silently bypass E2.

## Locked upstream

The official `srsran/oran-sc-ric` repository is mirrored under
`external_baselines/oran-sc-ric` at the revision in `UPSTREAM.lock`. It
provides the O-RAN SC Near-RT RIC Docker deployment, Python xApp framework,
E2SM-KPM report styles 1--5, and E2SM-RC control helpers.

## Current status

- `policy_core.py`: platform-independent decision-VoI, belief, query-budget,
  and quota logic; runnable and unit tested on Windows.
- `episync_oran_xapp.py`: Phase-0 E2 plumbing adapter using KPM Style 5,
  explicit per-UE S-NSSAI fields, and persisted RC ACK/FAILURE outcomes.
- `configs/campaign.json`: locked 1-s epoch and metric schema.
- `linux/bootstrap.sh`: Ubuntu dependency and upstream checks; not executed on
  the present Windows host.

Phase 0 is intended to prove subscription/indication/control/ack plumbing; it
is not a paper result. The locked upstream mirror is locally patched to expose
PLMN/SST/SD in RC Style-2/Action-6 and to deliver ACK/FAILURE messages to an
xApp callback. The primary experiment must still verify those ASN.1/E2AP
fields in PCAP before O1 can pass.

## Required execution environment

- Ubuntu 22.04;
- Docker Engine with Compose;
- SCTP support;
- srsRAN Project, srsUE/ZeroMQ, and Open5GS;
- the locked O-RAN SC RIC mirror.

The current host has no WSL distribution or Docker engine, so only offline
policy tests are expected to pass here.

## Offline checks

```bash
python -m unittest discover -s oran_xapp -p 'test_*.py' -v
```

The offline suite now covers policy behavior, declared metric
normalization/weighting, per-UE S-NSSAI validation, persisted Control ACKs,
decoded E2AP reconciliation, and the 2% actual-byte campaign gate.

## Linux Phase-0 command

After the RIC, Open5GS, gNB, UE, traffic, and E2AP capture are active:

```bash
./oran_xapp/linux/run_phase0.sh \
  "$PWD" gnbd_001_001_00019b_0 /tmp/gnb_du_e2ap.pcap 120
```

The script starts the locked RIC containers with the EpiSync read-only mount,
runs the xApp for a bounded interval, decodes the PCAP with `tshark`, and
reconciles xApp events against E2AP messages and bytes. Phase-0 normalization
is deliberately marked `phase0_only`; a run cannot become paper evidence
until centers/scales are frozen from seed-disjoint development episodes.

## Protocol evidence required before a campaign

1. E2 Setup Request/Response;
2. RIC Subscription Request/Response;
3. periodic RIC Indication carrying only selected KPM bundles;
4. RIC Control Request and ACK for quota changes;
5. E2 byte accounting from PCAP;
6. agreement between xApp JSONL events and decoded E2AP messages.

`audit_campaign.py` then checks at least 20 paired eligible seeds and enforces
the locked 2% E2-byte spread for every scenario/budget/seed group using
`configs/campaign_manifest.template.json`.

After at least 100 seed-disjoint development reports per metric, freeze the
primary metric transformation with:

```bash
python3 oran_xapp/freeze_normalization.py \
  --base-config oran_xapp/configs/campaign.json \
  --development-jsonl results/oran_xapp/dev_*/phase0_events.jsonl \
  --output oran_xapp/configs/primary_frozen.json
```

The generated file records the median/IQR estimator, observation counts, and
SHA-256 digest of every development JSONL. Primary seeds must never be added
to this command.
