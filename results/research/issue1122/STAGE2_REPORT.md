# Stage2 result - recip v50 nonzero-mode heat kernel

Run `stage2_1e9b85fe23754e74823ed5765d59335c` completed exit 0, **single-card**,
1000 epochs, seed 42; micro-batch 1024 with gradient accumulation 4 = global 4096.

- SID SHA: `48e8c365...`, 9,922 items
- target digest: `2bb1a119...`, coverage 0.206813
- collision: `0.0559363032`
- occupancy: L1 253 unique/max 167; L2 255/max 295; L3 256/max 131
- graph loss was zero before epoch 500 by the frozen ramp; active 501-1000,
  final graph weight `0.02`, graph valid rows `205.2` per batch
- checkpoint SHA: `28ae1a1c...`
- archive binding SHA: `db82b288...`
- layer record SHA: `ad6df413...`

The run's `completion_receipt.json` reports `world_size: 4` (framework contract
field), while the trainer log and `graphcoord_summary.json` both report
`world_size: 1` / `single_card: true`; the actual Stage2 process was one card.
