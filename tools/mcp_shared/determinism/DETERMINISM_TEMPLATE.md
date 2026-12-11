# DETERMINISM_TEMPLATE (copy into a mechanism Issue)

## Phase A hard gate

Run the same ARM twice in independent processes (never two ranks of one process):

```bash
python tools/mcp_shared/determinism/run_det.py --tree <ARM> --seed 42 --epochs 10 --out <r1>
python tools/mcp_shared/determinism/run_det.py --tree <ARM> --seed 42 --epochs 10 --out <r2>
```

Record `run.json` for both and compare these four fields:

| field | required |
|---|---|
| `first_batch_sha` | identical |
| `init_sha` | identical |
| `epoch_loss_sha` | identical |
| `sid_sha` | identical |

`PHASE_A_COMPARE.json`:

```json
{"schema":"genrec.determinism.phase_a/1","seed":42,"epochs":10,
 "arms":{"<ARM>":{"runs":[{"first_batch_sha":"...","init_sha":"...","epoch_loss_sha":"...","sid_sha":"..."}],"equal":{"first_batch_sha":true,"init_sha":true,"epoch_loss_sha":true,"sid_sha":true},"pass":true}},
 "verdict":"PASS"}
```

**No Phase A PASS -> no formal Stage2 authorization.** A formal Stage2 must also
be followed by one re-run and the same four hashes.

## `determinism` evidence block (inside `genrec.alignment/2`)

```json
{"determinism":{"schema":"genrec.determinism/1","mode":"STRICT","seed":42,
 "epochs":10,"env":{"CUBLAS_WORKSPACE_CONFIG":":4096:8","OMP_NUM_THREADS":"1",
 "OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1","PYTHONHASHSEED":"42"},
 "first_batch_sha":"...","init_sha":"...","epoch_loss_sha":"...","sid_sha":"...",
 "phase_a":"PASS","accepted_ops":[]}}
```

## Legacy field

For a result produced before deterministic integration, add:

```json
{"determinism":{"legacy":"non-deterministic","integration_issue":"#986"}}
```

Never treat a legacy result as a Phase A receipt; it may be reported as a prior
experiment record only.

## DETERMINISM_AUDIT.md

List every random source as `fixed` (removed), `inherent` (library/hardware,
cannot be removed without changing the model), or `accepted` (recorded), and
name the exact op/line for any accepted residual.

## Arm-specific hooks

Every non-global random draw must use a generator derived from
`(seed, epoch, step)`; never the global RNG.  `tools/mcp_shared/determinism/hooks.py`
provides `rng_for(seed, epoch, step)` and a registry.  Known hooks:

| ARM | hook |
|---|---|
| PAT | none beyond global seeding |
| CARD | dead-code revival sampling |
| SimCIT | Gumbel-softmax noise |
| GrIS | anchor sampling and periodic refit |
| FlexCode | router/bucket tie handling and CPU export |
| PRQ / LAMIA | KMeans (shared factory) |
| QINCo | initialization |
| HG-Rec | hyperbolic operators |
