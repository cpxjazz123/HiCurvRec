# Specification note - exp(-2tL) phrasing

The frozen formula is

```
G_C = (1-beta_C) I + beta_C H_t^C
Z1 = G_C (G_C Z_C)
```

`Z1 = G(GZ)` is implemented exactly. The issue also asks to test
`G^2 Z` against `exp(-2tL) Z`. These are equal only when `G=H`, i.e.
`beta=1`; for the actual beta range (`0..1/3`) the identity term makes them
different.

Measured:

| quantity | value |
|---|---:|
| actual-beta `max |Z1 - exp(-2tL)Z|` | `3.0583361695` |
| synthetic beta=1 `max |G(GZ) - exp(-2tL)Z|` | `1.4854437125e-13` |

The implementation follows the stated `G` formula; the exp-equivalence
sentence cannot hold for `beta<1`. This is recorded as a specification note,
not silently reinterpreted.
