# Target summary - v55 Forman heat

| item | value |
|---|---:|
| shape | `(9,922, 32)` |
| valid / rank | 2,052 / 32 |
| components | 235 |
| `F` | `2 - #triangles` |
| beta range | `0.5` to `0.79125106` |
| beta mean | `0.66442572` |
| zero-beta components | 0 |
| heat time | `0.02749071` |
| `P0` error | `1.07e-14` |
| target SHA | `8924f599...` |
| digest | `4f28a731...` |

Dyads have `F=2`, hence `beta=2/3`; high-triangle edges can have negative
`F`, which is why the component-mean beta exceeds `2/3`.
