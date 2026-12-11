# Diagnosis - move from L3 token/usage to full-SID trigram discrimination

v28/v29/v31 changed hard L3 tokens after training; v30 regularised global L3
usage. All stayed below v26. v32 leaves the SID untouched and instead regularises
the **within-(L1,L2) soft L3 distribution** during training, which is the
differentiable analogue of full-SID trigram collision. The hard trigram
statistics of v26 are collision `0.0458577`, 9,467 distinct trigrams, max bucket
13, 5,945 L2 prefixes, max prefix bucket 25.
