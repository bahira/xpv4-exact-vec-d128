# XPv4 D=128 exact vector engine

**Exact Top-K token search over 2^20 vectors at D = 128**, with page + chunk
pruning and 100% recall against an exhaustive oracle.

N = 2^20 database vectors in pages of 256 and chunks of 16, D = 128. Each block
stores the float box `[L,U]`, the centroid `mu` and the exact radius `R`. A
block is pruned with

```
UB(B) = min( sum_d max(Q_d L_B[d], Q_d U_B[d]),  <Q,mu_B> + |Q| R_B )
```

both provably `>= max_t <Q,K_t>` (Hölder for the box, Cauchy-Schwarz for the
ball). Pages are scanned by decreasing `UB`; a page is skipped once
`UB <` the K-th best exact score, and inside it each chunk is skipped the same
way. That returns exactly the brute-force Top-K.

## Measured on this machine (i7-7660U, 2 cores, WSL Ubuntu, gcc 13.3)

`SIGMA=0.1 K=10`:

```
Build+index: 5062.1 ms (D=128, N=1048576, pages=4096, chunks=65536, K=10, sigma=0.100)
Brute force Top-10: 110.7 ms | tokens: 95237 190469 285701 380933 476165 571397 666629 761861 857093 952325
XPv4 Top-10: 2.4 ms | tokens: 95237 190469 285701 380933 476165 571397 666629 761861 857093 952325 | pages 10/4096, chunks 64/65536, tokens 1024/1048576 | same_set=1 | bounds 0 viol
Recall@10: 100%
exit 0
```

- **Recall@10 = 100%**: identical Top-K set to the exhaustive scan.
- **Pruning**: 10/4,096 pages, 64/65,536 chunks, 1,024/1,048,576 tokens
  (0.098% of tokens) read; 2.4 ms vs 110.7 ms.
- **0 bound violations** over 4,096 pages + 65,536 chunks.

## Honest limits

- The bounds are exact FP32 real arithmetic (the XPv4 algebra, not the int8
  quantized production kernel).
- The stop rule is exact given a valid bound; there is no heuristic margin.
- One synthetic dataset (page-clustered Gaussian vectors with 10 planted
  high-score tokens in distinct pages). It is not a claim about a real vector
  database or its recall distribution.
- "Read" counts tokens whose exact score was computed in this program; a real
  engine would pay memory traffic per opened block, which is not modelled.

## Build and run

Linux or WSL (POSIX):

```bash
gcc -O3 -march=native xp_vec_d128.c -o xp_vec_d128 -lm
./xp_vec_d128                # SIGMA=0.1
SIGMA=0.3 ./xp_vec_d128
```

or `./run.sh` / `make run`.

## License

MIT.
