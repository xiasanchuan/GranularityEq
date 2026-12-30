#!/usr/bin/env bash
# Step 3 on PU1 (4 GPUs): mechanism tests and lambda sweep on W8.  About 40-50 minutes.
#   nohup bash run_step3.sh > step3.log 2>&1 &
# Outputs: eq_out/W8_lam/ (baseline + lambda), eq_out/W8_mech/ (mechanism tests), step3.log
set -e
cd "$(dirname "$0")"
L="--iters 100 --eta_min 0.02"            # same learning settings for every new job
D4=cuda:0,cuda:1,cuda:2,cuda:3

echo "=== 0. checks"
python ge_equilibrium.py check2 --device cpu
python ge_equilibrium.py check --device cuda:0

echo "=== 1. baseline with the new learning settings (g=1) and lambda sweep (g=2,4)"
python ge_equilibrium.py sweep --preset W8 --outdir eq_out/W8_lam --gs 1 --kappas 0,0.25,0.5,1 $L --devices $D4
python ge_equilibrium.py sweep --preset W8 --outdir eq_out/W8_lam --gs 2,4 --kappas 0,0.25,0.5,1 \
       --lams 0,0.05,0.1,0.2,0.35,0.5 $L --devices $D4

M=eq_out/W8_mech
echo "=== 2. interference-blind WDP"
python ge_equilibrium.py sweep --preset W8 --outdir $M --gs 1,2,4 --kappas 0.25,0.5,1 --wdp blind $L --devices $D4

echo "=== 3. no interference between two locals"
python ge_equilibrium.py sweep --preset W8 --outdir $M --gs 1,2,4 --kappas 0.25,0.5,1 --local_local 0 $L --devices $D4

echo "=== 4. kappa = 0 with a reserve, and small kappa (one GPU each, in parallel)"
python ge_equilibrium.py sweep --preset W8 --outdir $M --gs 1 --kappas 0 --reserve_kappa 0.125 $L --devices cuda:0 &
python ge_equilibrium.py sweep --preset W8 --outdir $M --gs 1 --kappas 0 --reserve_kappa 0.25  $L --devices cuda:1 &
python ge_equilibrium.py sweep --preset W8 --outdir $M --gs 1 --kappas 0 --reserve_kappa 0.5   $L --devices cuda:2 &
python ge_equilibrium.py sweep --preset W8 --outdir $M --gs 1 --kappas 0.02,0.05,0.1 $L --devices cuda:3 &
wait

echo "=== tables"
python ge_equilibrium.py table --outdir eq_out/W8_lam
python ge_equilibrium.py table --outdir $M
echo "STEP3 DONE"
